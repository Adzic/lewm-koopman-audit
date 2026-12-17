"""Ceteris-paribus Pixel-VAE World Model and end-to-end training loop for Experiment 2.

Matches `LeWM` (`stable_worldmodel.wm.lewm.LeWM`) component-for-component:
  - Identical `vit_hf(size='tiny', patch_size=14, image_size=224)` encoder backbone
  - Identical latent dimensionality (`d = 192`)
  - Identical `Embedder(input_dim=m, emb_dim=192)` action encoder
  - Identical 6-layer causal AdaLN `Predictor(num_frames=3, depth=6, heads=16, mlp_dim=2048)`
  - Identical optimizer, batch size, sequence window (`ctx=3, pred=1, frameskip=5`), and epochs

Only the representation objective changes:
  - `LeWM`: `L_pred + 0.09 * L_SIGReg` (self-supervised latent prediction + isotropic Gaussian test)
  - `PixelVAE`: `L_recon(pixels) + beta_kl * L_KL + alpha_pred * L_pred(stop_grad(z))`
    using a lightweight transposed-convolutional decoder reconstructing `224 x 224` RGB frames.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ConvPixelDecoder224(nn.Module):
    """Lightweight transposed-conv decoder mapping d=192 latents to 224x224x3 RGB in [0, 1]."""

    def __init__(self, latent_dim: int = 192, base_ch: int = 256) -> None:
        super().__init__()
        self.fc = nn.Linear(latent_dim, base_ch * 7 * 7)
        # 7 -> 14 -> 28 -> 56 -> 112 -> 224 (5 stages of 2x upsampling)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(base_ch, 192, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(16, 192),
            nn.GELU(),
            nn.ConvTranspose2d(192, 128, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )
        self.base_ch = base_ch

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(z.size(0), self.base_ch, 7, 7)
        return self.net(h)


class PixelVAEWorldModel(nn.Module):
    """Ceteris-paribus Pixel-VAE world model compatible with `ShootingCostEvaluator` + `GoalMSE`."""

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        action_encoder: nn.Module,
        latent_dim: int = 192,
        pred_proj: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.latent_dim = int(latent_dim)
        self.pred_proj = pred_proj or nn.Identity()

        self.mu_head = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
        )
        self.logvar_head = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
        )
        self.decoder = ConvPixelDecoder224(latent_dim=latent_dim)

    def encode_stats(self, pixels_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = next(self.encoder.parameters()).dtype
        out = self.encoder(pixels_flat.to(dtype), interpolate_pos_encoding=True)
        cls_tok = out.last_hidden_state[:, 0]
        mu = self.mu_head(cls_tok)
        logvar = torch.clamp(self.logvar_head(cls_tok), min=-10.0, max=4.0)
        return mu, logvar

    def encode_pixels_flat(self, pixels_flat: torch.Tensor) -> torch.Tensor:
        """Deterministic posterior mean used during MPC planning and Koopman extraction."""
        mu, _ = self.encode_stats(pixels_flat)
        return mu

    def encode(self, info: dict[str, Any], sample_posterior: bool = False) -> dict[str, Any]:
        pixels = info["pixels"].to(next(self.encoder.parameters()).dtype)
        b = pixels.size(0)
        flat = rearrange(pixels, "b t ... -> (b t) ...")
        mu, logvar = self.encode_stats(flat)
        if sample_posterior and self.training:
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            z = mu
        info["emb"] = rearrange(z, "(b t) d -> b t d", b=b)
        info["mu"] = rearrange(mu, "(b t) d -> b t d", b=b)
        info["logvar"] = rearrange(logvar, "(b t) d -> b t d", b=b)
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])
        return info

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        return rearrange(preds, "(b t) d -> b t d", b=emb.size(0))

    def decode(self, z_flat: torch.Tensor) -> torch.Tensor:
        return self.decoder(z_flat)

    def rollout(
        self,
        info: dict[str, Any],
        action_sequence: torch.Tensor,
        history_size: int | None = None,
    ) -> dict[str, Any]:
        """Exact single-shooting rollout matching `LeWM.rollout` contract."""
        if history_size is None:
            history_size = int(getattr(self.predictor, "num_frames", 3))
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_past = info.get("action_history")
        if act_past is None:
            act_past = action_sequence.new_zeros(B, S, 0, action_sequence.size(-1))
        assert act_past.size(2) == H - 1

        if "emb" not in info:
            init_dict = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v) and k != "action"}
            init_dict = self.encode(init_dict, sample_posterior=False)
            info["emb"] = init_dict["emb"].detach().unsqueeze(1).expand(B, S, -1, -1)

        emb_init = rearrange(info["emb"], "b s ... -> (b s) ...")
        act_past_flat = rearrange(act_past, "b s ... -> (b s) ...")
        act_cand_flat = rearrange(action_sequence, "b s ... -> (b s) ...")
        all_act_emb = self.action_encoder(torch.cat([act_past_flat, act_cand_flat], dim=1))

        emb_list = list(emb_init.unbind(dim=1))
        for t in range(T):
            lo = max(0, H + t - history_size)
            emb_trunc = torch.stack(emb_list[lo:], dim=1)
            act_trunc = all_act_emb[:, lo : H + t]
            emb_list.append(self.predict(emb_trunc, act_trunc)[:, -1])

        pred_rollout = rearrange(torch.stack(emb_list, dim=1), "(b s) ... -> b s ...", b=B, s=S)
        info["predicted_emb"] = pred_rollout
        return info


def build_matched_lewm_and_pixel_vae(
    action_block_dim: int,
    history_size: int = 3,
    seed: int = 42,
) -> tuple[nn.Module, PixelVAEWorldModel]:
    """Instantiate ceteris-paribus `LeWM` and `PixelVAEWorldModel` with matched backbones."""
    import stable_pretraining as spt
    from stable_worldmodel.wm.lewm import LeWM
    from stable_worldmodel.wm.lewm.module import Embedder, MLP, Predictor

    def _make_components(s: int):
        torch.manual_seed(s)
        enc = spt.backbone.utils.vit_hf(
            size="tiny",
            patch_size=14,
            image_size=224,
            pretrained=False,
            use_mask_token=False,
        )
        pred = Predictor(
            num_frames=history_size,
            input_dim=192,
            hidden_dim=192,
            output_dim=192,
            depth=6,
            heads=16,
            mlp_dim=2048,
            dim_head=64,
            dropout=0.1,
            emb_dropout=0.0,
        )
        act_enc = Embedder(input_dim=action_block_dim, emb_dim=192)
        proj = MLP(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=nn.BatchNorm1d)
        p_proj = MLP(input_dim=192, output_dim=192, hidden_dim=2048, norm_fn=nn.BatchNorm1d)
        return enc, pred, act_enc, proj, p_proj

    enc1, pred1, act1, proj1, pproj1 = _make_components(seed)
    lewm = LeWM(
        encoder=enc1,
        predictor=pred1,
        action_encoder=act1,
        projector=proj1,
        pred_proj=pproj1,
    )

    enc2, pred2, act2, _, pproj2 = _make_components(seed)
    pvae = PixelVAEWorldModel(
        encoder=enc2,
        predictor=pred2,
        action_encoder=act2,
        latent_dim=192,
        pred_proj=pproj2,
    )
    return lewm, pvae


def unnormalize_imagenet_pixels(pixels_norm: torch.Tensor) -> torch.Tensor:
    """Convert ImageNet-normalized (..., 3, H, W) tensor back to [0, 1] RGB targets."""
    mean = pixels_norm.new_tensor(IMAGENET_MEAN).view(*([1] * (pixels_norm.ndim - 3)), 3, 1, 1)
    std = pixels_norm.new_tensor(IMAGENET_STD).view(*([1] * (pixels_norm.ndim - 3)), 3, 1, 1)
    return torch.clamp(pixels_norm * std + mean, 0.0, 1.0)


def pixel_vae_loss_step(
    model: PixelVAEWorldModel,
    batch: dict[str, torch.Tensor],
    ctx_len: int = 3,
    n_preds: int = 1,
    beta_kl: float = 1e-4,
    alpha_pred: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute Pixel-VAE reconstruction + KL + stop-grad latent dynamics prediction loss."""
    batch_act = torch.nan_to_num(batch["action"], 0.0)
    pixels_norm = batch["pixels"]  # (B, T, 3, 224, 224)
    B, T = pixels_norm.shape[:2]

    info = model.encode({"pixels": pixels_norm, "action": batch_act}, sample_posterior=True)
    z_sample = info["emb"]  # (B, T, D)
    mu = info["mu"]  # (B, T, D)
    logvar = info["logvar"]  # (B, T, D)
    act_emb = info["act_emb"]

    target_rgb = unnormalize_imagenet_pixels(rearrange(pixels_norm, "b t c h w -> (b t) c h w"))
    recon_rgb = model.decode(rearrange(z_sample, "b t d -> (b t) d"))
    recon_loss = F.mse_loss(recon_rgb, target_rgb)

    kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())

    # Train Predictor on detached posterior means so pixel reconstruction defines the encoder
    # representation while Predictor gets full capacity to model latent transitions
    mu_det = mu.detach()
    pred_mu = model.predict(mu_det[:, :ctx_len], act_emb[:, :ctx_len])
    tgt_mu = mu_det[:, n_preds:]
    pred_loss = F.mse_loss(pred_mu, tgt_mu)

    total = recon_loss + beta_kl * kl_loss + alpha_pred * pred_loss
    psnr = -10.0 * torch.log10(recon_loss.detach().clamp_min(1e-8))
    return {
        "loss": total,
        "recon_loss": recon_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "pred_loss": pred_loss.detach(),
        "psnr_db": psnr,
    }


@torch.inference_mode()
def save_pixel_vae_recon_grid(
    model: PixelVAEWorldModel,
    pixels_norm: torch.Tensor,
    out_path: str | Path,
    max_items: int = 6,
) -> dict[str, float]:
    """Save side-by-side ground-truth vs Pixel-VAE decoded frames for Mini Calibration Gate."""
    import matplotlib.pyplot as plt

    model.eval()
    x = pixels_norm[:max_items]
    if x.ndim == 5:
        x = x[:, 0]
    dev = next(model.parameters()).device
    x = x.to(dev)
    mu = model.encode_pixels_flat(x)
    recon = model.decode(mu).float().cpu()
    gt = unnormalize_imagenet_pixels(x).float().cpu()
    mse = float(F.mse_loss(recon, gt).item())
    psnr = float(-10.0 * np.log10(max(mse, 1e-8)))

    n = gt.size(0)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.4), dpi=180)
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    for i in range(n):
        axes[0, i].imshow(np.transpose(gt[i].numpy(), (1, 2, 0)))
        axes[0, i].set_title(f"GT #{i}", fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].imshow(np.transpose(recon[i].numpy(), (1, 2, 0)))
        axes[1, i].set_title(f"Recon ({psnr:.1f} dB)", fontsize=9)
        axes[1, i].axis("off")
    fig.suptitle(f"Pixel-VAE Calibration Gate Reconstructions (MSE={mse:.5f}, PSNR={psnr:.2f} dB)", fontsize=10)
    fig.tight_layout()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return {"recon_mse": mse, "recon_psnr_db": psnr}
