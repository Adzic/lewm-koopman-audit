"""stable-worldmodel (v0.1.1) Dynamics wrappers for predictor-swap and frozen-encoder audits.

Every wrapper implements the `stable_worldmodel.protocols.Dynamics` surface
(`encode(info)` and `rollout(info, action_sequence)`) and registers torch parameters
so `ShootingCostEvaluator(wrapper, GoalMSE())` and `CEMSolver` infer device/dtype
identically to `LeWM`.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from sklearn.decomposition import PCA
from torch import nn

from src.diagnostics import evaluate_open_loop_rollouts
from src.koopman import BaseKoopmanPredictor, TrajectorySplit


class ZeroDynamicsWrapper(nn.Module):
    """Identity-copy dynamics control: z_hat_{t+k} = z_t for all future steps k >= 1."""

    def __init__(self, encoder_model: nn.Module) -> None:
        super().__init__()
        self.encoder_model = encoder_model

    def encode(self, info: dict[str, Any]) -> dict[str, Any]:
        pixels = info["pixels"].to(next(self.encoder_model.parameters()).dtype)
        b = pixels.size(0)
        flat = rearrange(pixels, "b t ... -> (b t) ...")
        if hasattr(self.encoder_model, "encode_pixels_flat"):
            emb = self.encoder_model.encode_pixels_flat(flat)
        else:
            out = self.encoder_model.encoder(flat, interpolate_pos_encoding=True)
            cls_tok = out.last_hidden_state[:, 0]
            emb = self.encoder_model.projector(cls_tok)
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)
        return info

    def rollout(self, info: dict[str, Any], action_sequence: torch.Tensor) -> dict[str, Any]:
        B, S, T = action_sequence.shape[:3]
        if "emb" not in info:
            init_dict = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v) and k != "action"}
            init_dict = self.encode(init_dict)
            info["emb"] = init_dict["emb"].detach().unsqueeze(1).expand(B, S, -1, -1)

        z_last = info["emb"][:, :, -1:, :]  # (B, S, 1, D)
        z_future = z_last.expand(B, S, T, -1)
        info["predicted_emb"] = torch.cat([info["emb"], z_future], dim=2)
        return info


class KoopmanWorldModelWrapper(nn.Module):
    """Combines a frozen encoder (LeWM, PixelVAE, or FrozenDINOv2) with a Koopman predictor."""

    def __init__(self, encoder_model: nn.Module, koopman_predictor: BaseKoopmanPredictor) -> None:
        super().__init__()
        self.encoder_model = encoder_model
        self.koopman = koopman_predictor

    def encode(self, info: dict[str, Any]) -> dict[str, Any]:
        pixels = info["pixels"].to(next(self.encoder_model.parameters()).dtype)
        b = pixels.size(0)
        flat = rearrange(pixels, "b t ... -> (b t) ...")
        if hasattr(self.encoder_model, "encode_pixels_flat"):
            emb = self.encoder_model.encode_pixels_flat(flat)
        else:
            out = self.encoder_model.encoder(flat, interpolate_pos_encoding=True)
            cls_tok = out.last_hidden_state[:, 0]
            emb = self.encoder_model.projector(cls_tok)
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)
        return info

    def rollout(self, info: dict[str, Any], action_sequence: torch.Tensor) -> dict[str, Any]:
        assert "pixels" in info, "pixels missing from info dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_past = info.get("action_history")
        if act_past is None:
            act_past = action_sequence.new_zeros(B, S, 0, action_sequence.size(-1))
        assert act_past.size(2) == H - 1, (
            f"action_history must have H-1={H - 1} blocks, got {act_past.size(2)}"
        )

        if "emb" not in info:
            init_dict = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v) and k != "action"}
            init_dict = self.encode(init_dict)
            info["emb"] = init_dict["emb"].detach().unsqueeze(1).expand(B, S, -1, -1)

        emb_flat = rearrange(info["emb"], "b s h d -> (b s) h d")
        act_cand_flat = rearrange(action_sequence, "b s t m -> (b s) t m")
        act_past_flat = rearrange(act_past, "b s h m -> (b s) h m") if H > 1 else None

        pred_flat = self.koopman.rollout_torch(emb_flat, act_cand_flat, a_past=act_past_flat)
        info["predicted_emb"] = rearrange(pred_flat, "(b s) t d -> b s t d", b=B, s=S)
        return info


class FrozenDINOv2Encoder(nn.Module):
    """Frozen DINOv2 encoder projected to d=192 via train-split PCA (no JEPA training).

    Supports two pre-registered Gate 1D pooling modes:
      - `cls_pca192`: 384-d CLS token -> PCA-192.
      - `spatial_pca192`: 4x4 adaptive spatial patch-grid pool (16 * 384 = 6144-d) + CLS (384-d)
        -> PCA-192, preserving 2D object coordinates for GoalMSE planning.
    """

    def __init__(
        self,
        backbone: nn.Module,
        mode: str = "spatial_pca192",
        out_dim: int = 192,
        spatial_grid: int = 4,
    ) -> None:
        super().__init__()
        if mode not in ("cls_pca192", "spatial_pca192"):
            raise ValueError(f"Unsupported FrozenDINOv2Encoder mode: {mode}")
        self.backbone = backbone.eval()
        self.backbone.requires_grad_(False)
        self.mode = mode
        self.out_dim = int(out_dim)
        self.spatial_grid = int(spatial_grid)

        self.register_buffer("pca_mean", torch.zeros(1, dtype=torch.float32), persistent=True)
        self.register_buffer("pca_components", torch.eye(1, dtype=torch.float32), persistent=True)
        self.register_buffer("pca_scale", torch.ones(1, dtype=torch.float32), persistent=True)
        self.pca_fitted = False

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "facebook/dinov2-small",
        mode: str = "spatial_pca192",
        out_dim: int = 192,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "FrozenDINOv2Encoder":
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device)
        backbone.eval()
        backbone.requires_grad_(False)
        return cls(backbone=backbone, mode=mode, out_dim=out_dim).to(device)

    @torch.inference_mode()
    def extract_raw_features(self, pixels_flat: torch.Tensor) -> torch.Tensor:
        """Extract raw pre-PCA features from ImageNet-normalized (N, C, H, W) frames."""
        param_dtype = next(self.backbone.parameters()).dtype
        x = pixels_flat.to(param_dtype)
        outputs = self.backbone(pixel_values=x)
        tokens = outputs.last_hidden_state  # (N, 1 + N_patches, D_dino)
        cls_tok = tokens[:, 0, :]  # (N, D_dino)
        if self.mode == "cls_pca192":
            return cls_tok.float()

        # DINOv2 with registers has 4 register tokens if num_register_tokens > 0; check config
        n_reg = int(getattr(self.backbone.config, "num_register_tokens", 0))
        patch_toks = tokens[:, 1 + n_reg :, :]  # (N, P, D_dino)
        n_patches = patch_toks.size(1)
        side = int(round(n_patches**0.5))
        assert side * side == n_patches, f"Non-square patch count {n_patches}"
        grid = rearrange(patch_toks, "n (h w) d -> n d h w", h=side, w=side)
        pooled = F.adaptive_avg_pool2d(grid, (self.spatial_grid, self.spatial_grid))
        spatial_flat = rearrange(pooled, "n d gh gw -> n (gh gw d)")
        return torch.cat([cls_tok, spatial_flat], dim=-1).float()

    def fit_pca_from_raw(self, raw_features: np.ndarray, seed: int = 42) -> dict[str, Any]:
        """Fit train-split PCA to `out_dim` (strictly on train_episodes frames)."""
        arr = np.asarray(raw_features, dtype=np.float32)
        eff_dim = min(self.out_dim, arr.shape[0] - 1, arr.shape[1])
        pca = PCA(n_components=eff_dim, svd_solver="randomized", random_state=seed)
        proj = pca.fit_transform(arr)
        # Isotropic RMS scaling so GoalMSE magnitude is well-conditioned
        rms = float(np.sqrt(np.mean(proj**2)))
        scale = 1.0 / max(rms, 1e-6)

        comps = pca.components_.T.astype(np.float32)  # (raw_dim, eff_dim)
        if eff_dim < self.out_dim:
            pad = np.zeros((comps.shape[0], self.out_dim - eff_dim), dtype=np.float32)
            comps = np.concatenate([comps, pad], axis=1)

        dev = next(self.backbone.parameters()).device
        self.pca_mean = torch.from_numpy(pca.mean_.astype(np.float32)).to(dev)
        self.pca_components = torch.from_numpy(comps).to(dev)
        self.pca_scale = torch.tensor([scale], dtype=torch.float32, device=dev)
        self.pca_fitted = True
        return {
            "mode": self.mode,
            "raw_dim": int(arr.shape[1]),
            "out_dim": int(self.out_dim),
            "explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
        }

    @torch.inference_mode()
    def encode_pixels_flat(self, pixels_flat: torch.Tensor) -> torch.Tensor:
        if not self.pca_fitted:
            raise RuntimeError("FrozenDINOv2Encoder.fit_pca_from_raw must be called before encoding.")
        raw = self.extract_raw_features(pixels_flat)
        z = ((raw - self.pca_mean) @ self.pca_components) * self.pca_scale
        return z.to(pixels_flat.dtype)


@torch.inference_mode()
def evaluate_world_model_open_loop(
    world_model: nn.Module,
    split: TrajectorySplit,
    horizons: Sequence[int] = (1, 5, 10, 20),
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Evaluate open-loop latent rollout of LeWM or PixelVAE Predictor on pre-encoded latents."""
    history_size = int(getattr(getattr(world_model, "predictor", None), "num_frames", 3))
    param_dtype = next(world_model.parameters()).dtype

    def _rollout_fn(z_init: np.ndarray, a_seq: np.ndarray, a_past: np.ndarray) -> np.ndarray:
        N, H_in, D = z_init.shape
        T = a_seq.shape[1]
        preds_all = np.empty((N, T, D), dtype=np.float64)
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            zi = torch.as_tensor(z_init[start:end], device=device, dtype=param_dtype)
            ap = torch.as_tensor(a_past[start:end], device=device, dtype=param_dtype)
            af = torch.as_tensor(a_seq[start:end], device=device, dtype=param_dtype)
            all_act = torch.cat([ap, af], dim=1)  # (B, H_in - 1 + T, M)
            all_act_emb = world_model.action_encoder(all_act)

            emb_list = list(zi.unbind(dim=1))
            for t in range(T):
                lo = max(0, H_in + t - history_size)
                emb_trunc = torch.stack(emb_list[lo:], dim=1)
                act_trunc = all_act_emb[:, lo : H_in + t]
                next_z = world_model.predict(emb_trunc, act_trunc)[:, -1]
                emb_list.append(next_z)
            fut = torch.stack(emb_list[H_in:], dim=1)
            preds_all[start:end] = fut.float().cpu().numpy().astype(np.float64)
        return preds_all

    return evaluate_open_loop_rollouts(
        rollout_fn=_rollout_fn,
        split=split,
        horizons=horizons,
        history_len=history_size,
    )
