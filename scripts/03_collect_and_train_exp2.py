#!/usr/bin/env python3
"""Phase 3a: Experiment 2 — Collect 2x2 Distractor Datasets & Train Ceteris-Paribus LeWM vs Pixel-VAE.

Protocol:
  1. Generates 4 matched training HDF5 datasets (`clean`, `unpredictable_irrelevant`,
     `predictable_irrelevant`, `unpredictable_relevant`) and 4 separately seeded held-out test
     datasets using identical initial states and nominal control sequences so visual distractors
     have zero state-distribution confounding.
  2. Runs the mandatory **Mini Calibration Pilot Gate** on `clean` first: trains `LeWM` and
     `Pixel-VAE`, saves decoded frame visualizations (`figures/pixel_vae_clean_recon.png`), and
     verifies `Pixel-VAE` PSNR >= 20 dB + clean MPC viability before training the remaining 3 cells.
  3. Checkpoints every cell & epoch to `ARTIFACT_DIR/exp2_checkpoints/<env>/<cell>/` so Colab
     disconnects resume without losing completed training epochs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gymnasium as gym
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data_utils import (
    ENV_SPECS,
    build_cached_eval_pack_from_h5,
    fit_action_scaler_from_h5,
    load_scaler_json,
    normalize_uint8_nhwc_batch,
    run_paired_mpc_evaluation,
    save_scaler_json,
)
from src.distractors import DISTRACTOR_CELLS, Distractor2x2Wrapper
from src.pixel_vae import (
    build_matched_lewm_and_pixel_vae,
    pixel_vae_loss_step,
    save_pixel_vae_recon_grid,
)


def _guided_exploratory_action(env_key: str, unwrapped: Any, obs: Any, rng: np.random.Generator, prev_act: np.ndarray) -> np.ndarray:
    """Smooth exploratory + waypoint-seeking policy producing diverse room-crossing / pushing trajectories."""
    if env_key == "tworoom":
        # 55% door-and-target waypoint guidance + 45% temporally correlated OU exploration
        agent_pos = unwrapped.agent_position.detach().cpu().numpy().astype(np.float32)
        target_pos = unwrapped.target_position.detach().cpu().numpy().astype(np.float32)
        wall_axis = int(unwrapped.wall_axis)
        wall_pos = float(unwrapped.wall_pos)
        door_c = float(unwrapped.door_positions[0].item())
        door_pt = np.array([wall_pos, door_c] if wall_axis == 1 else [door_c, wall_pos], dtype=np.float32)

        same_side = (agent_pos[0] - wall_pos) * (target_pos[0] - wall_pos) > 0 if wall_axis == 1 else (
            (agent_pos[1] - wall_pos) * (target_pos[1] - wall_pos) > 0
        )
        waypoint = target_pos if same_side else door_pt
        direction = waypoint - agent_pos
        norm = float(np.linalg.norm(direction))
        guided = (direction / max(norm, 1e-5)) if norm > 1.0 else np.zeros(2, dtype=np.float32)
        ou_noise = 0.65 * prev_act + rng.normal(0.0, 0.55, size=(2,)).astype(np.float32)
        act = 0.55 * guided + 0.45 * ou_noise
        return np.clip(act, -1.0, 1.0).astype(np.float32)

    if env_key == "pusht":
        # Smooth PD-target trajectory approaching & pushing the T-block toward goal with exploration noise
        st = np.asarray(obs["state"] if isinstance(obs, dict) else obs, dtype=np.float32)
        agent_xy = st[:2]
        block_xy = st[2:4]
        goal_xy = np.asarray(unwrapped.goal_state[:2], dtype=np.float32)
        push_dir = block_xy - goal_xy
        d_norm = float(np.linalg.norm(push_dir))
        push_behind = block_xy + (push_dir / max(d_norm, 1.0)) * 35.0
        dist_ab = float(np.linalg.norm(block_xy - agent_xy))
        target_xy = block_xy if dist_ab < 48.0 else push_behind
        noise = 0.70 * prev_act + rng.normal(0.0, 28.0, size=(2,)).astype(np.float32)
        cmd = target_xy + noise
        return np.clip(cmd, 15.0, 497.0).astype(np.float32)

    low = np.asarray(unwrapped.action_space.low, dtype=np.float32)
    high = np.asarray(unwrapped.action_space.high, dtype=np.float32)
    mid = 0.5 * (low + high)
    half = 0.5 * (high - low)
    ou = 0.7 * prev_act + rng.normal(0.0, 0.5, size=low.shape).astype(np.float32)
    return np.clip(mid + half * np.tanh(ou), low, high).astype(np.float32)


def collect_distractor_h5(
    env_key: str,
    cell: str,
    out_h5: Path,
    num_episodes: int,
    steps_per_episode: int,
    base_episode_seed: int,
    distractor_seed: int,
) -> Path:
    """Collect a deterministic multi-episode HDF5 dataset with resized 224x224 RGB + state + distractor_state."""
    import cv2
    import stable_worldmodel as swm  # noqa: F401 - registers swm/* Gymnasium envs
    from stable_worldmodel.data.formats.hdf5 import HDF5Writer

    if out_h5.is_file():
        return out_h5

    spec = ENV_SPECS[env_key]
    raw_env = gym.make(spec.env_name, render_mode="rgb_array", **spec.world_kwargs)
    env = Distractor2x2Wrapper(raw_env, cell=cell, base_seed=distractor_seed)

    out_h5.parent.mkdir(parents=True, exist_ok=True)
    tmp_h5 = out_h5.parent / f".tmp_{out_h5.name}"
    if tmp_h5.exists():
        tmp_h5.unlink()

    print(f"[collect] {env_key} | {cell}: collecting {num_episodes} episodes x {steps_per_episode} steps -> {out_h5.name}")
    t0 = time.perf_counter()
    try:
        with HDF5Writer(tmp_h5, mode="overwrite") as writer:
            for ep in range(num_episodes):
                ep_seed = int(base_episode_seed + ep)
                policy_rng = np.random.default_rng(ep_seed + 500_000)
                obs, info = env.reset(seed=ep_seed)
                prev_act = np.zeros(spec.raw_action_dim, dtype=np.float32)

                ep_buf: dict[str, list[np.ndarray]] = {
                    "episode_idx": [],
                    "step_idx": [],
                    "seed": [],
                    "pixels": [],
                    "action": [],
                    "state": [],
                    "proprio": [],
                    "pos_agent": [],
                    "control_state": [],
                    "distractor_state": [],
                }

                for step_i in range(steps_per_episode):
                    frame = env.render()
                    if frame.shape[0] != 224 or frame.shape[1] != 224:
                        frame = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
                    act = _guided_exploratory_action(env_key, env.unwrapped, obs, policy_rng, prev_act)
                    prev_act = act

                    ctrl_s = np.asarray(info["control_state"], dtype=np.float32)
                    dist_s = np.asarray(info["distractor_state"], dtype=np.float32)
                    prop_s = np.asarray(info.get("proprio", ctrl_s[:2]), dtype=np.float32)

                    ep_buf["episode_idx"].append(np.int64(ep))
                    ep_buf["step_idx"].append(np.int64(step_i))
                    ep_buf["seed"].append(np.int64(ep_seed))
                    ep_buf["pixels"].append(np.asarray(frame, dtype=np.uint8))
                    ep_buf["action"].append(np.asarray(act, dtype=np.float32))
                    ep_buf["state"].append(ctrl_s)
                    ep_buf["proprio"].append(prop_s)
                    ep_buf["pos_agent"].append(prop_s[:2].copy())
                    ep_buf["control_state"].append(ctrl_s)
                    ep_buf["distractor_state"].append(dist_s)

                    obs, _rew, _term, _trunc, info = env.step(act)

                writer.write_episode(ep_buf)
        tmp_h5.replace(out_h5)
    finally:
        env.close()

    print(f"[collect] Finished {out_h5.name} in {time.perf_counter() - t0:.1f}s")
    return out_h5


class StridedWindowDataset(Dataset):
    """In-RAM or HDF5 strided window dataset yielding `(num_steps=4, frameskip=5)` clips matching LeWM training."""

    def __init__(
        self,
        h5_path: Path,
        episode_ids: np.ndarray,
        action_scaler: Any,
        frameskip: int = 5,
        num_steps: int = 4,
    ) -> None:
        import h5py

        self.frameskip = int(frameskip)
        self.num_steps = int(num_steps)
        span = self.frameskip * self.num_steps

        self.ep_frames: list[np.ndarray] = []
        self.ep_actions_norm: list[np.ndarray] = []
        self.windows: list[tuple[int, int]] = []

        with h5py.File(h5_path, "r") as f:
            ep_len = f["ep_len"][:]
            ep_offset = f["ep_offset"][:]
            all_act = f["action"][:]
            pix_ds = f["pixels"]

            for local_ep, ep_id in enumerate(episode_ids):
                L = int(ep_len[ep_id])
                if L < span:
                    continue
                off = int(ep_offset[ep_id])
                frames = pix_ds[off : off + L]  # (L, 224, 224, 3) uint8
                acts_raw = np.nan_to_num(all_act[off : off + L], nan=0.0)
                acts_norm = action_scaler.transform(acts_raw).astype(np.float32)
                self.ep_frames.append(frames)
                self.ep_actions_norm.append(acts_norm)
                for s in range(0, L - span + 1, 2):
                    self.windows.append((local_ep, s))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_i, s = self.windows[idx]
        fs = self.frameskip
        ns = self.num_steps
        frames = self.ep_frames[ep_i][s : s + ns * fs : fs]  # (4, 224, 224, 3)
        acts = self.ep_actions_norm[ep_i][s : s + ns * fs].reshape(ns, -1)  # (4, 5 * m_raw)
        return {
            "pixels_u8": torch.from_numpy(np.ascontiguousarray(frames)),
            "action": torch.from_numpy(np.ascontiguousarray(acts)),
        }


def train_ceteris_paribus_models_for_cell(
    env_key: str,
    cell: str,
    train_h5: Path,
    test_h5: Path,
    ckpt_dir: Path,
    figures_dir: Path,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 5e-4,
    weight_decay: float = 1e-3,
    sigreg_weight: float = 0.09,
    device: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Train matched `LeWM` and `Pixel-VAE` on `train_h5` with per-epoch resume checkpoints."""
    import h5py
    from stable_worldmodel.wm.loss import SIGReg

    spec = ENV_SPECS[env_key]
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(train_h5, "r") as f:
        n_total_eps = int(f["ep_len"].shape[0])
    n_train = int(round(0.90 * n_total_eps))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total_eps)
    train_eps = np.sort(perm[:n_train])
    val_eps = np.sort(perm[n_train:])

    scaler_path = ckpt_dir / "action_scaler.json"
    if scaler_path.is_file():
        scaler = load_scaler_json(scaler_path)
    else:
        scaler = fit_action_scaler_from_h5(train_h5, train_eps)
        save_scaler_json(scaler, scaler_path)

    split_meta = {
        "train_episodes": train_eps.tolist(),
        "val_episodes": val_eps.tolist(),
    }
    (ckpt_dir / "train_val_splits.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")

    eval_pack_path = ckpt_dir / "heldout_test_eval_pack.pt"
    if not eval_pack_path.is_file():
        with h5py.File(test_h5, "r") as f:
            n_test_eps = int(f["ep_len"].shape[0])
        eval_ds = build_cached_eval_pack_from_h5(
            test_h5,
            test_episodes=np.arange(n_test_eps),
            num_eval=min(50, n_test_eps * 10),
            goal_offset_steps=spec.goal_offset_steps,
            seed=seed,
        )
        eval_ds.save(eval_pack_path)

    lewm_final_p = ckpt_dir / "lewm_final.pt"
    pvae_final_p = ckpt_dir / "pixel_vae_final.pt"
    metrics_p = ckpt_dir / "train_metrics.json"
    if lewm_final_p.is_file() and pvae_final_p.is_file() and metrics_p.is_file():
        print(f"[train] {env_key} | {cell}: both LeWM and Pixel-VAE already complete; skipping.")
        return json.loads(metrics_p.read_text(encoding="utf-8"))

    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()

    ds = StridedWindowDataset(train_h5, train_eps, action_scaler=scaler, frameskip=spec.frameskip, num_steps=4)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)

    lewm, pvae = build_matched_lewm_and_pixel_vae(action_block_dim=spec.action_block_dim, seed=seed)
    sigreg = SIGReg().to(device)

    def _norm_batch_pixels(u8_btchw: torch.Tensor) -> torch.Tensor:
        x = u8_btchw.to(device=device, dtype=torch.float32).permute(0, 1, 4, 2, 3) / 255.0
        mean = x.new_tensor((0.485, 0.456, 0.406)).view(1, 1, 3, 1, 1)
        std = x.new_tensor((0.229, 0.224, 0.225)).view(1, 1, 3, 1, 1)
        return (x - mean) / std

    # 1. Train LeWM (exact upstream objective: pred_loss + 0.09 * SIGReg) — single model on GPU at a time
    lewm = lewm.to(device)
    lewm_hist: list[dict[str, float]] = []
    lewm_resume_p = ckpt_dir / "lewm_resume.pt"
    start_ep_lewm = 0
    opt_lewm = torch.optim.AdamW(lewm.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(loader))
    sched_lewm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_lewm, T_max=total_steps, eta_min=1e-6)

    if lewm_final_p.is_file():
        lewm.load_state_dict(torch.load(lewm_final_p, map_location=device, weights_only=True))
    else:
        if lewm_resume_p.is_file():
            st = torch.load(lewm_resume_p, map_location=device, weights_only=False)
            lewm.load_state_dict(st["model"])
            opt_lewm.load_state_dict(st["opt"])
            sched_lewm.load_state_dict(st["sched"])
            start_ep_lewm = int(st["epoch"]) + 1
            lewm_hist = st.get("history", [])
            print(f"[train] Resuming LeWM ({cell}) from epoch {start_ep_lewm}/{epochs}")

        for ep in range(start_ep_lewm, epochs):
            lewm.train()
            ep_pred, ep_sig, n_b = 0.0, 0.0, 0
            t_ep = time.perf_counter()
            for batch in loader:
                pix = _norm_batch_pixels(batch["pixels_u8"])
                act = batch["action"].to(device=device, dtype=torch.float32)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = lewm.encode({"pixels": pix, "action": act})
                        emb = out["emb"]
                        act_emb = out["act_emb"]
                        pred_emb = lewm.predict(emb[:, :3], act_emb[:, :3])
                else:
                    out = lewm.encode({"pixels": pix, "action": act})
                    emb = out["emb"]
                    act_emb = out["act_emb"]
                    pred_emb = lewm.predict(emb[:, :3], act_emb[:, :3])

                tgt_emb = emb[:, 1:].float()
                pred_loss = (pred_emb.float() - tgt_emb).pow(2).mean()
                sig_loss = sigreg(emb.float().transpose(0, 1))
                loss = pred_loss + sigreg_weight * sig_loss

                opt_lewm.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lewm.parameters(), 1.0)
                opt_lewm.step()
                sched_lewm.step()
                ep_pred += float(pred_loss.item())
                ep_sig += float(sig_loss.item())
                n_b += 1

            rec = {
                "epoch": ep + 1,
                "pred_loss": ep_pred / max(1, n_b),
                "sigreg_loss": ep_sig / max(1, n_b),
                "sec": time.perf_counter() - t_ep,
            }
            lewm_hist.append(rec)
            torch.save(
                {
                    "epoch": ep,
                    "model": lewm.state_dict(),
                    "opt": opt_lewm.state_dict(),
                    "sched": sched_lewm.state_dict(),
                    "history": lewm_hist,
                },
                lewm_resume_p,
            )
            if (ep + 1) % 5 == 0 or (ep + 1) == epochs:
                print(
                    f"[LeWM | {cell}] epoch {ep+1}/{epochs} | pred={rec['pred_loss']:.4f} "
                    f"| sigreg={rec['sigreg_loss']:.4f} ({rec['sec']:.1f}s)"
                )
        torch.save(lewm.state_dict(), lewm_final_p)
        lewm_resume_p.unlink(missing_ok=True)

    # Free GPU memory before Pixel-VAE training
    lewm = lewm.to("cpu")
    del lewm, opt_lewm, sched_lewm, sigreg
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Train ceteris-paribus Pixel-VAE
    pvae = pvae.to(device)
    pvae_hist: list[dict[str, float]] = []
    pvae_resume_p = ckpt_dir / "pvae_resume.pt"
    start_ep_pvae = 0
    opt_pvae = torch.optim.AdamW(pvae.parameters(), lr=lr, weight_decay=weight_decay)
    sched_pvae = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pvae, T_max=total_steps, eta_min=1e-6)

    if pvae_final_p.is_file():
        pvae.load_state_dict(torch.load(pvae_final_p, map_location=device, weights_only=True))
    else:
        if pvae_resume_p.is_file():
            st = torch.load(pvae_resume_p, map_location=device, weights_only=False)
            pvae.load_state_dict(st["model"])
            opt_pvae.load_state_dict(st["opt"])
            sched_pvae.load_state_dict(st["sched"])
            start_ep_pvae = int(st["epoch"]) + 1
            pvae_hist = st.get("history", [])
            print(f"[train] Resuming Pixel-VAE ({cell}) from epoch {start_ep_pvae}/{epochs}")

        for ep in range(start_ep_pvae, epochs):
            pvae.train()
            ep_rec, ep_pred, ep_psnr, n_b = 0.0, 0.0, 0.0, 0
            t_ep = time.perf_counter()
            for batch in loader:
                pix = _norm_batch_pixels(batch["pixels_u8"])
                act = batch["action"].to(device=device, dtype=torch.float32)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        losses = pixel_vae_loss_step(pvae, {"pixels": pix, "action": act})
                else:
                    losses = pixel_vae_loss_step(pvae, {"pixels": pix, "action": act})
                opt_pvae.zero_grad(set_to_none=True)
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(pvae.parameters(), 1.0)
                opt_pvae.step()
                sched_pvae.step()

                ep_rec += float(losses["recon_loss"].item())
                ep_pred += float(losses["pred_loss"].item())
                ep_psnr += float(losses["psnr_db"].item())
                n_b += 1

            rec = {
                "epoch": ep + 1,
                "recon_loss": ep_rec / max(1, n_b),
                "pred_loss": ep_pred / max(1, n_b),
                "psnr_db": ep_psnr / max(1, n_b),
                "sec": time.perf_counter() - t_ep,
            }
            pvae_hist.append(rec)
            torch.save(
                {
                    "epoch": ep,
                    "model": pvae.state_dict(),
                    "opt": opt_pvae.state_dict(),
                    "sched": sched_pvae.state_dict(),
                    "history": pvae_hist,
                },
                pvae_resume_p,
            )
            if (ep + 1) % 5 == 0 or (ep + 1) == epochs:
                print(
                    f"[Pixel-VAE | {cell}] epoch {ep+1}/{epochs} | recon={rec['recon_loss']:.5f} "
                    f"| PSNR={rec['psnr_db']:.2f} dB | pred={rec['pred_loss']:.4f} ({rec['sec']:.1f}s)"
                )
        torch.save(pvae.state_dict(), pvae_final_p)
        pvae_resume_p.unlink(missing_ok=True)

    # Save sample reconstruction grid PNG for every cell
    sample_batch = next(iter(loader))
    sample_pix = _norm_batch_pixels(sample_batch["pixels_u8"])
    recon_stats = save_pixel_vae_recon_grid(
        pvae,
        sample_pix[:, 0],
        figures_dir / f"pixel_vae_{env_key}_{cell}_recon.png",
    )

    pvae = pvae.to("cpu")
    del pvae, opt_pvae, sched_pvae, ds, loader, sample_batch, sample_pix
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_meta = {
        "env": env_key,
        "cell": cell,
        "epochs": epochs,
        "lewm_history": lewm_hist,
        "pixel_vae_history": pvae_hist,
        "recon_calibration": recon_stats,
    }
    metrics_p.write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    return out_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3a: Collect & Train 2x2 Distractor World Models.")
    parser.add_argument("--artifact-dir", type=Path, default=Path(os.environ.get("ARTIFACT_DIR", "./artifacts")))
    parser.add_argument("--scratch-dir", type=Path, default=Path(os.environ.get("STABLEWM_HOME", "/tmp/swm_scratch")))
    parser.add_argument("--env", type=str, default="tworoom", choices=["tworoom", "pusht"])
    parser.add_argument("--train-episodes", type=int, default=400)
    parser.add_argument("--test-episodes", type=int, default=60)
    parser.add_argument("--steps-per-episode", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    from src.data_utils import CachedEvalDataset
    from src.distractors import make_distractor_pre_wrapper

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_root = args.scratch_dir / "exp2_datasets" / args.env
    ckpt_root = args.artifact_dir / "exp2_checkpoints" / args.env
    figures_dir = args.artifact_dir / "figures"

    # Collect Clean first and run Mini Calibration Pilot Gate before launching remaining 3 cells!
    for idx, cell in enumerate(DISTRACTOR_CELLS):
        train_h5 = collect_distractor_h5(
            env_key=args.env,
            cell=cell,
            out_h5=data_root / f"{cell}_train.h5",
            num_episodes=args.train_episodes,
            steps_per_episode=args.steps_per_episode,
            base_episode_seed=10_000,  # identical underlying episode seeds across all 4 cells!
            distractor_seed=20_000 + 1000 * idx,
        )
        test_h5 = collect_distractor_h5(
            env_key=args.env,
            cell=cell,
            out_h5=data_root / f"{cell}_test.h5",
            num_episodes=args.test_episodes,
            steps_per_episode=args.steps_per_episode,
            base_episode_seed=90_000,  # disjoint held-out test episode seeds!
            distractor_seed=95_000 + 1000 * idx,
        )

        meta = train_ceteris_paribus_models_for_cell(
            env_key=args.env,
            cell=cell,
            train_h5=train_h5,
            test_h5=test_h5,
            ckpt_dir=ckpt_root / cell,
            figures_dir=figures_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=device,
        )

        if cell == "clean":
            psnr = float(meta["recon_calibration"]["recon_psnr_db"])
            print(f"[Mini Calibration Gate] Clean Pixel-VAE PSNR = {psnr:.2f} dB")
            if psnr < 18.0:
                raise RuntimeError(
                    f"Pixel-VAE Mini Calibration Gate failed on Clean: PSNR={psnr:.2f} dB (< 18.0 dB). "
                    "Inspect decoder reconstruction before training remaining distractor cells."
                )
            # Quick 15-episode clean calibration check on BOTH LeWM and Pixel-VAE MPC
            spec = ENV_SPECS[args.env]
            lewm_cal, pvae_cal = build_matched_lewm_and_pixel_vae(spec.action_block_dim)
            lewm_cal.load_state_dict(
                torch.load(ckpt_root / "clean" / "lewm_final.pt", map_location=device, weights_only=True)
            )
            pvae_cal.load_state_dict(
                torch.load(ckpt_root / "clean" / "pixel_vae_final.pt", map_location=device, weights_only=True)
            )
            lewm_cal = lewm_cal.to(device).eval()
            pvae_cal = pvae_cal.to(device).eval()
            eval_ds = CachedEvalDataset.from_file(ckpt_root / "clean" / "heldout_test_eval_pack.pt")
            scaler = load_scaler_json(ckpt_root / "clean" / "action_scaler.json")
            cal_lewm = run_paired_mpc_evaluation(
                env_key=args.env,
                model_name="LeWM-Calibration-Clean",
                dynamics_model=lewm_cal,
                eval_dataset=eval_ds,
                action_scaler=scaler,
                jsonl_log_path=args.artifact_dir / "results" / "exp2_calibration.jsonl",
                num_episodes=15,
                eval_batch_size=5,
                device=device,
                pre_wrappers=[make_distractor_pre_wrapper("clean", base_seed=95_000)],
            )
            cal_pvae = run_paired_mpc_evaluation(
                env_key=args.env,
                model_name="Pixel-VAE-Calibration-Clean",
                dynamics_model=pvae_cal,
                eval_dataset=eval_ds,
                action_scaler=scaler,
                jsonl_log_path=args.artifact_dir / "results" / "exp2_calibration.jsonl",
                num_episodes=15,
                eval_batch_size=5,
                device=device,
                pre_wrappers=[make_distractor_pre_wrapper("clean", base_seed=95_000)],
            )
            print(
                f"[Mini Calibration Gate] Clean 15-ep MPC | LeWM={cal_lewm['success_rate_pct']:.1f}% "
                f"| Pixel-VAE={cal_pvae['success_rate_pct']:.1f}% (recon saved to {figures_dir})"
            )
            del lewm_cal, pvae_cal
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    import traceback

    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        err_path = Path(os.environ.get("ARTIFACT_DIR", "./artifacts")) / "results" / "last_error.txt"
        err_path.parent.mkdir(parents=True, exist_ok=True)
        err_path.write_text(tb, encoding="utf-8")
        print(tb, file=sys.stderr, flush=True)
        raise
