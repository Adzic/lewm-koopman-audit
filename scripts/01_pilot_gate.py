#!/usr/bin/env python3
"""Phase 1: Hard Pilot Gate on TwoRoom and PushT (Gates 1A, 1B, 1C, 1D).

Executes:
  - Gate 1A: Official LeWM parity check (history_len=1 vs 3) & fp32 vs tf32 vs bf16 precision audit
  - Gate 1B: ZeroDyn identity-copy sanity check (verifies zero planner leakage)
  - Gate 1C: float64 Ridge-DMDc & Bilinear-Koopman conditioning, fit time, spectral radius & pilot MPC
  - Gate 1D: Adaptive diagnostics (DelayK-Koopman H_hist=3 + Frozen-DINOv2 CLS-PCA192 vs Spatial-PCA192)

Writes `results/pilot_gate_summary.json` and `PILOT_GATE_REPORT.md`, then pauses for Checkpoint 1.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

from src.data_utils import (
    ENV_SPECS,
    CachedEvalDataset,
    _resolve_distractor_array_from_h5,
    _resolve_state_array_from_h5,
    build_cached_eval_pack_from_h5,
    ensure_hf_h5_dataset,
    extract_strided_trajectories_from_h5,
    fit_action_scaler_from_h5,
    load_lewm_pretrained,
    load_scaler_json,
    load_trajectory_split,
    make_disjoint_episode_splits,
    normalize_uint8_nhwc_batch,
    run_paired_mpc_evaluation,
    save_scaler_json,
    save_trajectory_split,
)
from src.diagnostics import (
    evaluate_koopman_open_loop,
    evaluate_zerodyn_open_loop,
    paired_mcnemar_and_bootstrap,
    single_rate_bootstrap_ci,
)
from src.koopman import (
    TrajectorySplit,
    select_best_bilinear_koopman,
    select_best_delay_koopman,
    select_best_ridge_dmdc,
)
from src.wrappers import (
    FrozenDINOv2Encoder,
    KoopmanWorldModelWrapper,
    ZeroDynamicsWrapper,
    evaluate_world_model_open_loop,
)


def inspect_hardware(artifact_dir: Path, scratch_dir: Path) -> dict[str, Any]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    gpu_info: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "gpu_name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            }
        )
    disk_scratch = shutil.disk_usage(scratch_dir)
    disk_art = shutil.disk_usage(artifact_dir)
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cpu_count": os.cpu_count(),
        "gpu": gpu_info,
        "scratch_free_gb": round(disk_scratch.free / (1024**3), 2),
        "artifact_free_gb": round(disk_art.free / (1024**3), 2),
    }


@torch.inference_mode()
def audit_lewm_precision(
    lewm_fp32: torch.nn.Module,
    eval_ds: CachedEvalDataset,
    action_block_dim: int,
    device: str,
    n_check: int = 5,
) -> dict[str, Any]:
    """Compare fp32 (strict IEEE) vs tf32 vs bf16 (AMP autocast) encoding & 5-step LeWM rollout."""
    n = min(n_check, len(eval_ds.pairs))
    frames = np.stack([eval_ds.pairs[i]["columns"]["pixels"][0] for i in range(n)], axis=0)
    rng = np.random.default_rng(1234)
    cand_np = rng.normal(0.0, 1.0, size=(n, 32, 5, action_block_dim)).astype(np.float32)

    def _run_mode(mode: str) -> tuple[np.ndarray, np.ndarray]:
        prev_matmul = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn = torch.backends.cudnn.allow_tf32
        try:
            use_autocast = False
            if mode == "fp32":
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            elif mode == "tf32":
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            elif mode == "bf16":
                # Keep fp32 weights + AMP autocast because swm==0.1.1 Embedder crashes on pure-bf16 Conv1d
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                use_autocast = True
            else:
                raise ValueError(mode)

            x = normalize_uint8_nhwc_batch(frames, img_size=224, device=device, dtype=torch.float32)
            x_seq = x[:, None, None, ...].expand(n, 32, 1, 3, 224, 224).contiguous()
            acts = torch.from_numpy(cand_np).to(device=device, dtype=torch.float32)
            info = {"pixels": x_seq}
            if use_autocast:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    info = lewm_fp32.rollout(info, acts)
            else:
                info = lewm_fp32.rollout(info, acts)
            emb0 = info["predicted_emb"][:, 0, 0, :].float().cpu().numpy()
            embT = info["predicted_emb"][:, :, -1, :].float().cpu().numpy()
            return emb0, embT
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul
            torch.backends.cudnn.allow_tf32 = prev_cudnn

    ref_e0, ref_eT = _run_mode("fp32")
    report: dict[str, Any] = {"bf16_pure_weights_unsupported_in_swm_0_1_1": True}
    modes = ["tf32"]
    if device.startswith("cuda") and torch.cuda.is_bf16_supported():
        modes.append("bf16")

    for m in modes:
        try:
            e0, eT = _run_mode(m)
            diff_eT = np.max(np.abs(eT - ref_eT))
            num = np.sum(eT * ref_eT, axis=-1)
            den = np.maximum(np.linalg.norm(eT, axis=-1) * np.linalg.norm(ref_eT, axis=-1), 1e-12)
            cos_eT = float(np.mean(num / den))
            report[m] = {
                "encode_max_abs_diff": float(np.max(np.abs(e0 - ref_e0))),
                "rollout_max_abs_diff": float(diff_eT),
                "rollout_mean_cosine_vs_fp32": cos_eT,
                "rollout_cos_drift": float(1.0 - cos_eT),
            }
        except Exception as exc:
            report[m] = {
                "error": str(exc),
                "rollout_cos_drift": float("inf"),
            }

    # Lock precision: prefer tf32/fp32 if bf16 drifts > 1e-3 cosine distance
    bf16_drift = report.get("bf16", {}).get("rollout_cos_drift", 1.0)
    tf32_drift = report.get("tf32", {}).get("rollout_cos_drift", 0.0)
    locked = "tf32" if tf32_drift < 1e-4 else "fp32"
    report["locked_precision"] = locked
    report["bf16_safe_under_1e3"] = bool(bf16_drift < 1e-3)
    return report


@torch.inference_mode()
def extract_dinov2_cls_and_spatial_from_h5(
    h5_path: Path,
    episode_ids: np.ndarray,
    backbone: torch.nn.Module,
    action_scaler: Any,
    frameskip: int = 5,
    spatial_grid: int = 4,
    batch_size: int = 128,
    device: str = "cpu",
    max_episodes: int | None = None,
) -> tuple[TrajectorySplit, TrajectorySplit]:
    """Single-pass HDF5 + DINOv2 extraction emitting both raw CLS (384d) and Spatial (6528d) splits."""
    sel_eps = np.asarray(episode_ids, dtype=np.int64)
    if max_episodes is not None and sel_eps.size > max_episodes:
        rng = np.random.default_rng(42)
        sel_eps = np.sort(rng.choice(sel_eps, size=max_episodes, replace=False))

    frame_buffer: list[np.ndarray] = []
    ep_slices: list[tuple[int, int]] = []
    pending_actions: list[np.ndarray] = []
    pending_states: list[np.ndarray | None] = []
    pending_dists: list[np.ndarray | None] = []
    kept_ep_ids: list[int] = []
    has_state = False
    has_dist = False

    with h5py.File(h5_path, "r") as f:
        ep_len = f["ep_len"][:]
        ep_offset = f["ep_offset"][:]
        all_actions = f["action"][:]
        pix_ds = f["pixels"]

        for ep_id in sel_eps:
            L = int(ep_len[ep_id])
            K = (L - 1) // frameskip
            if K < 1:
                continue
            off = int(ep_offset[ep_id])
            end_frame_idx = off + K * frameskip + 1
            frames = pix_ds[off:end_frame_idx:frameskip]
            raw_act = np.nan_to_num(all_actions[off : off + K * frameskip], nan=0.0)
            norm_act = action_scaler.transform(raw_act).reshape(K, -1).astype(np.float32)

            st_arr = _resolve_state_array_from_h5(f, off, end_frame_idx, frameskip)
            ds_arr = _resolve_distractor_array_from_h5(f, off, end_frame_idx, frameskip)
            if st_arr is not None:
                has_state = True
            if ds_arr is not None:
                has_dist = True

            start_buf = sum(fr.shape[0] for fr in frame_buffer)
            frame_buffer.append(frames)
            ep_slices.append((start_buf, start_buf + frames.shape[0]))
            pending_actions.append(norm_act)
            pending_states.append(st_arr)
            pending_dists.append(ds_arr)
            kept_ep_ids.append(int(ep_id))

    if not frame_buffer:
        raise ValueError(f"No valid episodes extracted from {h5_path}")
    all_frames = np.concatenate(frame_buffer, axis=0)
    del frame_buffer

    total_frames = all_frames.shape[0]
    cls_chunks: list[np.ndarray] = []
    sp_chunks: list[np.ndarray] = []
    n_reg = int(getattr(backbone.config, "num_register_tokens", 0))
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()

    for start in range(0, total_frames, batch_size):
        end = min(start + batch_size, total_frames)
        x = normalize_uint8_nhwc_batch(all_frames[start:end], img_size=224, device=device, dtype=torch.float32)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tokens = backbone(pixel_values=x).last_hidden_state
        else:
            tokens = backbone(pixel_values=x).last_hidden_state

        tokens_f32 = tokens.float()
        cls_tok = tokens_f32[:, 0, :]
        patch_toks = tokens_f32[:, 1 + n_reg :, :]
        side = int(round(patch_toks.size(1) ** 0.5))
        grid = rearrange(patch_toks, "n (h w) d -> n d h w", h=side, w=side)
        pooled = F.adaptive_avg_pool2d(grid, (spatial_grid, spatial_grid))
        spatial_flat = rearrange(pooled, "n d gh gw -> n (gh gw d)")
        sp_tok = torch.cat([cls_tok, spatial_flat], dim=-1)

        cls_chunks.append(cls_tok.cpu().numpy().astype(np.float32))
        sp_chunks.append(sp_tok.cpu().numpy().astype(np.float32))

    all_cls = np.concatenate(cls_chunks, axis=0)
    all_sp = np.concatenate(sp_chunks, axis=0)

    def _pack(arr_all: np.ndarray) -> TrajectorySplit:
        z_seqs, a_seqs, s_seqs, d_seqs = [], [], [], []
        for idx, (s_i, e_i) in enumerate(ep_slices):
            z_seqs.append(arr_all[s_i:e_i])
            a_seqs.append(pending_actions[idx])
            if has_state and pending_states[idx] is not None:
                s_seqs.append(pending_states[idx])
            if has_dist and pending_dists[idx] is not None:
                d_seqs.append(pending_dists[idx])
        return TrajectorySplit(
            z_seqs=z_seqs,
            a_seqs=a_seqs,
            episode_ids=kept_ep_ids,
            s_seqs=s_seqs if (has_state and len(s_seqs) == len(z_seqs)) else None,
            d_seqs=d_seqs if (has_dist and len(d_seqs) == len(z_seqs)) else None,
        )

    return _pack(all_cls), _pack(all_sp)


def prepare_env_caches(
    env_key: str,
    lewm_model: torch.nn.Module,
    artifact_dir: Path,
    scratch_dir: Path,
    device: str,
    num_eval_cache: int = 100,
    max_train_episodes: int | None = 800,
    max_val_episodes: int | None = 120,
) -> dict[str, Any]:
    """Ensure action scaler, eval_pack, LeWM train/val trajectories, and DINOv2 train/val caches exist."""
    spec = ENV_SPECS[env_key]
    cache_dir = artifact_dir / "cache" / env_key
    cache_dir.mkdir(parents=True, exist_ok=True)

    scaler_p = cache_dir / "action_scaler.json"
    splits_p = cache_dir / "episode_splits.json"
    eval_p = cache_dir / "eval_pack_seed42.pt"
    lewm_tr_p = cache_dir / "lewm_train_trajs.pt"
    lewm_va_p = cache_dir / "lewm_val_trajs.pt"
    dino_cls_tr_p = cache_dir / "dinov2_cls_train_trajs.pt"
    dino_cls_va_p = cache_dir / "dinov2_cls_val_trajs.pt"
    dino_sp_tr_p = cache_dir / "dinov2_spatial_train_trajs.pt"
    dino_sp_va_p = cache_dir / "dinov2_spatial_val_trajs.pt"
    dino_meta_p = cache_dir / "dinov2_pca_state.pt"

    need_h5 = not all(
        p.is_file()
        for p in (
            scaler_p,
            splits_p,
            eval_p,
            lewm_tr_p,
            lewm_va_p,
            dino_cls_tr_p,
            dino_cls_va_p,
            dino_sp_tr_p,
            dino_sp_va_p,
            dino_meta_p,
        )
    )

    h5_path: Path | None = None
    if need_h5:
        h5_path = ensure_hf_h5_dataset(env_key, scratch_dir)
        with h5py.File(h5_path, "r") as f:
            num_eps = int(f["ep_len"].shape[0])
            col_names = [k for k in f.keys() if k not in ("ep_len", "ep_offset")]
        splits = make_disjoint_episode_splits(num_eps, seed=42)
        splits_p.write_text(
            json.dumps(
                {
                    "num_total_episodes": num_eps,
                    "columns": col_names,
                    "train_episodes": splits["train_episodes"].tolist(),
                    "val_episodes": splits["val_episodes"].tolist(),
                    "test_episodes": splits["test_episodes"].tolist(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if not scaler_p.is_file():
            scaler = fit_action_scaler_from_h5(h5_path, splits["train_episodes"])
            save_scaler_json(scaler, scaler_p)
        else:
            scaler = load_scaler_json(scaler_p)

        if not eval_p.is_file():
            eval_ds = build_cached_eval_pack_from_h5(
                h5_path,
                test_episodes=splits["test_episodes"],
                num_eval=num_eval_cache,
                goal_offset_steps=spec.goal_offset_steps,
                seed=42,
            )
            eval_ds.save(eval_p)

        @torch.inference_mode()
        def _lewm_enc(x: torch.Tensor) -> torch.Tensor:
            out = lewm_model.encoder(x, interpolate_pos_encoding=True)
            return lewm_model.projector(out.last_hidden_state[:, 0])

        if not lewm_tr_p.is_file():
            print(f"[cache] {env_key}: extracting LeWM train trajectories...")
            tr_split = extract_strided_trajectories_from_h5(
                h5_path,
                splits["train_episodes"],
                encode_fn=_lewm_enc,
                action_scaler=scaler,
                frameskip=spec.frameskip,
                device=device,
                max_episodes=max_train_episodes,
            )
            save_trajectory_split(tr_split, lewm_tr_p)

        if not lewm_va_p.is_file():
            print(f"[cache] {env_key}: extracting LeWM val trajectories...")
            va_split = extract_strided_trajectories_from_h5(
                h5_path,
                splits["val_episodes"],
                encode_fn=_lewm_enc,
                action_scaler=scaler,
                frameskip=spec.frameskip,
                device=device,
                max_episodes=max_val_episodes,
            )
            save_trajectory_split(va_split, lewm_va_p)

        # Gate 1D: Frozen-DINOv2 both CLS-PCA192 and SpatialPatch-PCA192 (fused single forward pass)
        if not (dino_cls_tr_p.is_file() and dino_sp_tr_p.is_file() and dino_meta_p.is_file()):
            print(f"[cache] {env_key}: extracting Frozen-DINOv2 CLS & Spatial trajectories (single pass)...")
            dino_cls = FrozenDINOv2Encoder.from_pretrained(mode="cls_pca192", device=device)
            dino_sp = FrozenDINOv2Encoder(backbone=dino_cls.backbone, mode="spatial_pca192").to(device)

            raw_cls_tr, raw_sp_tr = extract_dinov2_cls_and_spatial_from_h5(
                h5_path,
                splits["train_episodes"],
                backbone=dino_cls.backbone,
                action_scaler=scaler,
                frameskip=spec.frameskip,
                batch_size=128,
                device=device,
                max_episodes=max_train_episodes,
            )
            cls_info = dino_cls.fit_pca_from_raw(np.concatenate(raw_cls_tr.z_seqs, axis=0))
            sp_info = dino_sp.fit_pca_from_raw(np.concatenate(raw_sp_tr.z_seqs, axis=0))

            def _proj_split(enc: FrozenDINOv2Encoder, raw_sp: TrajectorySplit) -> TrajectorySplit:
                mean_np = enc.pca_mean.cpu().numpy()
                comp_np = enc.pca_components.cpu().numpy()
                sc_np = float(enc.pca_scale.cpu().item())
                proj_z = [(((z - mean_np) @ comp_np) * sc_np).astype(np.float32) for z in raw_sp.z_seqs]
                return TrajectorySplit(
                    z_seqs=proj_z,
                    a_seqs=raw_sp.a_seqs,
                    episode_ids=raw_sp.episode_ids,
                    s_seqs=raw_sp.s_seqs,
                    d_seqs=raw_sp.d_seqs,
                )

            save_trajectory_split(_proj_split(dino_cls, raw_cls_tr), dino_cls_tr_p)
            save_trajectory_split(_proj_split(dino_sp, raw_sp_tr), dino_sp_tr_p)
            del raw_cls_tr, raw_sp_tr

            raw_cls_va, raw_sp_va = extract_dinov2_cls_and_spatial_from_h5(
                h5_path,
                splits["val_episodes"],
                backbone=dino_cls.backbone,
                action_scaler=scaler,
                frameskip=spec.frameskip,
                batch_size=128,
                device=device,
                max_episodes=max_val_episodes,
            )
            save_trajectory_split(_proj_split(dino_cls, raw_cls_va), dino_cls_va_p)
            save_trajectory_split(_proj_split(dino_sp, raw_sp_va), dino_sp_va_p)
            del raw_cls_va, raw_sp_va

            torch.save(
                {
                    "cls_pca192": {
                        "info": cls_info,
                        "pca_mean": dino_cls.pca_mean.cpu(),
                        "pca_components": dino_cls.pca_components.cpu(),
                        "pca_scale": dino_cls.pca_scale.cpu(),
                    },
                    "spatial_pca192": {
                        "info": sp_info,
                        "pca_mean": dino_sp.pca_mean.cpu(),
                        "pca_components": dino_sp.pca_components.cpu(),
                        "pca_scale": dino_sp.pca_scale.cpu(),
                    },
                },
                dino_meta_p,
            )
            del dino_cls, dino_sp
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return {
        "h5_path": h5_path,
        "scaler": load_scaler_json(scaler_p),
        "eval_ds": CachedEvalDataset.from_file(eval_p),
        "lewm_train": load_trajectory_split(lewm_tr_p),
        "lewm_val": load_trajectory_split(lewm_va_p),
        "dino_cls_train": load_trajectory_split(dino_cls_tr_p),
        "dino_cls_val": load_trajectory_split(dino_cls_va_p),
        "dino_sp_train": load_trajectory_split(dino_sp_tr_p),
        "dino_sp_val": load_trajectory_split(dino_sp_va_p),
        "dino_pca_state": torch.load(dino_meta_p, map_location="cpu", weights_only=False),
    }


def load_fitted_dinov2_encoder(
    pca_state_entry: dict[str, Any],
    mode: str,
    device: str,
    backbone: torch.nn.Module | None = None,
) -> FrozenDINOv2Encoder:
    if backbone is None:
        enc = FrozenDINOv2Encoder.from_pretrained(mode=mode, device=device)
    else:
        enc = FrozenDINOv2Encoder(backbone=backbone, mode=mode).to(device)
    enc.pca_mean = pca_state_entry["pca_mean"].to(device)
    enc.pca_components = pca_state_entry["pca_components"].to(device)
    enc.pca_scale = pca_state_entry["pca_scale"].to(device)
    enc.pca_fitted = True
    return enc


def render_pilot_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Phase 1 — Hard Pilot Gate Report (`TwoRoom` & `PushT`)",
        "",
        f"**Overall Gate Verdict:** **{'PASS — READY FOR CHECKPOINT 1 APPROVAL' if summary['overall_passed'] else 'ATTENTION REQUIRED — INSPECT DIAGNOSTICS'}**  ",
        f"**Hardware:** `{summary['hardware']['gpu'].get('gpu_name', 'CPU')}` "
        f"(`{summary['hardware']['gpu'].get('vram_gb', 0)} GB VRAM`, scratch free `{summary['hardware']['scratch_free_gb']} GB`)  ",
        f"**Locked Precision Mode:** `{summary['locked_precision']}` | **Paired Pilot Episodes / Env:** `{summary['num_pilot_episodes']}`",
        "",
        "## 1. Gate 1A — Precision Audit (`fp32` vs `tf32` vs `bf16`)",
        "",
        "| Environment | Mode | Encode `max_abs_diff` | 5-Step Rollout `max_abs_diff` | Rollout `1 - cos` vs `fp32` |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for env_k, env_d in summary["envs"].items():
        prec = env_d["precision_audit"]
        for m_k in ("tf32", "bf16"):
            if m_k in prec:
                pr = prec[m_k]
                if "error" in pr:
                    lines.append(
                        f"| `{env_d['display_name']}` | `{m_k}` | error | error | `{pr['error']}` |"
                    )
                else:
                    lines.append(
                        f"| `{env_d['display_name']}` | `{m_k}` | `{pr['encode_max_abs_diff']:.2e}` | "
                        f"`{pr['rollout_max_abs_diff']:.2e}` | `{pr['rollout_cos_drift']:.2e}` |"
                    )

    lines.extend(
        [
            "",
            "## 2. Gates 1A–1D — Closed-Loop MPC Parity, ZeroDyn, Koopman Conditioning & DINOv2 Variants",
            "",
            "| Environment | Model | Fit Time (s) | Opt $\\lambda$ | $\\rho(I+A)$ | Val 1-Step $\\Delta z$ $R^2$ | Val 10-Step $\\Delta z$ $R^2$ | Pilot MPC Success (95% CI) | McNemar $p$ vs Official | Replan (ms/env) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for env_k, env_d in summary["envs"].items():
        for m_name, mr in env_d["models"].items():
            ft = f"{mr['fit_time_sec']:.3f}s" if mr.get("fit_time_sec") is not None else "pretrained"
            lam = f"{mr['reg_lambda']:.0e}" if mr.get("reg_lambda") is not None else "—"
            rho = f"{mr['spectral_radius']:.4f}" if mr.get("spectral_radius") is not None and np.isfinite(mr["spectral_radius"]) else "—"
            r2_1 = f"{mr['val_r2_delta_1']:.3f}" if mr.get("val_r2_delta_1") is not None else "—"
            r2_10 = f"{mr['val_r2_delta_10']:.3f}" if mr.get("val_r2_delta_10") is not None else "—"
            ci = mr["ci95_pct"]
            sr_str = f"**{mr['success_rate_pct']:.1f}%** [{ci[0]:.1f}, {ci[1]:.1f}]"
            p_off = f"{mr['mcnemar_p_vs_official']:.3f}" if mr.get("mcnemar_p_vs_official") is not None else "—"
            lines.append(
                f"| `{env_d['display_name']}` | `{m_name}` | {ft} | {lam} | {rho} | {r2_1} | {r2_10} | "
                f"{sr_str} | {p_off} | {mr['replan_ms_per_env']:.1f} |"
            )

    lines.extend(["", "## 3. Locked Pilot Decisions (Gate 1D)", ""])
    for env_k, env_d in summary["envs"].items():
        lk = env_d["locked_decisions"]
        lines.append(
            f"- **`{env_d['display_name']}`**: locked `history_len = {lk['locked_history_len']}` "
            f"(`h=1`: {lk['lewm_sr_h1']:.1f}% vs `h=3`: {lk['lewm_sr_h3']:.1f}%), "
            f"`Bilinear-Koopman` (`lambda={lk['bilinear_lambda']}`, `standardize={lk['bilinear_standardize']}`, "
            f"`pca_rank={lk['bilinear_pca_rank']}`, `clamp={lk['bilinear_clamp']}`, $\\rho={lk['bilinear_rho']:.4f}$), "
            f"and `Frozen-DINOv2` mode `{lk['locked_dinov2_mode']}` "
            f"(`CLS`: {lk['dinov2_cls_sr']:.1f}% vs `Spatial`: {lk['dinov2_spatial_sr']:.1f}%)."
        )

    if summary["warnings"]:
        lines.extend(["", "## 4. Gate Warnings / Flags", ""])
        for w in summary["warnings"]:
            lines.append(f"- {w}")

    lines.extend(
        [
            "",
            "---",
            "**CHECKPOINT 1:** Pipeline halted intentionally after Phase 1 Pilot Gate. Review this table before launching Phase 2 (`STAGE = \"exp1\"`).",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Hard Pilot Gate (TwoRoom & PushT).")
    parser.add_argument("--artifact-dir", type=Path, default=Path(os.environ.get("ARTIFACT_DIR", "./artifacts")))
    parser.add_argument("--scratch-dir", type=Path, default=Path(os.environ.get("STABLEWM_HOME", "/tmp/swm_scratch")))
    parser.add_argument("--envs", type=str, default="tworoom,pusht")
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--eval-batch-size", type=int, default=10)
    parser.add_argument("--cleanup-raw-h5", action="store_true")
    args = parser.parse_args()

    import stable_worldmodel as swm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hw = inspect_hardware(args.artifact_dir, args.scratch_dir)
    print(json.dumps(hw, indent=2))

    results_dir = args.artifact_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "env_manifest.json").write_text(json.dumps(hw, indent=2), encoding="utf-8")
    jsonl_log = results_dir / "pilot_episodes.jsonl"

    pilot_envs = [e.strip() for e in args.envs.split(",") if e.strip()]
    summary: dict[str, Any] = {
        "stage": "pilot_gate",
        "num_pilot_episodes": args.num_episodes,
        "hardware": hw,
        "locked_precision": "tf32",
        "envs": {},
        "warnings": [],
        "overall_passed": True,
    }

    for env_key in pilot_envs:
        spec = ENV_SPECS[env_key]
        print(f"\n=== [Pilot Gate] Environment: {spec.display_name} ({spec.hf_repo}) ===")
        lewm = load_lewm_pretrained(spec.hf_repo, args.scratch_dir).to(device).eval()
        lewm.requires_grad_(False)

        caches = prepare_env_caches(
            env_key=env_key,
            lewm_model=lewm,
            artifact_dir=args.artifact_dir,
            scratch_dir=args.scratch_dir,
            device=device,
        )
        eval_ds: CachedEvalDataset = caches["eval_ds"]
        scaler = caches["scaler"]
        tr_split = caches["lewm_train"]
        va_split = caches["lewm_val"]

        # Gate 1A: Precision check
        prec_report = audit_lewm_precision(lewm, eval_ds, spec.action_block_dim, device=device)
        if prec_report["locked_precision"] == "fp32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            summary["locked_precision"] = "fp32"
        else:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # Gate 1A: Official parity under history_len=1 vs history_len=3
        mpc_h1 = run_paired_mpc_evaluation(
            env_key=env_key,
            model_name="LeWM-Official (h=1)",
            dynamics_model=lewm,
            eval_dataset=eval_ds,
            action_scaler=scaler,
            jsonl_log_path=jsonl_log,
            num_episodes=args.num_episodes,
            eval_batch_size=args.eval_batch_size,
            history_len=1,
            device=device,
        )
        mpc_h3 = run_paired_mpc_evaluation(
            env_key=env_key,
            model_name="LeWM-Official (h=3)",
            dynamics_model=lewm,
            eval_dataset=eval_ds,
            action_scaler=scaler,
            jsonl_log_path=jsonl_log,
            num_episodes=args.num_episodes,
            eval_batch_size=args.eval_batch_size,
            history_len=3,
            device=device,
        )
        locked_h = 3 if mpc_h3["success_rate_pct"] > mpc_h1["success_rate_pct"] else 1
        mpc_off = mpc_h3 if locked_h == 3 else mpc_h1

        ol_lewm = evaluate_world_model_open_loop(lewm, va_split, horizons=(1, 5, 10), device=device)
        ol_zero = evaluate_zerodyn_open_loop(va_split, horizons=(1, 5, 10))

        # Gate 1B: ZeroDyn control
        zero_wrap = ZeroDynamicsWrapper(lewm).to(device).eval()
        mpc_zero = run_paired_mpc_evaluation(
            env_key=env_key,
            model_name="LeWM + ZeroDyn",
            dynamics_model=zero_wrap,
            eval_dataset=eval_ds,
            action_scaler=scaler,
            jsonl_log_path=jsonl_log,
            num_episodes=args.num_episodes,
            eval_batch_size=args.eval_batch_size,
            history_len=1,
            device=device,
        )

        # Gate 1C & 1D: Fit Ridge-DMDc, Bilinear-Koopman, and DelayK-Koopman strictly on train -> val
        ridge_m, ridge_grid = select_best_ridge_dmdc(tr_split, va_split, val_horizon=10)
        bilin_m, bilin_grid = select_best_bilinear_koopman(tr_split, va_split, val_horizon=10)
        delay_m, delay_grid = select_best_delay_koopman(tr_split, va_split, history_len=3, val_horizon=10)

        ol_ridge = evaluate_koopman_open_loop(ridge_m, va_split, horizons=(1, 5, 10))
        ol_bilin = evaluate_koopman_open_loop(bilin_m, va_split, horizons=(1, 5, 10))
        ol_delay = evaluate_koopman_open_loop(delay_m, va_split, horizons=(1, 5, 10))

        mpc_ridge = run_paired_mpc_evaluation(
            env_key=env_key,
            model_name="LeWM + Ridge-DMDc",
            dynamics_model=KoopmanWorldModelWrapper(lewm, ridge_m).to(device).eval(),
            eval_dataset=eval_ds,
            action_scaler=scaler,
            jsonl_log_path=jsonl_log,
            num_episodes=args.num_episodes,
            eval_batch_size=args.eval_batch_size,
            history_len=1,
            device=device,
        )
        mpc_bilin = run_paired_mpc_evaluation(
            env_key=env_key,
            model_name="LeWM + Bilinear-Koopman",
            dynamics_model=KoopmanWorldModelWrapper(lewm, bilin_m).to(device).eval(),
            eval_dataset=eval_ds,
            action_scaler=scaler,
            jsonl_log_path=jsonl_log,
            num_episodes=args.num_episodes,
            eval_batch_size=args.eval_batch_size,
            history_len=1,
            device=device,
        )
        mpc_delay = run_paired_mpc_evaluation(
            env_key=env_key,
            model_name="LeWM + DelayK-Koopman",
            dynamics_model=KoopmanWorldModelWrapper(lewm, delay_m).to(device).eval(),
            eval_dataset=eval_ds,
            action_scaler=scaler,
            jsonl_log_path=jsonl_log,
            num_episodes=args.num_episodes,
            eval_batch_size=args.eval_batch_size,
            history_len=locked_h,
            device=device,
        )

        # Gate 1D: Frozen-DINOv2 CLS-PCA192 vs SpatialPatch-PCA192
        dino_cls_k, _ = select_best_bilinear_koopman(caches["dino_cls_train"], caches["dino_cls_val"], val_horizon=10)
        dino_sp_k, _ = select_best_bilinear_koopman(caches["dino_sp_train"], caches["dino_sp_val"], val_horizon=10)
        ol_dino_cls = evaluate_koopman_open_loop(dino_cls_k, caches["dino_cls_val"], horizons=(1, 5, 10))
        ol_dino_sp = evaluate_koopman_open_loop(dino_sp_k, caches["dino_sp_val"], horizons=(1, 5, 10))

        dino_enc_cls = load_fitted_dinov2_encoder(
            caches["dino_pca_state"]["cls_pca192"], mode="cls_pca192", device=device
        )
        dino_enc_sp = load_fitted_dinov2_encoder(
            caches["dino_pca_state"]["spatial_pca192"],
            mode="spatial_pca192",
            device=device,
            backbone=dino_enc_cls.backbone,
        )

        mpc_dino_cls = run_paired_mpc_evaluation(
            env_key=env_key,
            model_name="Frozen-DINOv2 (CLS-PCA192) + Bilinear-Koopman",
            dynamics_model=KoopmanWorldModelWrapper(dino_enc_cls, dino_cls_k).to(device).eval(),
            eval_dataset=eval_ds,
            action_scaler=scaler,
            jsonl_log_path=jsonl_log,
            num_episodes=args.num_episodes,
            eval_batch_size=args.eval_batch_size,
            history_len=1,
            device=device,
        )
        mpc_dino_sp = run_paired_mpc_evaluation(
            env_key=env_key,
            model_name="Frozen-DINOv2 (Spatial-PCA192) + Bilinear-Koopman",
            dynamics_model=KoopmanWorldModelWrapper(dino_enc_sp, dino_sp_k).to(device).eval(),
            eval_dataset=eval_ds,
            action_scaler=scaler,
            jsonl_log_path=jsonl_log,
            num_episodes=args.num_episodes,
            eval_batch_size=args.eval_batch_size,
            history_len=1,
            device=device,
        )
        locked_dino_mode = (
            "spatial_pca192"
            if mpc_dino_sp["success_rate_pct"] >= mpc_dino_cls["success_rate_pct"]
            else "cls_pca192"
        )

        def _pack_model(
            mpc_res: dict[str, Any],
            ol_res: dict[str, Any],
            k_model: Any | None = None,
            is_official: bool = False,
        ) -> dict[str, Any]:
            sr, ci = single_rate_bootstrap_ci(mpc_res["episode_successes"])
            cmp_off = (
                None
                if is_official
                else paired_mcnemar_and_bootstrap(mpc_res["episode_successes"], mpc_off["episode_successes"])
            )
            h1_r2 = ol_res["horizons"].get("1", {}).get("residual_delta_r2")
            h10_r2 = ol_res["horizons"].get("10", ol_res["horizons"].get("5", {})).get("residual_delta_r2")
            return {
                "success_rate_pct": sr,
                "ci95_pct": ci,
                "episode_successes": mpc_res["episode_successes"],
                "replan_ms_per_env": mpc_res["replan_ms_per_env"],
                "step_ms_per_env": mpc_res["step_ms_per_env"],
                "fit_time_sec": None if k_model is None else float(k_model.fit_time_sec),
                "reg_lambda": None if k_model is None else float(k_model.reg_lambda),
                "spectral_radius": None if k_model is None else float(k_model.spectral_radius()),
                "val_r2_delta_1": h1_r2,
                "val_r2_delta_10": h10_r2,
                "mcnemar_p_vs_official": None if cmp_off is None else cmp_off["mcnemar_p"],
                "delta_vs_official_pp": None if cmp_off is None else cmp_off["delta_pp"],
                "koopman_meta": None if k_model is None else k_model.metadata(),
            }

        models_dict = {
            f"LeWM-Official (h={locked_h}, locked)": _pack_model(mpc_off, ol_lewm, is_official=True),
            "LeWM + ZeroDyn": _pack_model(mpc_zero, ol_zero),
            "LeWM + Ridge-DMDc": _pack_model(mpc_ridge, ol_ridge, ridge_m),
            "LeWM + Bilinear-Koopman": _pack_model(mpc_bilin, ol_bilin, bilin_m),
            "LeWM + DelayK-Koopman": _pack_model(mpc_delay, ol_delay, delay_m),
            "Frozen-DINOv2 (CLS-PCA192) + Bilinear-Koopman": _pack_model(mpc_dino_cls, ol_dino_cls, dino_cls_k),
            "Frozen-DINOv2 (Spatial-PCA192) + Bilinear-Koopman": _pack_model(mpc_dino_sp, ol_dino_sp, dino_sp_k),
        }

        # Check Hard Gate Pass/Fail rules
        if mpc_off["success_rate_pct"] < 55.0:
            summary["overall_passed"] = False
            summary["warnings"].append(
                f"Gate 1A FAIL on {spec.display_name}: LeWM-Official achieved only {mpc_off['success_rate_pct']:.1f}% (< 55%)."
            )
        if (mpc_off["success_rate_pct"] - mpc_zero["success_rate_pct"]) < 20.0:
            summary["overall_passed"] = False
            summary["warnings"].append(
                f"Gate 1B FAIL on {spec.display_name}: ZeroDyn ({mpc_zero['success_rate_pct']:.1f}%) is within 20 pp of LeWM-Official ({mpc_off['success_rate_pct']:.1f}%)."
            )
        if not np.isfinite(ol_bilin["horizons"].get("10", ol_bilin["horizons"].get("5", {}))["mse"]):
            summary["overall_passed"] = False
            summary["warnings"].append(
                f"Gate 1C FAIL on {spec.display_name}: Bilinear-Koopman 10-step open-loop validation rollout diverged."
            )

        summary["envs"][env_key] = {
            "display_name": spec.display_name,
            "precision_audit": prec_report,
            "models": models_dict,
            "locked_decisions": {
                "locked_history_len": locked_h,
                "lewm_sr_h1": mpc_h1["success_rate_pct"],
                "lewm_sr_h3": mpc_h3["success_rate_pct"],
                "bilinear_lambda": bilin_m.reg_lambda,
                "bilinear_standardize": bilin_m.standardize,
                "bilinear_pca_rank": bilin_m.effective_rank_k,
                "bilinear_clamp": bilin_m.max_z_norm_factor,
                "bilinear_rho": bilin_m.spectral_radius(),
                "locked_dinov2_mode": locked_dino_mode,
                "dinov2_cls_sr": mpc_dino_cls["success_rate_pct"],
                "dinov2_spatial_sr": mpc_dino_sp["success_rate_pct"],
            },
            "selection_grids": {
                "ridge_dmdc": ridge_grid,
                "bilinear_koopman": bilin_grid,
                "delay_koopman": delay_grid,
            },
        }

        del lewm, dino_enc_cls, dino_enc_sp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.cleanup_raw_h5 and caches["h5_path"] is not None and Path(caches["h5_path"]).is_file():
            Path(caches["h5_path"]).unlink(missing_ok=True)

    out_json = results_dir / "pilot_gate_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_text = render_pilot_markdown(summary)
    (args.artifact_dir / "PILOT_GATE_REPORT.md").write_text(md_text, encoding="utf-8")
    (ROOT / "PILOT_GATE_REPORT.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)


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
