#!/usr/bin/env python3
"""Phase 3b: Experiment 2 — 4-Way Encoder x Predictor Evaluation & Variance-Allocation Probes.

For each of the 4 distractor cells (`clean`, `unpredictable_irrelevant`,
`predictable_irrelevant`, `unpredictable_relevant`), evaluates on 50 paired held-out test episodes:
  1. `LeWM-Enc + Transformer`
  2. `LeWM-Enc + Bilinear-Koopman` (isolates encoder distraction vs predictor misestimation!)
  3. `Pixel-VAE-Enc + Transformer`
  4. `Frozen-DINOv2 + Bilinear-Koopman`

Also fits strictly out-of-sample **5-fold episode-grouped RidgeCV probes** from frozen validation
latents `z_t` to ground-truth `control_state` (`R^2_ctrl`) and `distractor_state` (`R^2_dist`),
measures multi-step effective rank `d_eff`, and writes `results/exp2_summary.json` + `EXP2_REPORT.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.data_utils import (
    ENV_SPECS,
    CachedEvalDataset,
    extract_strided_trajectories_from_h5,
    load_scaler_json,
    run_paired_mpc_evaluation,
)
from src.diagnostics import (
    compute_effective_rank,
    episode_grouped_ridge_probe_r2,
    evaluate_koopman_open_loop,
    paired_mcnemar_and_bootstrap,
    single_rate_bootstrap_ci,
)
from src.distractors import DISTRACTOR_CELLS, DISTRACTOR_LABELS, make_distractor_pre_wrapper
from src.koopman import TrajectorySplit, select_best_bilinear_koopman
from src.pixel_vae import build_matched_lewm_and_pixel_vae
from src.wrappers import (
    FrozenDINOv2Encoder,
    KoopmanWorldModelWrapper,
    evaluate_world_model_open_loop,
)


def _import_collect_fn():
    import importlib.util

    spec = importlib.util.spec_from_file_location("exp2_collect", ROOT / "scripts" / "03_collect_and_train_exp2.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.collect_distractor_h5


def render_exp2_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# Phase 3 — Experiment 2: 2×2 Relevance × Predictability Distractor Report (`{summary['env_display_name']}`)",
        "",
        f"**Held-Out Paired Test Episodes / Cell:** `{summary['num_episodes']}`",
        "",
        "## 1. 4-Way Closed-Loop MPC Success Across the 2×2 Distractor Grid",
        "",
        "| Cell | Model | Closed-Loop MPC (95% CI) | $\\Delta$ vs `LeWM-Enc + Transformer` (McNemar $p$) | Replan (ms/env) |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for ck in DISTRACTOR_CELLS:
        if ck not in summary["cells"]:
            continue
        cd = summary["cells"][ck]
        lbl = DISTRACTOR_LABELS[ck]
        for m_name, mr in cd["models"].items():
            ci = mr["ci95_pct"]
            sr_s = f"**{mr['success_rate_pct']:.1f}%** [{ci[0]:.1f}, {ci[1]:.1f}]"
            cmp_s = (
                "ref"
                if m_name == "LeWM-Enc + Transformer"
                else f"{mr['delta_vs_lewm_tf_pp']:+.1f} pp (p={mr['mcnemar_p_vs_lewm_tf']:.3f})"
            )
            lines.append(f"| `{lbl}` | `{m_name}` | {sr_s} | {cmp_s} | {mr['replan_ms_per_env']:.1f} ms |")

    lines.extend(
        [
            "",
            "## 2. Out-of-Sample 5-Fold Episode-Grouped Variance Allocation Probes & Effective Rank",
            "",
            "| Cell | Encoder | Control State $R^2_{\\mathrm{ctrl}}$ (5-fold CV) | Distractor $R^2_{\\mathrm{dist}}$ (5-fold CV) | Val Frame $d_{\\mathrm{eff}}$ | 10-Step Rollout $d_{\\mathrm{eff}}$ |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for ck in DISTRACTOR_CELLS:
        if ck not in summary["cells"]:
            continue
        cd = summary["cells"][ck]
        lbl = DISTRACTOR_LABELS[ck]
        for enc_name, pr in cd["probes"].items():
            lines.append(
                f"| `{lbl}` | `{enc_name}` | `{pr['r2_ctrl']:.3f}` | `{pr['r2_dist']:.3f}` | "
                f"`{pr['initial_d_eff']:.1f}` | `{pr['rollout_h10_d_eff']:.1f}` |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3b: Evaluate 2x2 Distractor Study & Linear Probes.")
    parser.add_argument("--artifact-dir", type=Path, default=Path(os.environ.get("ARTIFACT_DIR", "./artifacts")))
    parser.add_argument("--scratch-dir", type=Path, default=Path(os.environ.get("STABLEWM_HOME", "/tmp/swm_scratch")))
    parser.add_argument("--env", type=str, default="tworoom", choices=["tworoom", "pusht"])
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--eval-batch-size", type=int, default=10)
    parser.add_argument("--train-episodes", type=int, default=400)
    parser.add_argument("--test-episodes", type=int, default=60)
    parser.add_argument("--steps-per-episode", type=int, default=100)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = ENV_SPECS[args.env]
    data_root = args.scratch_dir / "exp2_datasets" / args.env
    ckpt_root = args.artifact_dir / "exp2_checkpoints" / args.env
    results_dir = args.artifact_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_log = results_dir / f"exp2_{args.env}_episodes.jsonl"

    collect_distractor_h5 = _import_collect_fn()
    dino_backbone_holder = FrozenDINOv2Encoder.from_pretrained(mode="spatial_pca192", device=device)

    summary: dict[str, Any] = {
        "stage": "exp2_distractor_2x2",
        "env": args.env,
        "env_display_name": spec.display_name,
        "num_episodes": args.num_episodes,
        "cells": {},
    }

    for idx, cell in enumerate(DISTRACTOR_CELLS):
        print(f"\n=== [Exp 2 Eval] {spec.display_name} | Cell: {cell} ===")
        cell_ckpt = ckpt_root / cell
        train_h5 = collect_distractor_h5(
            env_key=args.env,
            cell=cell,
            out_h5=data_root / f"{cell}_train.h5",
            num_episodes=args.train_episodes,
            steps_per_episode=args.steps_per_episode,
            base_episode_seed=10_000,
            distractor_seed=20_000 + 1000 * idx,
        )
        test_h5 = collect_distractor_h5(
            env_key=args.env,
            cell=cell,
            out_h5=data_root / f"{cell}_test.h5",
            num_episodes=args.test_episodes,
            steps_per_episode=args.steps_per_episode,
            base_episode_seed=90_000,
            distractor_seed=95_000 + 1000 * idx,
        )
        scaler = load_scaler_json(cell_ckpt / "action_scaler.json")
        splits = json.loads((cell_ckpt / "train_val_splits.json").read_text(encoding="utf-8"))
        train_eps = np.asarray(splits["train_episodes"], dtype=np.int64)
        val_eps = np.asarray(splits["val_episodes"], dtype=np.int64)
        eval_ds = CachedEvalDataset.from_file(cell_ckpt / "heldout_test_eval_pack.pt")

        lewm, pvae = build_matched_lewm_and_pixel_vae(spec.action_block_dim)
        lewm.load_state_dict(torch.load(cell_ckpt / "lewm_final.pt", map_location=device, weights_only=True))
        pvae.load_state_dict(torch.load(cell_ckpt / "pixel_vae_final.pt", map_location=device, weights_only=True))
        lewm = lewm.to(device).eval()
        pvae = pvae.to(device).eval()
        lewm.requires_grad_(False)
        pvae.requires_grad_(False)

        @torch.inference_mode()
        def _enc_lewm(x: torch.Tensor) -> torch.Tensor:
            return lewm.projector(lewm.encoder(x, interpolate_pos_encoding=True).last_hidden_state[:, 0])

        # Extract train & val strided trajectories for LeWM, Pixel-VAE, and Frozen-DINOv2
        lewm_tr = extract_strided_trajectories_from_h5(
            train_h5, train_eps, _enc_lewm, scaler, frameskip=spec.frameskip, device=device
        )
        lewm_va = extract_strided_trajectories_from_h5(
            train_h5, val_eps, _enc_lewm, scaler, frameskip=spec.frameskip, device=device
        )
        # Also extract held-out test trajectories for unbiased 5-fold episode-grouped probes
        with torch.inference_mode():
            import h5py

            with h5py.File(test_h5, "r") as f:
                test_ep_ids = np.arange(int(f["ep_len"].shape[0]))
        lewm_te = extract_strided_trajectories_from_h5(
            test_h5, test_ep_ids, _enc_lewm, scaler, frameskip=spec.frameskip, device=device
        )
        pvae_va = extract_strided_trajectories_from_h5(
            train_h5, val_eps, pvae.encode_pixels_flat, scaler, frameskip=spec.frameskip, device=device
        )
        pvae_te = extract_strided_trajectories_from_h5(
            test_h5, test_ep_ids, pvae.encode_pixels_flat, scaler, frameskip=spec.frameskip, device=device
        )

        dino_enc = FrozenDINOv2Encoder(backbone=dino_backbone_holder.backbone, mode="spatial_pca192").to(device)
        raw_dino_tr = extract_strided_trajectories_from_h5(
            train_h5,
            train_eps,
            dino_enc.extract_raw_features,
            scaler,
            frameskip=spec.frameskip,
            device=device,
            batch_size=128,
        )
        dino_enc.fit_pca_from_raw(np.concatenate(raw_dino_tr.z_seqs, axis=0))
        mean_np = dino_enc.pca_mean.cpu().numpy()
        comp_np = dino_enc.pca_components.cpu().numpy()
        sc_np = float(dino_enc.pca_scale.cpu().item())
        dino_tr = TrajectorySplit(
            z_seqs=[(((z - mean_np) @ comp_np) * sc_np).astype(np.float32) for z in raw_dino_tr.z_seqs],
            a_seqs=raw_dino_tr.a_seqs,
            episode_ids=raw_dino_tr.episode_ids,
            s_seqs=raw_dino_tr.s_seqs,
            d_seqs=raw_dino_tr.d_seqs,
        )
        del raw_dino_tr
        dino_va = extract_strided_trajectories_from_h5(
            train_h5, val_eps, dino_enc.encode_pixels_flat, scaler, frameskip=spec.frameskip, device=device, batch_size=128
        )
        dino_te = extract_strided_trajectories_from_h5(
            test_h5, test_ep_ids, dino_enc.encode_pixels_flat, scaler, frameskip=spec.frameskip, device=device, batch_size=128
        )

        # Fit closed-form Bilinear-Koopman strictly on train -> val
        lewm_bilin, _ = select_best_bilinear_koopman(lewm_tr, lewm_va, val_horizon=10)
        dino_bilin, _ = select_best_bilinear_koopman(dino_tr, dino_va, val_horizon=10)

        ol_lewm_tf = evaluate_world_model_open_loop(lewm, lewm_va, horizons=(1, 5, 10, 15), device=device)
        ol_lewm_kp = evaluate_koopman_open_loop(lewm_bilin, lewm_va, horizons=(1, 5, 10, 15))
        ol_pvae_tf = evaluate_world_model_open_loop(pvae, pvae_va, horizons=(1, 5, 10, 15), device=device)
        ol_dino_kp = evaluate_koopman_open_loop(dino_bilin, dino_va, horizons=(1, 5, 10, 15))

        # 5-fold episode-grouped CV probes on held-out test trajectories
        probes_summary: dict[str, Any] = {}
        for enc_lbl, te_split, ol_ref in [
            ("LeWM", lewm_te, ol_lewm_tf),
            ("Pixel-VAE", pvae_te, ol_pvae_tf),
            ("Frozen-DINOv2", dino_te, ol_dino_kp),
        ]:
            ctrl_p = episode_grouped_ridge_probe_r2(
                te_split.z_seqs,
                te_split.s_seqs or [],
                episode_ids=te_split.episode_ids,
                n_splits=5,
            )
            dist_p = episode_grouped_ridge_probe_r2(
                te_split.z_seqs,
                te_split.d_seqs or [],
                episode_ids=te_split.episode_ids,
                n_splits=5,
            )
            z_all_te = np.concatenate(te_split.z_seqs, axis=0)
            h10_key = "10" if "10" in ol_ref["horizons"] else sorted(ol_ref["horizons"].keys())[-1]
            probes_summary[enc_lbl] = {
                "r2_ctrl": ctrl_p["r2_oof"],
                "r2_ctrl_per_dim": ctrl_p["per_dim_r2"],
                "r2_dist": dist_p["r2_oof"],
                "r2_dist_per_dim": dist_p["per_dim_r2"],
                "initial_d_eff": compute_effective_rank(z_all_te),
                "rollout_h10_d_eff": ol_ref["horizons"][h10_key]["pred_d_eff"],
            }

        # 4-way closed-loop MPC evaluation on paired held-out test episodes
        pre_wrap = [make_distractor_pre_wrapper(cell, base_seed=95_000 + 1000 * idx)]
        four_models = [
            ("LeWM-Enc + Transformer", lewm),
            ("LeWM-Enc + Bilinear-Koopman", KoopmanWorldModelWrapper(lewm, lewm_bilin).to(device).eval()),
            ("Pixel-VAE-Enc + Transformer", pvae),
            ("Frozen-DINOv2 + Bilinear-Koopman", KoopmanWorldModelWrapper(dino_enc, dino_bilin).to(device).eval()),
        ]
        mpc_cell: dict[str, Any] = {}
        for m_name, dyn_m in four_models:
            mpc_cell[m_name] = run_paired_mpc_evaluation(
                env_key=f"{args.env}_{cell}" if False else args.env,
                model_name=f"{cell}::{m_name}",
                dynamics_model=dyn_m,
                eval_dataset=eval_ds,
                action_scaler=scaler,
                jsonl_log_path=jsonl_log,
                num_episodes=args.num_episodes,
                eval_batch_size=args.eval_batch_size,
                history_len=1,
                device=device,
                pre_wrappers=pre_wrap,
            )

        ref_succ = mpc_cell["LeWM-Enc + Transformer"]["episode_successes"]
        models_out: dict[str, Any] = {}
        for m_name, res in mpc_cell.items():
            sr, ci = single_rate_bootstrap_ci(res["episode_successes"])
            cmp_ref = paired_mcnemar_and_bootstrap(res["episode_successes"], ref_succ)
            models_out[m_name] = {
                "success_rate_pct": sr,
                "ci95_pct": ci,
                "episode_successes": res["episode_successes"],
                "replan_ms_per_env": res["replan_ms_per_env"],
                "delta_vs_lewm_tf_pp": cmp_ref["delta_pp"],
                "delta_vs_lewm_tf_ci95_pp": cmp_ref["delta_ci95_pp"],
                "mcnemar_p_vs_lewm_tf": cmp_ref["mcnemar_p"],
            }

        summary["cells"][cell] = {
            "label": DISTRACTOR_LABELS[cell],
            "models": models_out,
            "probes": probes_summary,
            "open_loop": {
                "LeWM-Enc + Transformer": ol_lewm_tf,
                "LeWM-Enc + Bilinear-Koopman": ol_lewm_kp,
                "Pixel-VAE-Enc + Transformer": ol_pvae_tf,
                "Frozen-DINOv2 + Bilinear-Koopman": ol_dino_kp,
            },
        }

    (results_dir / "exp2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_text = render_exp2_markdown(summary)
    (args.artifact_dir / "EXP2_REPORT.md").write_text(md_text, encoding="utf-8")
    (ROOT / "EXP2_REPORT.md").write_text(md_text, encoding="utf-8")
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
