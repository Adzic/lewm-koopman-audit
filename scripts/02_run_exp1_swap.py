#!/usr/bin/env python3
"""Phase 2: Experiment 1 — Full 4-Environment Pretrained Predictor Swap Audit.

Evaluates 50-100 paired held-out `(start, goal)` test episodes per environment across
`TwoRoom`, `Reacher`, `PushT`, and `OGBCube` under identical frozen `CEMSolver` settings:
  1. `LeWM-Official`
  2. `LeWM + ZeroDyn`
  3. `LeWM + Ridge-DMDc`
  4. `LeWM + Bilinear-Koopman`
  5. `LeWM + DelayK-Koopman`
  6. `Frozen-DINOv2 + Bilinear-Koopman`

Also automatically executes the Branch B Contact-Nonlinearity Diagnostic on `PushT`
(free-space vs active block-contact residual Delta-z R^2 + 2-layer `ResidualMLP-2L` control)
and writes `results/exp1_summary.json` and `EXP1_REPORT.md` for Checkpoint 2 review.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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
    load_lewm_pretrained,
    run_paired_mpc_evaluation,
)
from src.diagnostics import (
    evaluate_koopman_open_loop,
    evaluate_zerodyn_open_loop,
    paired_mcnemar_and_bootstrap,
    pusht_contact_regime_breakdown,
    single_rate_bootstrap_ci,
)
from src.koopman import (
    ResidualMLPPredictor,
    select_best_bilinear_koopman,
    select_best_delay_koopman,
    select_best_ridge_dmdc,
)
from src.wrappers import (
    KoopmanWorldModelWrapper,
    ZeroDynamicsWrapper,
    evaluate_world_model_open_loop,
)


def _import_pilot_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("pilot_gate", ROOT / "scripts" / "01_pilot_gate.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@torch.inference_mode()
def benchmark_cpu_rollout_ms(wrapper: torch.nn.Module, action_dim: int, num_samples: int = 300, n_steps: int = 30) -> float:
    """Measure pure rollout CEM cost time (ms/replan) on CPU for 1 environment (300 samples x 30 CEM iters)."""
    z_cpu = torch.randn(1, num_samples, 1, 192, dtype=torch.float32, device="cpu")
    a_cpu = torch.randn(1, num_samples, 5, action_dim, dtype=torch.float32, device="cpu")
    t0 = time.perf_counter()
    iters = 5
    for _ in range(iters):
        info = {"pixels": torch.zeros(1, num_samples, 1, 3, 8, 8), "emb": z_cpu}
        _ = wrapper.rollout(info, a_cpu)
    dt_per_iter_ms = ((time.perf_counter() - t0) * 1000.0) / iters
    return float(dt_per_iter_ms * n_steps)


def recommend_phase3_branch(summary: dict[str, Any]) -> dict[str, Any]:
    """Apply pre-registered Phase 2 -> Phase 3 adaptive decision rules."""
    envs = summary["envs"]
    smooth_gaps = []
    contact_gaps = []
    for ek, ed in envs.items():
        off_sr = ed["models"]["LeWM-Official"]["success_rate_pct"]
        best_k_sr = max(
            ed["models"]["LeWM + Bilinear-Koopman"]["success_rate_pct"],
            ed["models"]["LeWM + DelayK-Koopman"]["success_rate_pct"],
        )
        gap = off_sr - best_k_sr
        if ENV_SPECS[ek].regime == "smooth":
            smooth_gaps.append(gap)
        else:
            contact_gaps.append(gap)

    mean_smooth_gap = float(np.mean(smooth_gaps)) if smooth_gaps else 0.0
    mean_contact_gap = float(np.mean(contact_gaps)) if contact_gaps else 0.0
    vram_gb = float(summary.get("vram_gb", 22.0))

    if mean_smooth_gap <= 15.0 and mean_contact_gap > 25.0:
        branch = "B"
        rationale = (
            f"Sharp smooth-vs-contact split detected: best Koopman trails LeWM-Official by "
            f"{mean_smooth_gap:.1f} pp on smooth tasks vs {mean_contact_gap:.1f} pp on contact tasks. "
            f"Executed Contact-Nonlinearity Diagnostic on PushT; recommend running 2x2 ceteris-paribus "
            f"training on TwoRoom + zero-shot distractor-shift on PushT if Colab budget < 6h (Branch B+C), "
            f"or full PushT 2x2 if >= 6h budget approved."
        )
    elif vram_gb < 25.0:
        branch = "C"
        rationale = (
            f"Koopman gap is {mean_smooth_gap:.1f} pp (smooth) / {mean_contact_gap:.1f} pp (contact) on a "
            f"{vram_gb:.1f} GB GPU. Recommend Branch C (full 2x2 ceteris-paribus LeWM vs Pixel-VAE training "
            f"on TwoRoom + zero-shot distractor-shift audit on pretrained PushT) to stay safely under 6 GPU hours."
        )
    else:
        branch = "A"
        rationale = (
            f"Koopman competitive (smooth gap {mean_smooth_gap:.1f} pp, contact gap {mean_contact_gap:.1f} pp) "
            f"with {vram_gb:.1f} GB GPU available; ready for Branch A full 2x2 distractor training."
        )

    return {
        "recommended_branch": branch,
        "mean_smooth_gap_pp": mean_smooth_gap,
        "mean_contact_gap_pp": mean_contact_gap,
        "rationale": rationale,
    }


def render_exp1_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Phase 2 — Experiment 1: 4-Environment Predictor Swap Report",
        "",
        f"**Paired Test Episodes / Env:** `{summary['num_episodes']}` | **Precision:** `{summary['locked_precision']}`  ",
        f"**Recommended Phase 3 Branch:** **Branch {summary['branch_recommendation']['recommended_branch']}** — {summary['branch_recommendation']['rationale']}",
        "",
        "## 1. Closed-Loop MPC Success, Fit Time, Latency & Paired McNemar Tests",
        "",
        "| Environment | Model | Fit Time | $\\rho(I+A)$ | Val 10-Step $\\Delta z$ $R^2$ | Val 10-Step $d_{\\mathrm{eff}}$ | Closed-Loop MPC (95% CI) | $\\Delta$ vs Official (McNemar $p$) | GPU Replan |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ek, ed in summary["envs"].items():
        for m_name, mr in ed["models"].items():
            ft = f"{mr['fit_time_sec']:.3f}s" if mr.get("fit_time_sec") is not None else "pretrained"
            rho = f"{mr['spectral_radius']:.4f}" if mr.get("spectral_radius") is not None and np.isfinite(mr["spectral_radius"]) else "—"
            ol10 = ed["open_loop"].get(m_name, {}).get("horizons", {}).get("10", {})
            r2_10 = f"{ol10['residual_delta_r2']:.3f}" if "residual_delta_r2" in ol10 else "—"
            deff_10 = f"{ol10['pred_d_eff']:.1f}" if "pred_d_eff" in ol10 and np.isfinite(ol10["pred_d_eff"]) else "—"
            ci = mr["ci95_pct"]
            sr_str = f"**{mr['success_rate_pct']:.1f}%** [{ci[0]:.1f}, {ci[1]:.1f}]"
            if m_name == "LeWM-Official":
                cmp_str = "ref"
            else:
                cmp_str = f"{mr['delta_vs_official_pp']:+.1f} pp (p={mr['mcnemar_p_vs_official']:.3f})"
            lines.append(
                f"| `{ed['display_name']}` | `{m_name}` | {ft} | {rho} | {r2_10} | {deff_10} | "
                f"{sr_str} | {cmp_str} | {mr['replan_ms_per_env']:.1f} ms |"
            )

    if "pusht_contact_diagnostic" in summary:
        cd = summary["pusht_contact_diagnostic"]
        lines.extend(
            [
                "",
                "## 2. PushT Contact-Nonlinearity Diagnostic (Free-Space vs Active T-Block Contact)",
                "",
                "| Predictor on Frozen `LeWM` Latents | Free-Space 1-Step $\\Delta z$ $R^2$ | Active Block-Contact 1-Step $\\Delta z$ $R^2$ | Contact MSE Penalty |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for p_name, pr in cd["regime_breakdown"].items():
            fs_r2 = pr["free_space"]["residual_delta_r2"]
            ac_r2 = pr["active_contact"]["residual_delta_r2"]
            ratio = pr["active_contact"]["mse"] / max(pr["free_space"]["mse"], 1e-9)
            lines.append(f"| `{p_name}` | `{fs_r2:.3f}` | `{ac_r2:.3f}` | `{ratio:.2f}x` |")

    lines.extend(
        [
            "",
            "---",
            "**CHECKPOINT 2:** Review Experiment 1 results and confirm Branch A/B/C before launching Phase 3 (`STAGE = \"exp2\"`).",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: 4-Env Predictor Swap Audit.")
    parser.add_argument("--artifact-dir", type=Path, default=Path(os.environ.get("ARTIFACT_DIR", "./artifacts")))
    parser.add_argument("--scratch-dir", type=Path, default=Path(os.environ.get("STABLEWM_HOME", "/tmp/swm_scratch")))
    parser.add_argument("--envs", type=str, default="tworoom,reacher,pusht,cube")
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--eval-batch-size", type=int, default=10)
    parser.add_argument("--cleanup-raw-h5", action="store_true", default=True)
    parser.add_argument("--skip-gate-check", action="store_true")
    args = parser.parse_args()

    import stable_worldmodel as swm

    pilot_mod = _import_pilot_module()
    results_dir = args.artifact_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pilot_json = results_dir / "pilot_gate_summary.json"

    locked_precision = "tf32"
    pilot_data: dict[str, Any] = {}
    if pilot_json.is_file():
        pilot_data = json.loads(pilot_json.read_text(encoding="utf-8"))
        locked_precision = pilot_data.get("locked_precision", "tf32")
        if not pilot_data.get("overall_passed", False) and not args.skip_gate_check:
            raise RuntimeError(
                "Pilot Gate did not pass (`overall_passed=False` in pilot_gate_summary.json). "
                "Inspect PILOT_GATE_REPORT.md or pass --skip-gate-check if explicitly authorized."
            )
    elif not args.skip_gate_check:
        raise FileNotFoundError("pilot_gate_summary.json missing. Run Phase 1 (`01_pilot_gate.py`) first.")

    if locked_precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    jsonl_log = results_dir / "exp1_episodes.jsonl"

    env_list = [e.strip() for e in args.envs.split(",") if e.strip()]
    summary: dict[str, Any] = {
        "stage": "exp1_predictor_swap",
        "num_episodes": args.num_episodes,
        "locked_precision": locked_precision,
        "vram_gb": vram_gb,
        "envs": {},
    }

    for env_key in env_list:
        spec = ENV_SPECS[env_key]
        print(f"\n=== [Exp 1] Environment: {spec.display_name} ({spec.hf_repo}) ===")
        lewm = load_lewm_pretrained(spec.hf_repo, args.scratch_dir).to(device).eval()
        lewm.requires_grad_(False)

        caches = pilot_mod.prepare_env_caches(
            env_key=env_key,
            lewm_model=lewm,
            artifact_dir=args.artifact_dir,
            scratch_dir=args.scratch_dir,
            device=device,
            num_eval_cache=max(100, args.num_episodes),
        )
        # Free raw .h5 immediately after compact Drive caches exist so 95 GB Cube never fills disk
        if args.cleanup_raw_h5 and caches["h5_path"] is not None and Path(caches["h5_path"]).is_file():
            Path(caches["h5_path"]).unlink(missing_ok=True)
            print(f"[disk] Removed temporary raw HDF5 {caches['h5_path']} after caching latents & eval pack.")

        eval_ds: CachedEvalDataset = caches["eval_ds"]
        scaler = caches["scaler"]
        tr_split = caches["lewm_train"]
        va_split = caches["lewm_val"]

        pilot_env_lk = pilot_data.get("envs", {}).get(env_key, {}).get("locked_decisions", {})
        locked_h = int(pilot_env_lk.get("locked_history_len", 1))
        locked_dino_mode = pilot_env_lk.get("locked_dinov2_mode", "spatial_pca192")

        ridge_m, _ = select_best_ridge_dmdc(tr_split, va_split, val_horizon=10)
        bilin_m, _ = select_best_bilinear_koopman(tr_split, va_split, val_horizon=10)
        delay_m, _ = select_best_delay_koopman(tr_split, va_split, history_len=3, val_horizon=10)

        dino_tr = caches["dino_sp_train"] if locked_dino_mode == "spatial_pca192" else caches["dino_cls_train"]
        dino_va = caches["dino_sp_val"] if locked_dino_mode == "spatial_pca192" else caches["dino_cls_val"]
        dino_k, _ = select_best_bilinear_koopman(dino_tr, dino_va, val_horizon=10)
        dino_enc = pilot_mod.load_fitted_dinov2_encoder(
            caches["dino_pca_state"][locked_dino_mode],
            mode=locked_dino_mode,
            device=device,
        )

        # Open-loop multi-step diagnostics (h = 1, 5, 10, 20)
        open_loop = {
            "LeWM-Official": evaluate_world_model_open_loop(lewm, va_split, horizons=(1, 5, 10, 20), device=device),
            "LeWM + ZeroDyn": evaluate_zerodyn_open_loop(va_split, horizons=(1, 5, 10, 20)),
            "LeWM + Ridge-DMDc": evaluate_koopman_open_loop(ridge_m, va_split, horizons=(1, 5, 10, 20)),
            "LeWM + Bilinear-Koopman": evaluate_koopman_open_loop(bilin_m, va_split, horizons=(1, 5, 10, 20)),
            "LeWM + DelayK-Koopman": evaluate_koopman_open_loop(delay_m, va_split, horizons=(1, 5, 10, 20)),
            "Frozen-DINOv2 + Bilinear-Koopman": evaluate_koopman_open_loop(dino_k, dino_va, horizons=(1, 5, 10, 20)),
        }

        # Closed-loop MPC across all 6 pre-registered models
        w_zero = ZeroDynamicsWrapper(lewm).to(device).eval()
        w_ridge = KoopmanWorldModelWrapper(lewm, ridge_m).to(device).eval()
        w_bilin = KoopmanWorldModelWrapper(lewm, bilin_m).to(device).eval()
        w_delay = KoopmanWorldModelWrapper(lewm, delay_m).to(device).eval()
        w_dino = KoopmanWorldModelWrapper(dino_enc, dino_k).to(device).eval()

        eval_specs = [
            ("LeWM-Official", lewm, locked_h, None),
            ("LeWM + ZeroDyn", w_zero, 1, None),
            ("LeWM + Ridge-DMDc", w_ridge, 1, ridge_m),
            ("LeWM + Bilinear-Koopman", w_bilin, 1, bilin_m),
            ("LeWM + DelayK-Koopman", w_delay, locked_h, delay_m),
            ("Frozen-DINOv2 + Bilinear-Koopman", w_dino, 1, dino_k),
        ]

        mpc_raw: dict[str, dict[str, Any]] = {}
        k_refs: dict[str, Any] = {}
        for m_name, dyn_mod, h_len, k_obj in eval_specs:
            mpc_raw[m_name] = run_paired_mpc_evaluation(
                env_key=env_key,
                model_name=m_name,
                dynamics_model=dyn_mod,
                eval_dataset=eval_ds,
                action_scaler=scaler,
                jsonl_log_path=jsonl_log,
                num_episodes=args.num_episodes,
                eval_batch_size=args.eval_batch_size,
                history_len=h_len,
                device=device,
            )
            k_refs[m_name] = k_obj

        cpu_bilin_ms = benchmark_cpu_rollout_ms(w_bilin, spec.action_block_dim)

        # Contact-Nonlinearity Diagnostic on PushT (Branch B readiness)
        if env_key == "pusht" and va_split.s_seqs is not None:
            print("[Exp 1] Running PushT Contact-Nonlinearity Diagnostic + ResidualMLP-2L control...")
            mlp_ctrl = ResidualMLPPredictor(epochs=25, seed=42).fit(tr_split, va_split, device=device)
            w_mlp = KoopmanWorldModelWrapper(lewm, mlp_ctrl).to(device).eval()
            mpc_raw["LeWM + ResidualMLP-2L"] = run_paired_mpc_evaluation(
                env_key=env_key,
                model_name="LeWM + ResidualMLP-2L",
                dynamics_model=w_mlp,
                eval_dataset=eval_ds,
                action_scaler=scaler,
                jsonl_log_path=jsonl_log,
                num_episodes=args.num_episodes,
                eval_batch_size=args.eval_batch_size,
                history_len=1,
                device=device,
            )
            k_refs["LeWM + ResidualMLP-2L"] = mlp_ctrl
            open_loop["LeWM + ResidualMLP-2L"] = evaluate_koopman_open_loop(
                mlp_ctrl, va_split, horizons=(1, 5, 10, 20)
            )

            @torch.inference_mode()
            def _lewm_1step(zc: np.ndarray, ac: np.ndarray) -> np.ndarray:
                out = []
                for s in range(0, zc.shape[0], 512):
                    zt = torch.as_tensor(zc[s : s + 512, None, :], device=device, dtype=torch.float32)
                    at = torch.as_tensor(ac[s : s + 512, None, :], device=device, dtype=torch.float32)
                    ae = lewm.action_encoder(at)
                    p = lewm.predict(zt, ae)[:, -1]
                    out.append(p.cpu().numpy())
                return np.concatenate(out, axis=0)

            summary["pusht_contact_diagnostic"] = {
                "regime_breakdown": {
                    "LeWM-Official": pusht_contact_regime_breakdown(va_split, _lewm_1step),
                    "Ridge-DMDc": pusht_contact_regime_breakdown(va_split, ridge_m.step_numpy),
                    "Bilinear-Koopman": pusht_contact_regime_breakdown(va_split, bilin_m.step_numpy),
                    "ResidualMLP-2L": pusht_contact_regime_breakdown(
                        va_split,
                        lambda zc, ac: mlp_ctrl.rollout_numpy(zc, ac[:, None, :])[:, 0, :],
                    ),
                }
            }

        off_succ = mpc_raw["LeWM-Official"]["episode_successes"]
        zero_succ = mpc_raw["LeWM + ZeroDyn"]["episode_successes"]
        models_summary: dict[str, Any] = {}
        for m_name, res in mpc_raw.items():
            sr, ci = single_rate_bootstrap_ci(res["episode_successes"])
            cmp_off = paired_mcnemar_and_bootstrap(res["episode_successes"], off_succ)
            cmp_zero = paired_mcnemar_and_bootstrap(res["episode_successes"], zero_succ)
            k_obj = k_refs[m_name]
            models_summary[m_name] = {
                "success_rate_pct": sr,
                "ci95_pct": ci,
                "episode_successes": res["episode_successes"],
                "replan_ms_per_env": res["replan_ms_per_env"],
                "step_ms_per_env": res["step_ms_per_env"],
                "cpu_rollout_replan_ms": cpu_bilin_ms if m_name == "LeWM + Bilinear-Koopman" else None,
                "fit_time_sec": None if k_obj is None else float(k_obj.fit_time_sec),
                "spectral_radius": None if k_obj is None else float(k_obj.spectral_radius()),
                "koopman_meta": None if k_obj is None else k_obj.metadata(),
                "delta_vs_official_pp": cmp_off["delta_pp"],
                "delta_vs_official_ci95_pp": cmp_off["delta_ci95_pp"],
                "mcnemar_p_vs_official": cmp_off["mcnemar_p"],
                "delta_vs_zerodyn_pp": cmp_zero["delta_pp"],
                "delta_vs_zerodyn_ci95_pp": cmp_zero["delta_ci95_pp"],
                "mcnemar_p_vs_zerodyn": cmp_zero["mcnemar_p"],
            }

        summary["envs"][env_key] = {
            "display_name": spec.display_name,
            "regime": spec.regime,
            "locked_history_len": locked_h,
            "locked_dinov2_mode": locked_dino_mode,
            "models": models_summary,
            "open_loop": open_loop,
        }

        del lewm, dino_enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary["branch_recommendation"] = recommend_phase3_branch(summary)
    (results_dir / "exp1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_text = render_exp1_markdown(summary)
    (args.artifact_dir / "EXP1_REPORT.md").write_text(md_text, encoding="utf-8")
    (ROOT / "EXP1_REPORT.md").write_text(md_text, encoding="utf-8")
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
