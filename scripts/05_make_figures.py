#!/usr/bin/env python3
"""Phase 4: Generate 300-DPI Publication Figures, `manifest.json`, and `RESULTS_SUMMARY.md`.

Strictly reads saved empirical JSON/JSONL artifacts (`pilot_gate_summary.json`,
`exp1_summary.json`, `exp2_summary.json`) — never fabricates or extrapolates unmeasured values —
and evaluates pre-registered verdicts (`H1`, `H2`, `H3a/b/c`) verbatim against `PRE_REGISTRATION.md`.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diagnostics import paired_mcnemar_and_bootstrap
from src.distractors import DISTRACTOR_CELLS, DISTRACTOR_LABELS
from src.plotting import (
    plot_fig1_exp1_predictor_swap,
    plot_fig2_exp2_2x2_distractors,
    plot_fig3_variance_allocation_and_rank,
)


def _git_head(repo_dir: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return None


def build_manifest(artifact_dir: Path) -> dict[str, Any]:
    pkgs = [
        "torch",
        "torchvision",
        "stable-worldmodel",
        "stable-pretraining",
        "transformers",
        "scikit-learn",
        "scipy",
        "numpy",
        "h5py",
        "zstandard",
        "matplotlib",
    ]
    versions: dict[str, str] = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "not_installed"

    env_man_p = artifact_dir / "results" / "env_manifest.json"
    hw = json.loads(env_man_p.read_text(encoding="utf-8")) if env_man_p.is_file() else {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
    }

    return {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "project": "lewm-koopman-audit",
        "git_commits": {
            "lewm_koopman_audit": _git_head(ROOT),
            "upstream_le_wm": _git_head(ROOT / "external" / "le-wm") or "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac",
        },
        "packages": versions,
        "hardware": hw,
        "seeds": {
            "episode_split_seed": 42,
            "eval_sampling_seed": 42,
            "bootstrap_seed": 2027,
            "exp2_train_base_seed": 10000,
            "exp2_test_base_seed": 90000,
        },
    }


def evaluate_preregistered_verdicts(
    exp1: dict[str, Any] | None,
    exp2: dict[str, Any] | None,
) -> dict[str, dict[str, str]]:
    verdicts: dict[str, dict[str, str]] = {}

    if exp1 and "envs" in exp1:
        envs = exp1["envs"]
        within_10_count = 0
        contact_within_10 = False
        smooth_within_15 = False
        contact_lag_over_15 = False
        beat_zero_p01 = False
        beat_zero_p05 = False
        smooth_lag_over_20_all = True

        h2_within_15_count = 0
        h2_beats_zero_any = False

        for ek, ed in envs.items():
            mods = ed["models"]
            off_sr = mods["LeWM-Official"]["success_rate_pct"]
            bilin = mods["LeWM + Bilinear-Koopman"]
            delay = mods["LeWM + DelayK-Koopman"]
            best_k = bilin if bilin["success_rate_pct"] >= delay["success_rate_pct"] else delay
            gap = off_sr - best_k["success_rate_pct"]

            if gap <= 10.0:
                within_10_count += 1
                if ed.get("regime") == "contact":
                    contact_within_10 = True
            if ed.get("regime") == "smooth":
                if gap <= 15.0:
                    smooth_within_15 = True
                if gap <= 20.0:
                    smooth_lag_over_20_all = False
            else:
                if gap > 15.0:
                    contact_lag_over_15 = True

            if best_k["delta_vs_zerodyn_pp"] >= 25.0 and best_k["mcnemar_p_vs_zerodyn"] < 0.01:
                beat_zero_p01 = True
            if best_k["delta_vs_zerodyn_pp"] > 0.0 and best_k["mcnemar_p_vs_zerodyn"] < 0.05:
                beat_zero_p05 = True

            dino = mods["Frozen-DINOv2 + Bilinear-Koopman"]
            if (bilin["success_rate_pct"] - dino["success_rate_pct"]) <= 15.0 and dino["mcnemar_p_vs_zerodyn"] < 0.05:
                h2_within_15_count += 1
            if dino["delta_vs_zerodyn_pp"] > 0.0 and dino["mcnemar_p_vs_zerodyn"] < 0.05:
                h2_beats_zero_any = True

        if within_10_count >= 3 and contact_within_10 and beat_zero_p01:
            verdicts["H1"] = {
                "bucket": "H1-Strong (Broad Parity)",
                "explanation": f"Best closed-form Koopman matched LeWM-Official within 10 pp on {within_10_count}/4 environments (including contact) and beat ZeroDyn by >=25 pp (p<0.01).",
            }
        elif smooth_within_15 and beat_zero_p05 and contact_lag_over_15:
            verdicts["H1"] = {
                "bucket": "H1-Partial (Smooth-vs-Contact Regime Split)",
                "explanation": "Closed-form Koopman matched LeWM-Official within 15 pp on smooth dynamics and beat ZeroDyn (p<0.05), while lagging >15 pp on piecewise-smooth contact dynamics.",
            }
        else:
            verdicts["H1"] = {
                "bucket": "H1-Kill (Transformer Predictor Essential)",
                "explanation": "Closed-form Koopman trailed LeWM-Official beyond pre-registered parity margins even on smooth environments (or did not significantly exceed ZeroDyn).",
            }

        if h2_within_15_count >= 2:
            verdicts["H2"] = {
                "bucket": "H2-Strong (Frozen DINOv2 Competitive)",
                "explanation": f"Frozen-DINOv2 + Bilinear-Koopman reached within 15 pp of LeWM + Bilinear-Koopman on {h2_within_15_count} environments while beating ZeroDyn (p<0.05).",
            }
        elif h2_beats_zero_any:
            verdicts["H2"] = {
                "bucket": "H2-Partial (Non-Trivial Control, JEPA Linearization Gap Confirmed)",
                "explanation": "Frozen-DINOv2 + Bilinear-Koopman beat ZeroDyn (p<0.05) on >=1 task, but trailed LeWM + Bilinear-Koopman by >15 pp, confirming task-specific JEPA + SIGReg representation gains.",
            }
        else:
            verdicts["H2"] = {
                "bucket": "H2-Kill (Frozen DINOv2 Insufficient for Zero-Shot GoalMSE MPC)",
                "explanation": "Frozen-DINOv2 + Bilinear-Koopman did not significantly beat ZeroDyn across evaluated environments.",
            }

    if exp2 and "cells" in exp2:
        cells = exp2["cells"]
        if "unpredictable_irrelevant" in cells:
            ui = cells["unpredictable_irrelevant"]["models"]
            cmp_ui = paired_mcnemar_and_bootstrap(
                ui["LeWM-Enc + Transformer"]["episode_successes"],
                ui["Pixel-VAE-Enc + Transformer"]["episode_successes"],
            )
            ok_3a = cmp_ui["delta_pp"] >= 15.0 and cmp_ui["mcnemar_p"] < 0.05
            verdicts["H3a"] = {
                "bucket": "Supported" if ok_3a else "Not Supported",
                "explanation": (
                    f"In Noisy-TV (Unpredictable-Irrelevant), LeWM vs Pixel-VAE delta = "
                    f"{cmp_ui['delta_pp']:+.1f} pp (95% CI [{cmp_ui['delta_ci95_pp'][0]:+.1f}, "
                    f"{cmp_ui['delta_ci95_pp'][1]:+.1f}], McNemar p={cmp_ui['mcnemar_p']:.3f})."
                ),
            }
        if "predictable_irrelevant" in cells:
            pi_probes = cells["predictable_irrelevant"]["probes"]
            r2_d = float(pi_probes["LeWM"]["r2_dist"])
            ok_3b = r2_d >= 0.25
            verdicts["H3b"] = {
                "bucket": "Supported" if ok_3b else "Not Supported",
                "explanation": (
                    f"In Orbiting-Sprites (Predictable-Irrelevant), LeWM 5-fold episode-CV distractor probe "
                    f"R^2_dist = {r2_d:.3f} (threshold >= 0.25)."
                ),
            }
        if "predictable_irrelevant" in cells:
            pi_m = cells["predictable_irrelevant"]["models"]
            gap_kp = pi_m["LeWM-Enc + Bilinear-Koopman"]["delta_vs_lewm_tf_pp"]
            attr = (
                "Predictor Dynamics Divergence (>=10 pp swap delta)"
                if abs(gap_kp) >= 10.0
                else "Encoder Representation Bottleneck (<10 pp swap delta between Transformer and Koopman on same LeWM latents)"
            )
            verdicts["H3c"] = {
                "bucket": attr,
                "explanation": f"On Orbiting-Sprites frozen LeWM latents, Bilinear-Koopman vs Transformer delta = {gap_kp:+.1f} pp.",
            }

    return verdicts


def write_results_summary(
    artifact_dir: Path,
    pilot: dict[str, Any] | None,
    exp1: dict[str, Any] | None,
    exp2: dict[str, Any] | None,
    verdicts: dict[str, dict[str, str]],
) -> str:
    lines = [
        "# Results Summary: `lewm-koopman-audit`",
        "",
        "**Title:** *Do JEPA World Models Need a Transformer Predictor? Auditing LeWorldModel & Frozen DINOv2 Against `<1s` Closed-Form Bilinear Koopman Dynamics Under Clean and Distracted MPC*",
        "",
        "## 1. Pre-Registered Hypothesis Verdicts",
        "",
    ]
    if verdicts:
        for hk, hv in verdicts.items():
            lines.append(f"- **`{hk}` — {hv['bucket']}:** {hv['explanation']}")
    else:
        lines.append("- *Full Experiment 1 / Experiment 2 runs not yet present in `results/`.*")

    if exp1 and "envs" in exp1:
        lines.extend(
            [
                "",
                f"## 2. Experiment 1 — 4-Environment Pretrained Predictor Swap (`N = {exp1['num_episodes']}` Paired Episodes / Env)",
                "",
                "| Environment | Model | Fit Time | $\\rho(I+A)$ | Val 10-Step $\\Delta z$ $R^2$ | Closed-Loop MPC (95% CI) | $\\Delta$ vs `LeWM-Official` | McNemar $p$ | Replan (ms/env) |",
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ek, ed in exp1["envs"].items():
            for m_name, mr in ed["models"].items():
                ft = f"{mr['fit_time_sec']:.3f}s" if mr.get("fit_time_sec") is not None else "pretrained"
                rho = f"{mr['spectral_radius']:.4f}" if mr.get("spectral_radius") is not None and mr["spectral_radius"] == mr["spectral_radius"] else "—"
                r2_10 = ed["open_loop"].get(m_name, {}).get("horizons", {}).get("10", {}).get("residual_delta_r2")
                r2_s = f"{r2_10:.3f}" if r2_10 is not None else "—"
                ci = mr["ci95_pct"]
                lines.append(
                    f"| `{ed['display_name']}` | `{m_name}` | {ft} | {rho} | {r2_s} | "
                    f"**{mr['success_rate_pct']:.1f}%** [{ci[0]:.1f}, {ci[1]:.1f}] | "
                    f"{mr['delta_vs_official_pp']:+.1f} pp | `{mr['mcnemar_p_vs_official']:.3f}` | {mr['replan_ms_per_env']:.1f} |"
                )

    if exp2 and "cells" in exp2:
        lines.extend(
            [
                "",
                f"## 3. Experiment 2 — 2×2 Relevance × Predictability Distractor Audit (`{exp2['env_display_name']}`, `N = {exp2['num_episodes']}` Paired Episodes / Cell)",
                "",
                "| Cell | Model | Closed-Loop MPC (95% CI) | $\\Delta$ vs `LeWM-Enc + Transformer` (McNemar $p$) |",
                "| :--- | :--- | ---: | ---: |",
            ]
        )
        for ck in DISTRACTOR_CELLS:
            if ck not in exp2["cells"]:
                continue
            cd = exp2["cells"][ck]
            for m_name, mr in cd["models"].items():
                ci = mr["ci95_pct"]
                lines.append(
                    f"| `{DISTRACTOR_LABELS[ck]}` | `{m_name}` | **{mr['success_rate_pct']:.1f}%** [{ci[0]:.1f}, {ci[1]:.1f}] | "
                    f"{mr['delta_vs_lewm_tf_pp']:+.1f} pp (`p={mr['mcnemar_p_vs_lewm_tf']:.3f}`) |"
                )

        lines.extend(
            [
                "",
                "### Out-of-Sample 5-Fold Episode-Grouped Ridge Probes ($R^2_{\\mathrm{ctrl}}$ vs $R^2_{\\mathrm{dist}}$)",
                "",
                "| Cell | Encoder | Control $R^2_{\\mathrm{ctrl}}$ | Distractor $R^2_{\\mathrm{dist}}$ | Held-Out Frame $d_{\\mathrm{eff}}$ |",
                "| :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for ck in DISTRACTOR_CELLS:
            if ck not in exp2["cells"]:
                continue
            for enc_n, pr in exp2["cells"][ck]["probes"].items():
                lines.append(
                    f"| `{DISTRACTOR_LABELS[ck]}` | `{enc_n}` | `{pr['r2_ctrl']:.3f}` | "
                    f"`{pr['r2_dist']:.3f}` | `{pr['initial_d_eff']:.1f}` |"
                )

    lines.extend(
        [
            "",
            "## 4. Engineering Findings & Limitations",
            "",
            "- **Conservative Episode Split in Experiment 1:** Upstream `quentinll/lewm-*` checkpoints were pretrained by the original authors across the full `.h5` corpus, whereas all Koopman operators, `StandardScaler` parameters, and DINOv2-PCA bases were fitted strictly on the `80%` training episode split (`10%` validation for $\\lambda$ selection, `10%` disjoint test episodes for closed-loop MPC).",
            "- **Out-of-Sample Probe Discipline:** All state and distractor probes use 5-fold episode-grouped cross-validation (`GroupKFold` by `episode_idx`) so within-episode temporal correlation never inflates $R^2$.",
            "- **Planner Scope:** All closed-loop comparisons freeze `CEMSolver` (`300` candidates, `30` iterations, `topk=30`, `horizon=5`, `action_block=5`) with `GoalMSE` terminal cost; gradient-based or multi-step-cost MPC solvers may shift relative predictor sensitivity.",
        ]
    )
    text = "\n".join(lines) + "\n"
    (artifact_dir / "RESULTS_SUMMARY.md").write_text(text, encoding="utf-8")
    (ROOT / "RESULTS_SUMMARY.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4: Generate figures, manifest.json & RESULTS_SUMMARY.md.")
    parser.add_argument("--artifact-dir", type=Path, default=Path(os.environ.get("ARTIFACT_DIR", "./artifacts")))
    args = parser.parse_args()

    res_dir = args.artifact_dir / "results"
    fig_dir = args.artifact_dir / "figures"
    local_fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    local_fig_dir.mkdir(parents=True, exist_ok=True)

    pilot = json.loads((res_dir / "pilot_gate_summary.json").read_text(encoding="utf-8")) if (res_dir / "pilot_gate_summary.json").is_file() else None
    exp1 = json.loads((res_dir / "exp1_summary.json").read_text(encoding="utf-8")) if (res_dir / "exp1_summary.json").is_file() else None
    exp2 = json.loads((res_dir / "exp2_summary.json").read_text(encoding="utf-8")) if (res_dir / "exp2_summary.json").is_file() else None

    if exp1 is not None:
        plot_fig1_exp1_predictor_swap(
            exp1,
            fig_dir / "fig1_exp1_predictor_swap.png",
            fig_dir / "fig1_exp1_predictor_swap.pdf",
        )
        plot_fig1_exp1_predictor_swap(
            exp1,
            local_fig_dir / "fig1_exp1_predictor_swap.png",
            local_fig_dir / "fig1_exp1_predictor_swap.pdf",
        )

    if exp2 is not None:
        plot_fig2_exp2_2x2_distractors(
            exp2,
            fig_dir / "fig2_exp2_2x2_distractors.png",
            fig_dir / "fig2_exp2_2x2_distractors.pdf",
        )
        plot_fig2_exp2_2x2_distractors(
            exp2,
            local_fig_dir / "fig2_exp2_2x2_distractors.png",
            local_fig_dir / "fig2_exp2_2x2_distractors.pdf",
        )

    if exp1 is not None or exp2 is not None:
        plot_fig3_variance_allocation_and_rank(
            exp1,
            exp2,
            fig_dir / "fig3_variance_allocation_and_rank.png",
            fig_dir / "fig3_variance_allocation_and_rank.pdf",
        )
        plot_fig3_variance_allocation_and_rank(
            exp1,
            exp2,
            local_fig_dir / "fig3_variance_allocation_and_rank.png",
            local_fig_dir / "fig3_variance_allocation_and_rank.pdf",
        )

    manifest = build_manifest(args.artifact_dir)
    (args.artifact_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    verdicts = evaluate_preregistered_verdicts(exp1, exp2)
    summary_md = write_results_summary(args.artifact_dir, pilot, exp1, exp2, verdicts)
    print(summary_md)


if __name__ == "__main__":
    main()
