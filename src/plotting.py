"""Publication-grade 300-DPI colorblind-safe figure generation for lewm-koopman-audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


# Okabe-Ito colorblind-safe palette
PALETTE: dict[str, str] = {
    "LeWM-Official": "#0072B2",
    "LeWM + Ridge-DMDc": "#56B4E9",
    "LeWM + Bilinear-Koopman": "#009E73",
    "LeWM + DelayK-Koopman": "#E69F00",
    "Frozen-DINOv2 + Bilinear-Koopman": "#CC79A7",
    "LeWM + ZeroDyn": "#7F7F7F",
    "LeWM + ResidualMLP-2L": "#D55E00",
    # Exp 2 labels
    "LeWM-Enc + Transformer": "#0072B2",
    "LeWM-Enc + Bilinear-Koopman": "#009E73",
    "Pixel-VAE-Enc + Transformer": "#D55E00",
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "savefig.dpi": 300,
        }
    )


def plot_fig1_exp1_predictor_swap(
    exp1_summary: dict[str, Any],
    out_png: Path,
    out_pdf: Path | None = None,
) -> None:
    """Fig 1: Grouped bar chart of closed-loop MPC success across 4 official envs + planning latency."""
    _apply_pub_style()
    envs_present = [e for e in ("tworoom", "reacher", "pusht", "cube") if e in exp1_summary.get("envs", {})]
    env_labels = [exp1_summary["envs"][e].get("display_name", e) for e in envs_present]

    model_order = [
        "LeWM-Official",
        "LeWM + Ridge-DMDc",
        "LeWM + Bilinear-Koopman",
        "LeWM + DelayK-Koopman",
        "Frozen-DINOv2 + Bilinear-Koopman",
        "LeWM + ZeroDyn",
    ]
    models_present = [
        m for m in model_order if any(m in exp1_summary["envs"][e]["models"] for e in envs_present)
    ]

    fig, (ax_sr, ax_lat) = plt.subplots(
        1,
        2,
        figsize=(13.2, 4.8),
        gridspec_kw={"width_ratios": [2.7, 1.05]},
        dpi=300,
    )

    n_envs = len(envs_present)
    n_models = len(models_present)
    x = np.arange(n_envs)
    width = min(0.13, 0.80 / max(1, n_models))

    for idx, m in enumerate(models_present):
        offset = (idx - (n_models - 1) / 2.0) * width
        means, err_lo, err_hi = [], [], []
        for e in envs_present:
            m_rec = exp1_summary["envs"][e]["models"].get(m)
            if m_rec is None:
                means.append(0.0)
                err_lo.append(0.0)
                err_hi.append(0.0)
            else:
                sr = float(m_rec["success_rate_pct"])
                ci = m_rec.get("ci95_pct", [sr, sr])
                means.append(sr)
                err_lo.append(max(0.0, sr - float(ci[0])))
                err_hi.append(max(0.0, float(ci[1]) - sr))

        bars = ax_sr.bar(
            x + offset,
            means,
            width=width * 0.92,
            label=m,
            color=PALETTE.get(m, "#333333"),
            yerr=[err_lo, err_hi],
            capsize=2.2,
            error_kw={"elinewidth": 0.9, "alpha": 0.8},
            edgecolor="white",
            linewidth=0.5,
        )
        for bar, val, eh in zip(bars, means, err_hi):
            ax_sr.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + eh + 1.8,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )

    ax_sr.set_xticks(x)
    ax_sr.set_xticklabels(env_labels, fontweight="bold")
    ax_sr.set_ylabel("Closed-Loop MPC Success Rate (%)")
    ax_sr.set_ylim(0, 124)
    ax_sr.set_title("A. Closed-Loop CEM Planning Success (95% Paired Bootstrap CI)")
    ax_sr.legend(loc="upper center", fontsize=7.9, ncol=3, frameon=True)

    # Right panel: average planning latency (ms / MPC replan per env, log scale)
    lat_means = []
    for m in models_present:
        vals = [
            float(exp1_summary["envs"][e]["models"][m]["replan_ms_per_env"])
            for e in envs_present
            if m in exp1_summary["envs"][e]["models"]
        ]
        lat_means.append(float(np.mean(vals)) if vals else 0.1)

    y_pos = np.arange(len(models_present))
    short_names = [m.replace("LeWM + ", "").replace("Frozen-DINOv2 + ", "DINOv2 + ") for m in models_present]
    bars_lat = ax_lat.barh(
        y_pos,
        np.maximum(lat_means, 0.05),
        color=[PALETTE.get(m, "#333333") for m in models_present],
        edgecolor="white",
        height=0.62,
    )
    ax_lat.set_yticks(y_pos)
    ax_lat.set_yticklabels(short_names, fontsize=8.5)
    ax_lat.invert_yaxis()
    ax_lat.set_xscale("log")
    ax_lat.set_xlabel("Planning Latency (ms / replan, log scale)")
    ax_lat.set_title("B. CEM Replan Latency")
    max_lat = max(lat_means) if lat_means else 10.0
    ax_lat.set_xlim(left=min(0.05, min(lat_means) * 0.6), right=max_lat * 2.8)
    for bar, val in zip(bars_lat, lat_means):
        ax_lat.text(
            max(val, 0.05) * 1.12,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f} ms",
            va="center",
            ha="left",
            fontsize=8.0,
        )

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_exp2_2x2_distractors(
    exp2_summary: dict[str, Any],
    out_png: Path,
    out_pdf: Path | None = None,
) -> None:
    """Fig 2: 2x2 Relevance x Predictability distractor MPC success comparison."""
    _apply_pub_style()
    cells = [
        ("clean", "Clean (0,0)\nBaseline"),
        ("unpredictable_irrelevant", "Noisy-TV (0,1)\nUnpredictable · Irrelevant"),
        ("predictable_irrelevant", "Orbiting-Sprites (1,0)\nPredictable · Irrelevant"),
        ("unpredictable_relevant", "Action-Slip (1,1)\nUnpredictable · Relevant"),
    ]
    model_order = [
        "LeWM-Enc + Transformer",
        "LeWM-Enc + Bilinear-Koopman",
        "Pixel-VAE-Enc + Transformer",
        "Frozen-DINOv2 + Bilinear-Koopman",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), sharey=True, dpi=300)
    axes_flat = axes.reshape(-1)

    for ax, (cell_key, cell_title) in zip(axes_flat, cells):
        cell_data = exp2_summary.get("cells", {}).get(cell_key, {}).get("models", {})
        present = [m for m in model_order if m in cell_data]
        xs = np.arange(len(present))
        means, lo, hi = [], [], []
        for m in present:
            sr = float(cell_data[m]["success_rate_pct"])
            ci = cell_data[m].get("ci95_pct", [sr, sr])
            means.append(sr)
            lo.append(max(0.0, sr - float(ci[0])))
            hi.append(max(0.0, float(ci[1]) - sr))

        bars = ax.bar(
            xs,
            means,
            width=0.58,
            color=[PALETTE.get(m, "#444444") for m in present],
            yerr=[lo, hi],
            capsize=3.5,
            edgecolor="white",
        )
        for bar, val, eh in zip(bars, means, hi):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + eh + 2.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        short_lbls = [
            m.replace("-Enc + ", "\n+ ").replace("Frozen-DINOv2 + ", "DINOv2\n+ ")
            for m in present
        ]
        ax.set_xticks(xs)
        ax.set_xticklabels(short_lbls, fontsize=8.3)
        ax.set_ylim(0, 118)
        ax.set_title(cell_title, pad=8)

    axes[0, 0].set_ylabel("Closed-Loop MPC Success (%)")
    axes[1, 0].set_ylabel("Closed-Loop MPC Success (%)")
    env_label = exp2_summary.get("env_display_name", exp2_summary.get("env", ""))
    fig.suptitle(
        f"Experiment 2 — 2×2 Relevance × Predictability Distractor Audit ({env_label})",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(h_pad=2.2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_variance_allocation_and_rank(
    exp1_summary: dict[str, Any] | None,
    exp2_summary: dict[str, Any] | None,
    out_png: Path,
    out_pdf: Path | None = None,
) -> None:
    """Fig 3: Two-panel mechanistic diagnostic — (A) Control vs Distractor 5-fold CV R^2; (B) Rollout d_eff."""
    _apply_pub_style()
    fig, (ax_probe, ax_rank) = plt.subplots(
        1, 2, figsize=(13.8, 5.1), gridspec_kw={"width_ratios": [1.35, 1.0]}, dpi=300
    )

    # Panel A: Control R^2 vs Distractor R^2 across encoders in all 3 distracted cells
    if exp2_summary and "cells" in exp2_summary:
        probe_cells = [
            ("unpredictable_irrelevant", "Noisy-TV"),
            ("predictable_irrelevant", "Sprites"),
            ("unpredictable_relevant", "Slip"),
        ]
        enc_short = {
            "LeWM": "LeWM",
            "Pixel-VAE": "PixVAE",
            "Frozen-DINOv2": "DINOv2",
        }
        enc_order = ["LeWM", "Pixel-VAE", "Frozen-DINOv2"]
        entries_lbl, r2_ctrl_vals, r2_dist_vals = [], [], []
        group_boundaries: list[float] = []
        cursor = 0
        for c_idx, (c_key, c_short) in enumerate(probe_cells):
            probes = exp2_summary["cells"].get(c_key, {}).get("probes", {})
            added = 0
            for enc in enc_order:
                if enc in probes:
                    entries_lbl.append(f"{enc_short[enc]}\n({c_short})")
                    r2_ctrl_vals.append(max(0.0, float(probes[enc]["r2_ctrl"])))
                    r2_dist_vals.append(max(0.0, float(probes[enc]["r2_dist"])))
                    added += 1
            cursor += added
            if c_idx < len(probe_cells) - 1 and added > 0:
                group_boundaries.append(cursor - 0.5)

        x = np.arange(len(entries_lbl))
        w = 0.37
        b1 = ax_probe.bar(
            x - w / 2, r2_ctrl_vals, width=w,
            label=r"Control State $R^2_{\mathrm{ctrl}}$ (5-fold CV)", color="#0072B2", edgecolor="white"
        )
        b2 = ax_probe.bar(
            x + w / 2, r2_dist_vals, width=w,
            label=r"Distractor $R^2_{\mathrm{dist}}$ (5-fold CV)", color="#D55E00", edgecolor="white"
        )
        for bar in list(b1) + list(b2):
            v = bar.get_height()
            ax_probe.text(
                bar.get_x() + bar.get_width() / 2, v + 0.018, f"{v:.2f}",
                ha="center", va="bottom", fontsize=7.1, fontweight="bold"
            )
        for gx in group_boundaries:
            ax_probe.axvline(gx, color="#888888", linestyle=":", linewidth=1.0, alpha=0.8)
        ax_probe.set_xticks(x)
        ax_probe.set_xticklabels(entries_lbl, fontsize=7.9)
        ax_probe.set_ylim(0.0, 1.24)
        ax_probe.set_ylabel("Out-of-Sample 5-Fold Episode-CV $R^2$")
        ax_probe.set_title("A. Control vs. Distractor Latent Information Allocation")
        ax_probe.legend(loc="upper center", fontsize=8.2, ncol=2, frameon=True)
    else:
        ax_probe.text(0.5, 0.5, "Exp 2 probe results pending", ha="center", va="center")

    # Panel B: Effective Rank d_eff across rollout horizons h = 1, 5, 10, 20
    target_env_rec = None
    env_title = ""
    if exp1_summary and "envs" in exp1_summary:
        pref = "pusht" if "pusht" in exp1_summary["envs"] else next(iter(exp1_summary["envs"]), None)
        if pref is not None:
            target_env_rec = exp1_summary["envs"][pref].get("open_loop", {})
            env_title = exp1_summary["envs"][pref].get("display_name", pref)

    if target_env_rec:
        all_hs: set[int] = set()
        for m_name, ol_data in target_env_rec.items():
            horiz_dict = ol_data.get("horizons", {})
            hs = sorted(int(k) for k in horiz_dict.keys())
            deffs = [float(horiz_dict[str(h)].get("pred_d_eff", float("nan"))) for h in hs]
            if hs and np.any(np.isfinite(deffs)):
                all_hs.update(hs)
                ax_rank.plot(
                    hs,
                    deffs,
                    marker="o",
                    linewidth=2.0,
                    label=m_name,
                    color=PALETTE.get(m_name, "#333333"),
                )
        if all_hs:
            ax_rank.set_xticks(sorted(all_hs))
        ax_rank.set_xlabel("Open-Loop Rollout Horizon $h$ (5-step action blocks)")
        ax_rank.set_ylabel(r"Predicted Latent Effective Rank $d_{\mathrm{eff}}$")
        ax_rank.set_title(f"B. Latent Effective Rank vs. Horizon ({env_title})")
        ax_rank.legend(loc="best", fontsize=7.8)
    else:
        ax_rank.text(0.5, 0.5, "Open-loop effective rank data pending", ha="center", va="center")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
