# `lewm-koopman-audit`

**Do JEPA World Models Need a Transformer Predictor? Auditing `LeWorldModel` & Frozen `DINOv2` Against `<1s` Closed-Form Bilinear Koopman Dynamics Under Clean and Distracted MPC**

Pre-registered empirical study auditing [`LeWorldModel`](https://github.com/lucas-maes/le-wm) (`arXiv:2603.19312`) and [`stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel) (`v0.1.1`) across:

1. **Experiment 1 (Pretrained Predictor Swap Across 4 Official Environments):** Replaces `LeWM`'s 6-layer causal AdaLN Transformer `Predictor` with `<1s` CPU closed-form `float64` Koopman operators (`Ridge-DMDc`, `Bilinear-Koopman`, and `H_hist=3` `DelayK-Koopman`), an identity-copy control (`ZeroDyn`), and a zero-JEPA visual baseline (`Frozen-DINOv2 + Bilinear-Koopman`) under an identical frozen `CEMSolver` + `GoalMSE` planner on `TwoRoom`, `Reacher`, `PushT`, and `OGBench-Cube`.
2. **Experiment 2 (2×2 Relevance × Predictability Distractor Study):** Ceteris-paribus training and 4-way encoder/predictor swap comparing `LeWM` (end-to-end JEPA + `SIGReg`) against a matched `Pixel-VAE` world model across `Clean`, `Unpredictable-Irrelevant` (Noisy-TV), `Predictable-Irrelevant` (Orbiting Sprites), and `Unpredictable-Relevant` (Stochastic Action Slip), paired with 5-fold episode-grouped ridge probes ($R^2_{\text{ctrl}}$, $R^2_{\text{dist}}$) and multi-step effective rank ($d_{\text{eff}}$).

See [`PRE_REGISTRATION.md`](PRE_REGISTRATION.md) for frozen hypotheses, hard pilot gates, validation-only hyperparameter selection rules, and outcome verdicts.

---

## Repository Structure

```text
lewm-koopman-audit/
├── PRE_REGISTRATION.md          # Pre-registered hypotheses, controls & verdicts
├── colab_lewm_audit.ipynb       # Clean GitHub-synced Colab GPU runner (checkpointed)
├── requirements.txt             # Pinned dependencies
├── pytest.ini
├── external/le-wm/              # Upstream lucas-maes/le-wm snapshot
├── src/
│   ├── data_utils.py            # Streaming HF .zst/.tar.zst loader, episode splits & latent caching
│   ├── koopman.py               # float64 Ridge-DMDc, Bilinear-Koopman, DelayK-Koopman & ResidualMLP
│   ├── wrappers.py              # stable-worldmodel Dynamics wrappers (ZeroDyn, Koopman, Frozen-DINOv2)
│   ├── distractors.py           # 2x2 Relevance x Predictability gymnasium wrappers
│   ├── pixel_vae.py             # Ceteris-paribus Pixel-VAE world model (matched ViT-tiny + Predictor)
│   ├── diagnostics.py           # Residual delta-R^2, d_eff, 5-fold CV probes, McNemar & bootstrap CIs
│   └── plotting.py              # 300-DPI publication figures
├── scripts/
│   ├── 01_pilot_gate.py         # Phase 1: Hard Pilot Gate (TwoRoom & PushT, Gates 1A-1D)
│   ├── 02_run_exp1_swap.py      # Phase 2: 4-environment predictor swap + Branch B contact diagnostic
│   ├── 03_collect_and_train_exp2.py  # Phase 3a: 2x2 dataset collection & LeWM vs Pixel-VAE training
│   ├── 04_eval_exp2_and_probes.py    # Phase 3b: 4-way MPC evaluation & variance-allocation probes
│   └── 05_make_figures.py       # Phase 4: Figures, manifest.json & RESULTS_SUMMARY.md
└── tests/
    └── test_koopman_and_wrappers.py  # Math, shape & zero-leakage unit tests
```

## Quick Reproduction (Colab L4 / Linux CUDA GPU)

1. Open `colab_lewm_audit.ipynb` on a Colab GPU runtime (NVIDIA L4 recommended) with Google Drive mounted.
2. Run **Phase 1 (`STAGE = "pilot"`)** first and inspect `PILOT_GATE_REPORT.md` (Checkpoint 1).
3. Run **Phase 2 (`STAGE = "exp1"`)** and inspect `EXP1_REPORT.md` (Checkpoint 2).
4. Run **Phase 3 (`STAGE = "exp2"`)** and **Phase 4 (`STAGE = "figures"`)** to produce `figures/fig1..3.png`, `manifest.json`, and `RESULTS_SUMMARY.md`.
