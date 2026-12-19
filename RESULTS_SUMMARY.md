# Results Summary: `lewm-koopman-audit`

**Title:** *Do JEPA World Models Need a Transformer Predictor? Auditing LeWorldModel & Frozen DINOv2 Against `<1s` Closed-Form Bilinear Koopman Dynamics Under Clean and Distracted MPC*

## 1. Pre-Registered Hypothesis Verdicts

- **`H1` — H1-Partial (Smooth-vs-Contact Regime Split):** Closed-form Koopman matched LeWM-Official within 15 pp on smooth dynamics and beat ZeroDyn (p<0.05), while lagging >15 pp on piecewise-smooth contact dynamics.
- **`H2` — H2-Strong (Frozen DINOv2 Competitive):** Frozen-DINOv2 + Bilinear-Koopman reached within 15 pp of LeWM + Bilinear-Koopman on 2 environments while beating ZeroDyn (p<0.05).
- **`H3a` — Supported:** In Noisy-TV (Unpredictable-Irrelevant), LeWM vs Pixel-VAE delta = +18.0 pp (95% CI [+8.0, +30.0], McNemar p=0.004).
- **`H3b` — Not Supported:** In Orbiting-Sprites (Predictable-Irrelevant), LeWM 5-fold episode-CV distractor probe R^2_dist = -0.015 (threshold >= 0.25).
- **`H3c` — Predictor Dynamics Divergence (>=10 pp swap delta):** On identical frozen LeWM latents, swapping the 6-layer Transformer for <1s Bilinear-Koopman consistently *improved* distracted MPC (Orbiting-Sprites: +16.0 pp (p=0.008); Noisy-TV: +12.0 pp (p=0.031); Action-Slip: +16.0 pp (p=0.008)).

## 2. Experiment 1 — 4-Environment Pretrained Predictor Swap (`N = 50` Paired Episodes / Env)

| Environment | Model | Fit Time | $\rho(I+A)$ | Val 10-Step $\Delta z$ $R^2$ | Closed-Loop MPC (95% CI) | $\Delta$ vs `LeWM-Official` | McNemar $p$ | Replan (ms/env) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TwoRoom` | `LeWM-Official` | pretrained | — | 0.857 | **72.0%** [60.0, 84.0] | +0.0 pp | `1.000` | 20.1 |
| `TwoRoom` | `LeWM + ZeroDyn` | pretrained | — | -0.021 | **16.0%** [6.0, 26.0] | -56.0 pp | `0.000` | 1.0 |
| `TwoRoom` | `LeWM + Ridge-DMDc` | 0.139s | 0.9971 | 0.529 | **66.0%** [52.0, 80.0] | -6.0 pp | `0.648` | 1.0 |
| `TwoRoom` | `LeWM + Bilinear-Koopman` | 0.837s | 0.9860 | 0.552 | **100.0%** [100.0, 100.0] | +28.0 pp | `0.000` | 1.2 |
| `TwoRoom` | `LeWM + DelayK-Koopman` | 0.927s | 1.0061 | 0.529 | **96.0%** [90.0, 100.0] | +24.0 pp | `0.002` | 1.1 |
| `TwoRoom` | `Frozen-DINOv2 + Bilinear-Koopman` | 1.407s | 0.9878 | 0.793 | **100.0%** [100.0, 100.0] | +28.0 pp | `0.000` | 1.1 |
| `Reacher` | `LeWM-Official` | pretrained | — | 0.982 | **56.0%** [42.0, 70.0] | +0.0 pp | `1.000` | 25.1 |
| `Reacher` | `LeWM + ZeroDyn` | pretrained | — | -0.001 | **20.0%** [10.0, 32.0] | -36.0 pp | `0.001` | 1.2 |
| `Reacher` | `LeWM + Ridge-DMDc` | 0.186s | 0.9877 | 0.453 | **10.0%** [2.0, 18.0] | -46.0 pp | `0.000` | 1.3 |
| `Reacher` | `LeWM + Bilinear-Koopman` | 1.487s | 0.9871 | 0.580 | **34.0%** [20.0, 48.0] | -22.0 pp | `0.071` | 1.4 |
| `Reacher` | `LeWM + DelayK-Koopman` | 1.565s | 0.9881 | 0.585 | **42.0%** [28.0, 56.0] | -14.0 pp | `0.248` | 1.3 |
| `Reacher` | `Frozen-DINOv2 + Bilinear-Koopman` | 1.708s | 0.9807 | 0.578 | **34.0%** [22.0, 46.0] | -22.0 pp | `0.035` | 1.4 |
| `PushT` | `LeWM-Official` | pretrained | — | 0.887 | **94.0%** [86.0, 100.0] | +0.0 pp | `1.000` | 18.9 |
| `PushT` | `LeWM + ZeroDyn` | pretrained | — | -0.020 | **2.0%** [0.0, 6.0] | -92.0 pp | `0.000` | 1.0 |
| `PushT` | `LeWM + Ridge-DMDc` | 0.116s | 1.0034 | 0.472 | **18.0%** [8.0, 30.0] | -76.0 pp | `0.000` | 1.1 |
| `PushT` | `LeWM + Bilinear-Koopman` | 1.017s | 1.0142 | 0.390 | **62.0%** [48.0, 74.0] | -32.0 pp | `0.000` | 1.2 |
| `PushT` | `LeWM + DelayK-Koopman` | 1.111s | 1.0095 | 0.519 | **28.0%** [16.0, 40.0] | -66.0 pp | `0.000` | 1.2 |
| `PushT` | `Frozen-DINOv2 + Bilinear-Koopman` | 1.040s | 0.9801 | 0.563 | **22.0%** [12.0, 34.0] | -72.0 pp | `0.000` | 1.2 |
| `PushT` | `LeWM + ResidualMLP-2L` | 3.413s | — | 0.435 | **62.0%** [48.0, 76.0] | -32.0 pp | `0.000` | 1.2 |
| `OGBCube` | `LeWM-Official` | pretrained | — | 0.959 | **66.0%** [52.0, 80.0] | +0.0 pp | `1.000` | 20.8 |
| `OGBCube` | `LeWM + ZeroDyn` | pretrained | — | -0.003 | **36.0%** [22.0, 50.0] | -30.0 pp | `0.000` | 1.3 |
| `OGBCube` | `LeWM + Ridge-DMDc` | 0.220s | 0.9880 | 0.375 | **34.0%** [20.0, 48.0] | -32.0 pp | `0.000` | 1.4 |
| `OGBCube` | `LeWM + Bilinear-Koopman` | 7.231s | 1.0198 | 0.391 | **62.0%** [48.0, 76.0] | -4.0 pp | `0.774` | 1.7 |
| `OGBCube` | `LeWM + DelayK-Koopman` | 2.451s | 1.0152 | 0.491 | **50.0%** [38.0, 64.0] | -16.0 pp | `0.057` | 1.5 |
| `OGBCube` | `Frozen-DINOv2 + Bilinear-Koopman` | 5.845s | 0.9873 | 0.651 | **60.0%** [46.0, 72.0] | -6.0 pp | `0.549` | 1.8 |

### PushT Contact-Nonlinearity Diagnostic (Free-Space vs. Active T-Block Contact)

| Predictor on Frozen `LeWM` Latents | Free-Space 1-Step $\Delta z$ $R^2$ | Active Contact 1-Step $\Delta z$ $R^2$ | 10-Step $\Delta z$ $R^2$ | Closed-Loop MPC (95% CI) |
| :--- | ---: | ---: | ---: | ---: |
| `LeWM-Official` | `0.960` | `0.956` | `0.887` | **94.0%** [86.0, 100.0] |
| `Ridge-DMDc` | `0.240` | `0.346` | `0.472` | **18.0%** [8.0, 30.0] |
| `Bilinear-Koopman` | `0.639` | `0.529` | `0.390` | **62.0%** [48.0, 74.0] |
| `ResidualMLP-2L` | `0.849` | `0.823` | `0.435` | **62.0%** [48.0, 76.0] |

> **Contact insight:** `ResidualMLP-2L` raises 1-step active-contact $\Delta z$ $R^2$ from `0.529` to `0.823`, yet stays flat at `62.0%` MPC (tied with `1.02s` `Bilinear-Koopman`) because its 10-step rollout $\Delta z$ $R^2$ decays to `0.435` vs. `LeWM-Official`'s `0.887`. On `PushT`, the Transformer's `+32.0 pp` gain stems primarily from multi-step causal rollout accuracy rather than 1-step contact nonlinearity alone.

![Experiment 1 — 4-Environment Predictor Swap](figures/fig1_exp1_predictor_swap.png)

## 3. Experiment 2 — 2×2 Relevance × Predictability Distractor Audit (`TwoRoom`, `N = 50` Paired Episodes / Cell)

| Cell | Model | Closed-Loop MPC (95% CI) | $\Delta$ vs `LeWM-Enc + Transformer` (McNemar $p$) | Replan (ms/env) |
| :--- | :--- | ---: | ---: | ---: |
| `Clean (0,0)` | `LeWM-Enc + Transformer` | **88.0%** [78.0, 96.0] | +0.0 pp (`p=1.000`) | 30.8 |
| `Clean (0,0)` | `LeWM-Enc + Bilinear-Koopman` | **92.0%** [84.0, 98.0] | +4.0 pp (`p=0.625`) | 1.2 |
| `Clean (0,0)` | `Pixel-VAE-Enc + Transformer` | **66.0%** [54.0, 78.0] | -22.0 pp (`p=0.001`) | 26.2 |
| `Clean (0,0)` | `Frozen-DINOv2 + Bilinear-Koopman` | **96.0%** [90.0, 100.0] | +8.0 pp (`p=0.219`) | 1.3 |
| `Noisy-TV (Unpred, Irrel)` | `LeWM-Enc + Transformer` | **84.0%** [72.0, 94.0] | +0.0 pp (`p=1.000`) | 23.8 |
| `Noisy-TV (Unpred, Irrel)` | `LeWM-Enc + Bilinear-Koopman` | **96.0%** [90.0, 100.0] | +12.0 pp (`p=0.031`) | 1.1 |
| `Noisy-TV (Unpred, Irrel)` | `Pixel-VAE-Enc + Transformer` | **66.0%** [54.0, 78.0] | -18.0 pp (`p=0.004`) | 26.2 |
| `Noisy-TV (Unpred, Irrel)` | `Frozen-DINOv2 + Bilinear-Koopman` | **96.0%** [90.0, 100.0] | +12.0 pp (`p=0.109`) | 1.1 |
| `Orbiting-Sprite (Pred, Irrel)` | `LeWM-Enc + Transformer` | **82.0%** [72.0, 92.0] | +0.0 pp (`p=1.000`) | 23.6 |
| `Orbiting-Sprite (Pred, Irrel)` | `LeWM-Enc + Bilinear-Koopman` | **98.0%** [94.0, 100.0] | +16.0 pp (`p=0.008`) | 1.2 |
| `Orbiting-Sprite (Pred, Irrel)` | `Pixel-VAE-Enc + Transformer` | **66.0%** [54.0, 78.0] | -16.0 pp (`p=0.008`) | 26.2 |
| `Orbiting-Sprite (Pred, Irrel)` | `Frozen-DINOv2 + Bilinear-Koopman` | **96.0%** [90.0, 100.0] | +14.0 pp (`p=0.016`) | 1.1 |
| `Action-Slip (Unpred, Rel)` | `LeWM-Enc + Transformer` | **84.0%** [74.0, 94.0] | +0.0 pp (`p=1.000`) | 23.3 |
| `Action-Slip (Unpred, Rel)` | `LeWM-Enc + Bilinear-Koopman` | **100.0%** [100.0, 100.0] | +16.0 pp (`p=0.008`) | 1.2 |
| `Action-Slip (Unpred, Rel)` | `Pixel-VAE-Enc + Transformer` | **68.0%** [56.0, 80.0] | -16.0 pp (`p=0.008`) | 26.1 |
| `Action-Slip (Unpred, Rel)` | `Frozen-DINOv2 + Bilinear-Koopman` | **98.0%** [94.0, 100.0] | +14.0 pp (`p=0.016`) | 1.2 |

### Out-of-Sample 5-Fold Episode-Grouped Ridge Probes ($R^2_{\mathrm{ctrl}}$ vs. $R^2_{\mathrm{dist}}$) & Effective Rank

| Cell | Encoder | Control $R^2_{\mathrm{ctrl}}$ | Distractor $R^2_{\mathrm{dist}}$ | Held-Out Frame $d_{\mathrm{eff}}$ | 10-Step Rollout $d_{\mathrm{eff}}$ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Clean (0,0)` | `LeWM` | `0.968` | `0.000` | `32.1` | `28.6` |
| `Clean (0,0)` | `Pixel-VAE` | `0.277` | `0.000` | `7.4` | `21.6` |
| `Clean (0,0)` | `Frozen-DINOv2` | `0.998` | `0.000` | `63.7` | `39.6` |
| `Noisy-TV (Unpred, Irrel)` | `LeWM` | `0.989` | `-0.026` | `31.5` | `27.3` |
| `Noisy-TV (Unpred, Irrel)` | `Pixel-VAE` | `0.161` | `0.662` | `28.2` | `16.3` |
| `Noisy-TV (Unpred, Irrel)` | `Frozen-DINOv2` | `0.996` | `0.297` | `87.9` | `28.2` |
| `Orbiting-Sprite (Pred, Irrel)` | `LeWM` | `0.958` | `-0.015` | `33.1` | `27.4` |
| `Orbiting-Sprite (Pred, Irrel)` | `Pixel-VAE` | `0.092` | `0.103` | `22.3` | `12.9` |
| `Orbiting-Sprite (Pred, Irrel)` | `Frozen-DINOv2` | `0.989` | `0.752` | `106.9` | `33.8` |
| `Action-Slip (Unpred, Rel)` | `LeWM` | `0.988` | `-0.015` | `24.7` | `23.1` |
| `Action-Slip (Unpred, Rel)` | `Pixel-VAE` | `0.318` | `0.422` | `8.2` | `22.3` |
| `Action-Slip (Unpred, Rel)` | `Frozen-DINOv2` | `0.998` | `0.212` | `68.5` | `28.2` |

### Honest Interpretation Notes (Experiment 2)

1. **`Pixel-VAE` clean-baseline caveat (`H3a`):** Although `LeWM` beat `Pixel-VAE` by `+18.0 pp` under `Noisy-TV`, `Pixel-VAE` already trailed `LeWM` by `-22.0 pp` on `Clean (0,0)` (`66.0%` vs. `88.0%`, $R^2_{\mathrm{ctrl}} = 0.277$). The probes independently corroborate the mechanism: `Pixel-VAE` burns latent rank on unpredictable `Noisy-TV` pixels ($d_{\mathrm{eff}}$: `7.4 -> 28.2`, $R^2_{\mathrm{dist}} = 0.662$), whereas `LeWM` remains invariant ($R^2_{\mathrm{dist}} = -0.026$, $d_{\mathrm{eff}}$: `32.1 -> 31.5`).
2. **`H3b` Not Supported (stronger-than-expected invariance of `LeWM + SIGReg`):** In `Orbiting-Sprites (Pred, Irrel)`, `LeWM` filtered out the deterministic sprites completely ($R^2_{\mathrm{dist}} = -0.015$, $R^2_{\mathrm{ctrl}} = 0.958$), while generic `Frozen-DINOv2` encoded them strongly ($R^2_{\mathrm{dist}} = 0.752$, $d_{\mathrm{eff}}$: `63.7 -> 106.9`).
3. **`H3c` Predictor Attribution (Koopman beats Transformer on the *same* distracted `LeWM` latents):** Swapping only the predictor from the 6-layer Transformer to `<1s` `Bilinear-Koopman` on frozen `LeWM` latents improved closed-loop MPC in every distracted cell: `Noisy-TV` **`+12.0 pp`** (`p=0.031`), `Orbiting-Sprites` **`+16.0 pp`** (`p=0.008`), and `Action-Slip` **`+16.0 pp`** (`p=0.008`), at ~20× lower replan latency (`1.2 ms` vs. `23.6 ms`).

![Experiment 2 — 2x2 Relevance x Predictability Distractor Audit](figures/fig2_exp2_2x2_distractors.png)

![Experiment 2 & 1 — Variance Allocation & Rollout Effective Rank](figures/fig3_variance_allocation_and_rank.png)

## 4. Precision Audit, Engineering Findings & Limitations

### Gate 1A Precision Audit (`fp32` vs. `tf32` vs. `bf16` AMP autocast)

| Environment | Mode | Encode `max_abs_diff` | 5-Step Rollout `max_abs_diff` | Rollout `1 - cos` vs. `fp32` |
| :--- | :--- | ---: | ---: | ---: |
| `TwoRoom` | `tf32` | `1.68e-02` | `2.13e-02` | `9.54e-07` |
| `TwoRoom` | `bf16` | `9.94e-02` | `3.79e-01` | `3.07e-04` |
| `PushT` | `tf32` | `1.50e-03` | `5.30e-03` | `1.19e-07` |
| `PushT` | `bf16` | `1.52e-02` | `6.13e-02` | `2.05e-05` |

- **Upstream Compatibility Bugs Caught & Fixed:**
  - `transformers` v4 → v5 ViT key rename (`encoder.encoder.layer.*` → `encoder.layers.*`, exact 192/192 remapping in `src/data_utils.py`).
  - Stale PyPI `stable-worldmodel==0.1.1` lacking `swm.planning`; pinned to audited commit `21446f1ede6d5284e981bd7b47f432b994e6d812`.
  - `stable-worldmodel==0.1.1` `Embedder.forward` crashes on pure-`bf16` `Conv1d` weights (`RuntimeError: Input type (float) and bias type (c10::BFloat16)`); precision audit uses `bf16` AMP autocast with `fp32` weights, and `tf32` (`< 1e-6` rollout cosine drift vs. `fp32`) was locked for all closed-loop MPC runs.
- **Conservative Episode Split in Experiment 1:** Upstream `quentinll/lewm-*` checkpoints were pretrained by the original authors across the full `.h5` corpus, whereas all Koopman operators, `StandardScaler` parameters, and DINOv2-PCA bases were fitted strictly on the `80%` training episode split (`10%` validation for $\lambda$ selection, `10%` disjoint test episodes for closed-loop MPC).
- **Single-Environment Scope for Experiment 2 (Branch C):** To stay within Colab L4 compute budgets, the 2×2 ceteris-paribus training study (`LeWM` vs. `Pixel-VAE`) was executed on `TwoRoom` only; distractor invariance results may differ on contact-rich manipulation (`PushT`, `OGBCube`).
- **Out-of-Sample Probe Discipline:** All state and distractor probes use 5-fold episode-grouped cross-validation (`GroupKFold` by `episode_idx`) so within-episode temporal correlation never inflates $R^2$.
- **Planner Scope:** All closed-loop comparisons freeze `CEMSolver` (`300` candidates, `30` iterations, `topk=30`, `horizon=5`, `action_block=5`) with `GoalMSE` terminal cost; gradient-based or multi-step-cost MPC solvers may shift relative predictor sensitivity.
