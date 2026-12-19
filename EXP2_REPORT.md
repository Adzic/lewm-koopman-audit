# Phase 3 — Experiment 2: 2×2 Relevance × Predictability Distractor Report (`TwoRoom`)

**Held-Out Paired Test Episodes / Cell:** `50`

## 1. 4-Way Closed-Loop MPC Success Across the 2×2 Distractor Grid

| Cell | Model | Closed-Loop MPC (95% CI) | $\Delta$ vs `LeWM-Enc + Transformer` (McNemar $p$) | Replan (ms/env) |
| :--- | :--- | ---: | ---: | ---: |
| `Clean (0,0)` | `LeWM-Enc + Transformer` | **88.0%** [78.0, 96.0] | ref | 30.8 ms |
| `Clean (0,0)` | `LeWM-Enc + Bilinear-Koopman` | **92.0%** [84.0, 98.0] | +4.0 pp (p=0.625) | 1.2 ms |
| `Clean (0,0)` | `Pixel-VAE-Enc + Transformer` | **66.0%** [54.0, 78.0] | -22.0 pp (p=0.001) | 26.2 ms |
| `Clean (0,0)` | `Frozen-DINOv2 + Bilinear-Koopman` | **96.0%** [90.0, 100.0] | +8.0 pp (p=0.219) | 1.3 ms |
| `Noisy-TV (Unpred, Irrel)` | `LeWM-Enc + Transformer` | **84.0%** [72.0, 94.0] | ref | 23.8 ms |
| `Noisy-TV (Unpred, Irrel)` | `LeWM-Enc + Bilinear-Koopman` | **96.0%** [90.0, 100.0] | +12.0 pp (p=0.031) | 1.1 ms |
| `Noisy-TV (Unpred, Irrel)` | `Pixel-VAE-Enc + Transformer` | **66.0%** [54.0, 78.0] | -18.0 pp (p=0.004) | 26.2 ms |
| `Noisy-TV (Unpred, Irrel)` | `Frozen-DINOv2 + Bilinear-Koopman` | **96.0%** [90.0, 100.0] | +12.0 pp (p=0.109) | 1.1 ms |
| `Orbiting-Sprite (Pred, Irrel)` | `LeWM-Enc + Transformer` | **82.0%** [72.0, 92.0] | ref | 23.6 ms |
| `Orbiting-Sprite (Pred, Irrel)` | `LeWM-Enc + Bilinear-Koopman` | **98.0%** [94.0, 100.0] | +16.0 pp (p=0.008) | 1.2 ms |
| `Orbiting-Sprite (Pred, Irrel)` | `Pixel-VAE-Enc + Transformer` | **66.0%** [54.0, 78.0] | -16.0 pp (p=0.008) | 26.2 ms |
| `Orbiting-Sprite (Pred, Irrel)` | `Frozen-DINOv2 + Bilinear-Koopman` | **96.0%** [90.0, 100.0] | +14.0 pp (p=0.016) | 1.1 ms |
| `Action-Slip (Unpred, Rel)` | `LeWM-Enc + Transformer` | **84.0%** [74.0, 94.0] | ref | 23.3 ms |
| `Action-Slip (Unpred, Rel)` | `LeWM-Enc + Bilinear-Koopman` | **100.0%** [100.0, 100.0] | +16.0 pp (p=0.008) | 1.2 ms |
| `Action-Slip (Unpred, Rel)` | `Pixel-VAE-Enc + Transformer` | **68.0%** [56.0, 80.0] | -16.0 pp (p=0.008) | 26.1 ms |
| `Action-Slip (Unpred, Rel)` | `Frozen-DINOv2 + Bilinear-Koopman` | **98.0%** [94.0, 100.0] | +14.0 pp (p=0.016) | 1.2 ms |

## 2. Out-of-Sample 5-Fold Episode-Grouped Variance Allocation Probes & Effective Rank

| Cell | Encoder | Control State $R^2_{\mathrm{ctrl}}$ (5-fold CV) | Distractor $R^2_{\mathrm{dist}}$ (5-fold CV) | Val Frame $d_{\mathrm{eff}}$ | 10-Step Rollout $d_{\mathrm{eff}}$ |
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
