# Phase 2 — Experiment 1: 4-Environment Predictor Swap Report

**Paired Test Episodes / Env:** `50` | **Precision:** `tf32`  
**Recommended Phase 3 Branch:** **Branch C** — Koopman gap is -7.0 pp (smooth) / 18.0 pp (contact) on a 22.0 GB GPU. Recommend Branch C (full 2x2 ceteris-paribus LeWM vs Pixel-VAE training on TwoRoom + zero-shot distractor-shift audit on pretrained PushT) to stay safely under 6 GPU hours.

## 1. Closed-Loop MPC Success, Fit Time, Latency & Paired McNemar Tests

| Environment | Model | Fit Time | $\rho(I+A)$ | Val 10-Step $\Delta z$ $R^2$ | Val 10-Step $d_{\mathrm{eff}}$ | Closed-Loop MPC (95% CI) | $\Delta$ vs Official (McNemar $p$) | GPU Replan |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TwoRoom` | `LeWM-Official` | pretrained | — | 0.857 | 56.9 | **72.0%** [60.0, 84.0] | ref | 20.1 ms |
| `TwoRoom` | `LeWM + ZeroDyn` | pretrained | — | -0.021 | 43.7 | **16.0%** [6.0, 26.0] | -56.0 pp (p=0.000) | 1.0 ms |
| `TwoRoom` | `LeWM + Ridge-DMDc` | 0.139s | 0.9971 | 0.529 | 16.5 | **66.0%** [52.0, 80.0] | -6.0 pp (p=0.648) | 1.0 ms |
| `TwoRoom` | `LeWM + Bilinear-Koopman` | 0.837s | 0.9860 | 0.552 | 40.6 | **100.0%** [100.0, 100.0] | +28.0 pp (p=0.000) | 1.2 ms |
| `TwoRoom` | `LeWM + DelayK-Koopman` | 0.927s | 1.0061 | 0.529 | 39.8 | **96.0%** [90.0, 100.0] | +24.0 pp (p=0.002) | 1.1 ms |
| `TwoRoom` | `Frozen-DINOv2 + Bilinear-Koopman` | 1.407s | 0.9878 | 0.793 | 15.0 | **100.0%** [100.0, 100.0] | +28.0 pp (p=0.000) | 1.1 ms |
| `Reacher` | `LeWM-Official` | pretrained | — | 0.982 | 92.5 | **56.0%** [42.0, 70.0] | ref | 25.1 ms |
| `Reacher` | `LeWM + ZeroDyn` | pretrained | — | -0.001 | 93.6 | **20.0%** [10.0, 32.0] | -36.0 pp (p=0.001) | 1.2 ms |
| `Reacher` | `LeWM + Ridge-DMDc` | 0.186s | 0.9877 | 0.453 | 42.3 | **10.0%** [2.0, 18.0] | -46.0 pp (p=0.000) | 1.3 ms |
| `Reacher` | `LeWM + Bilinear-Koopman` | 1.487s | 0.9871 | 0.580 | 67.3 | **34.0%** [20.0, 48.0] | -22.0 pp (p=0.071) | 1.4 ms |
| `Reacher` | `LeWM + DelayK-Koopman` | 1.565s | 0.9881 | 0.585 | 67.0 | **42.0%** [28.0, 56.0] | -14.0 pp (p=0.248) | 1.3 ms |
| `Reacher` | `Frozen-DINOv2 + Bilinear-Koopman` | 1.708s | 0.9807 | 0.578 | 30.5 | **34.0%** [22.0, 46.0] | -22.0 pp (p=0.035) | 1.4 ms |
| `PushT` | `LeWM-Official` | pretrained | — | 0.887 | 97.9 | **94.0%** [86.0, 100.0] | ref | 18.9 ms |
| `PushT` | `LeWM + ZeroDyn` | pretrained | — | -0.020 | 85.4 | **2.0%** [0.0, 6.0] | -92.0 pp (p=0.000) | 1.0 ms |
| `PushT` | `LeWM + Ridge-DMDc` | 0.116s | 1.0034 | 0.472 | 77.0 | **18.0%** [8.0, 30.0] | -76.0 pp (p=0.000) | 1.1 ms |
| `PushT` | `LeWM + Bilinear-Koopman` | 1.017s | 1.0142 | 0.390 | 96.0 | **62.0%** [48.0, 74.0] | -32.0 pp (p=0.000) | 1.2 ms |
| `PushT` | `LeWM + DelayK-Koopman` | 1.111s | 1.0095 | 0.519 | 90.2 | **28.0%** [16.0, 40.0] | -66.0 pp (p=0.000) | 1.2 ms |
| `PushT` | `Frozen-DINOv2 + Bilinear-Koopman` | 1.040s | 0.9801 | 0.563 | 63.4 | **22.0%** [12.0, 34.0] | -72.0 pp (p=0.000) | 1.2 ms |
| `PushT` | `LeWM + ResidualMLP-2L` | 3.413s | — | 0.435 | 109.7 | **62.0%** [48.0, 76.0] | -32.0 pp (p=0.000) | 1.2 ms |
| `OGBCube` | `LeWM-Official` | pretrained | — | 0.959 | 117.3 | **66.0%** [52.0, 80.0] | ref | 20.8 ms |
| `OGBCube` | `LeWM + ZeroDyn` | pretrained | — | -0.003 | 121.6 | **36.0%** [22.0, 50.0] | -30.0 pp (p=0.000) | 1.3 ms |
| `OGBCube` | `LeWM + Ridge-DMDc` | 0.220s | 0.9880 | 0.375 | 89.5 | **34.0%** [20.0, 48.0] | -32.0 pp (p=0.000) | 1.4 ms |
| `OGBCube` | `LeWM + Bilinear-Koopman` | 7.231s | 1.0198 | 0.391 | 118.4 | **62.0%** [48.0, 76.0] | -4.0 pp (p=0.774) | 1.7 ms |
| `OGBCube` | `LeWM + DelayK-Koopman` | 2.451s | 1.0152 | 0.491 | 113.4 | **50.0%** [38.0, 64.0] | -16.0 pp (p=0.057) | 1.5 ms |
| `OGBCube` | `Frozen-DINOv2 + Bilinear-Koopman` | 5.845s | 0.9873 | 0.651 | 60.1 | **60.0%** [46.0, 72.0] | -6.0 pp (p=0.549) | 1.8 ms |

## 2. PushT Contact-Nonlinearity Diagnostic (Free-Space vs Active T-Block Contact)

| Predictor on Frozen `LeWM` Latents | Free-Space 1-Step $\Delta z$ $R^2$ | Active Block-Contact 1-Step $\Delta z$ $R^2$ | Contact MSE Penalty |
| :--- | ---: | ---: | ---: |
| `LeWM-Official` | `0.960` | `0.956` | `2.01x` |
| `Ridge-DMDc` | `0.240` | `0.346` | `1.55x` |
| `Bilinear-Koopman` | `0.639` | `0.529` | `2.35x` |
| `ResidualMLP-2L` | `0.849` | `0.823` | `2.11x` |

---
**CHECKPOINT 2:** Review Experiment 1 results and confirm Branch A/B/C before launching Phase 3 (`STAGE = "exp2"`).
