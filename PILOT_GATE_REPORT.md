# Phase 1 — Hard Pilot Gate Report (`TwoRoom` & `PushT`)

**Overall Gate Verdict:** **PASS — READY FOR CHECKPOINT 1 APPROVAL**  
**Hardware:** `NVIDIA L4` (`22.03 GB VRAM`, scratch free `234.16 GB`)  
**Locked Precision Mode:** `tf32` | **Paired Pilot Episodes / Env:** `20`

## 1. Gate 1A — Precision Audit (`fp32` vs `tf32` vs `bf16`)

| Environment | Mode | Encode `max_abs_diff` | 5-Step Rollout `max_abs_diff` | Rollout `1 - cos` vs `fp32` |
| :--- | :--- | ---: | ---: | ---: |
| `TwoRoom` | `tf32` | `1.68e-02` | `2.13e-02` | `9.54e-07` |
| `TwoRoom` | `bf16` | `9.94e-02` | `3.79e-01` | `3.07e-04` |
| `PushT` | `tf32` | `1.50e-03` | `5.30e-03` | `1.19e-07` |
| `PushT` | `bf16` | `1.52e-02` | `6.13e-02` | `2.05e-05` |

## 2. Gates 1A–1D — Closed-Loop MPC Parity, ZeroDyn, Koopman Conditioning & DINOv2 Variants

| Environment | Model | Fit Time (s) | Opt $\lambda$ | $\rho(I+A)$ | Val 1-Step $\Delta z$ $R^2$ | Val 10-Step $\Delta z$ $R^2$ | Pilot MPC Success (95% CI) | McNemar $p$ vs Official | Replan (ms/env) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TwoRoom` | `LeWM-Official (h=1, locked)` | pretrained | — | — | 0.950 | 0.868 | **85.0%** [70.0, 100.0] | — | 18.7 |
| `TwoRoom` | `LeWM + ZeroDyn` | pretrained | — | — | -0.000 | -0.002 | **15.0%** [0.0, 30.0] | 0.000 | 0.9 |
| `TwoRoom` | `LeWM + Ridge-DMDc` | 0.114s | 1e+00 | 0.9971 | 0.436 | 0.527 | **50.0%** [30.0, 70.0] | 0.039 | 1.0 |
| `TwoRoom` | `LeWM + Bilinear-Koopman` | 0.838s | 1e+01 | 0.9860 | 0.524 | 0.543 | **100.0%** [100.0, 100.0] | 0.250 | 1.1 |
| `TwoRoom` | `LeWM + DelayK-Koopman` | 0.887s | 1e+02 | 1.0061 | 0.496 | 0.537 | **100.0%** [100.0, 100.0] | 0.250 | 1.1 |
| `TwoRoom` | `Frozen-DINOv2 (CLS-PCA192) + Bilinear-Koopman` | 0.866s | 1e+02 | 0.9878 | 0.606 | 0.677 | **90.0%** [75.0, 100.0] | 1.000 | 1.1 |
| `TwoRoom` | `Frozen-DINOv2 (Spatial-PCA192) + Bilinear-Koopman` | 0.549s | 1e-04 | 0.9878 | 0.684 | 0.797 | **100.0%** [100.0, 100.0] | 0.250 | 1.1 |
| `PushT` | `LeWM-Official (h=3, locked)` | pretrained | — | — | 0.958 | 0.883 | **90.0%** [75.0, 100.0] | — | 18.3 |
| `PushT` | `LeWM + ZeroDyn` | pretrained | — | — | -0.002 | -0.004 | **5.0%** [0.0, 15.0] | 0.000 | 0.9 |
| `PushT` | `LeWM + Ridge-DMDc` | 0.131s | 1e-04 | 1.0034 | 0.253 | 0.472 | **15.0%** [0.0, 30.0] | 0.000 | 1.1 |
| `PushT` | `LeWM + Bilinear-Koopman` | 1.160s | 1e+03 | 1.0142 | 0.536 | 0.407 | **55.0%** [35.0, 75.0] | 0.016 | 1.1 |
| `PushT` | `LeWM + DelayK-Koopman` | 1.234s | 1e+01 | 1.0095 | 0.575 | 0.523 | **20.0%** [5.0, 40.0] | 0.000 | 1.1 |
| `PushT` | `Frozen-DINOv2 (CLS-PCA192) + Bilinear-Koopman` | 1.067s | 1e+03 | 0.9533 | 0.346 | 0.476 | **25.0%** [10.0, 45.0] | 0.000 | 1.2 |
| `PushT` | `Frozen-DINOv2 (Spatial-PCA192) + Bilinear-Koopman` | 0.997s | 1e+03 | 0.9801 | 0.411 | 0.581 | **25.0%** [5.0, 45.0] | 0.000 | 1.2 |

## 3. Locked Pilot Decisions (Gate 1D)

- **`TwoRoom`**: locked `history_len = 1` (`h=1`: 85.0% vs `h=3`: 85.0%), `Bilinear-Koopman` (`lambda=10.0`, `standardize=False`, `pca_rank=192`, `clamp=None`, $\rho=0.9860$), and `Frozen-DINOv2` mode `spatial_pca192` (`CLS`: 90.0% vs `Spatial`: 100.0%).
- **`PushT`**: locked `history_len = 3` (`h=1`: 85.0% vs `h=3`: 90.0%), `Bilinear-Koopman` (`lambda=1000.0`, `standardize=True`, `pca_rank=192`, `clamp=None`, $\rho=1.0142$), and `Frozen-DINOv2` mode `spatial_pca192` (`CLS`: 25.0% vs `Spatial`: 25.0%).

---
**CHECKPOINT 1:** Pipeline halted intentionally after Phase 1 Pilot Gate. Review this table before launching Phase 2 (`STAGE = "exp1"`).
