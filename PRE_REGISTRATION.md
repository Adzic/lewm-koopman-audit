# Pre-Registration: `lewm-koopman-audit`

**Title:** *Do JEPA World Models Need a Transformer Predictor? Auditing LeWorldModel & Frozen DINOv2 Against `<1s` Closed-Form Bilinear Koopman Dynamics Under Clean and Distracted MPC*  
**Status:** Frozen prior to Phase 1 Pilot Gate & full Experiment 1 / Experiment 2 execution.  
**Upstream Reference:** `lucas-maes/le-wm` (`8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`) and `galilai-group/stable-worldmodel` (`v0.1.1`).

---

## 1. Verified Upstream Architecture & Planning Contract

Direct source audit of `stable-worldmodel==0.1.1` and all four official `quentinll/lewm-*` Hugging Face checkpoints verified the exact runtime specification:

1. **Encoder & Latent Space (`d = 192`):**
   - Visual inputs are `224 x 224` RGB frames normalized with ImageNet statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
   - `LeWM.encoder`: `vit_hf(size="tiny", patch_size=14, image_size=224, pretrained=False, use_mask_token=False)` outputting the `192`-d CLS token, passed through `LeWM.projector` (`MLP: 192 -> 2048 -> 192` with `BatchNorm1d`, strictly evaluated in `model.eval()`).
2. **Action Chunking (`frameskip = 5`) & Scaling:**
   - All four official environments use `action_block = 5` (`frameskip = 5`):
     - `TwoRoom` (`swm/TwoRoom-v1`): raw `2`-d action $\implies m = 10$
     - `Reacher` (`swm/ReacherDMControl-v0`): raw `2`-d action $\implies m = 10$
     - `PushT` (`swm/PushT-v1`): raw `2`-d action $\implies m = 10$
     - `OGBCube` (`swm/OGBCube-v0`): raw `5`-d action $\implies m = 25$
   - Single-step actions are standardized with `sklearn.preprocessing.StandardScaler` (`process["action"]`), and `CEMSolver` samples candidate plans directly in standardized `m`-dimensional action-block coordinates. Every Koopman predictor fits on these exact standardized `m`-dimensional action blocks.
3. **Official `Predictor` Context Window (`H_hist = 3`):**
   - `LeWM.predictor` (`stable_worldmodel.wm.lewm.module.Predictor`) is a 6-layer causal AdaLN-Zero Transformer (`num_frames = 3`, `hidden_dim = 192`, `heads = 16`, `dim_head = 64`, `mlp_dim = 2048`) followed by `pred_proj` (`MLP: 192 -> 2048 -> 192` with `BatchNorm1d`).
   - During open-loop shooting over `horizon = 5` action blocks (`25` environment steps), `LeWM.rollout` feeds up to the last `3` latent frames (`lo = max(0, H + t - 3)`) into `Predictor`. Accordingly, `DelayK-Koopman` uses the exact same `H_hist = 3` latent/action history window.
4. **Closed-Loop MPC Planner (Strictly Frozen Across All Models):**
   - `Objective`: `GoalMSE()` ($\sum_d (\hat{z}_{T, d} - z_{\text{goal}, d})^2$ on final predicted latent frame).
   - `Cost`: `ShootingCostEvaluator(model, GoalMSE())`.
   - `Solver`: `CEMSolver(num_samples=300, var_scale=1.0, n_steps=30, topk=30)` with `PlanConfig(horizon=5, receding_horizon=5, action_block=5)` (`history_len` locked in Gate 1A after testing `1` vs `3`), `goal_offset_steps = 25`, `eval_budget = 50`.

---

## 2. Zero-Leakage Data Partitioning & Core Controls

1. **Disjoint Episode-Level Splits (`seed = 42`):**
   - Each environment dataset is partitioned **by episode ID** (zero transition overlap) into:
     - `train_episodes` (`80%`): fits `StandardScaler`, DINOv2-PCA (`d = 192`), and closed-form Koopman operators.
     - `val_episodes` (`10%`): selects Koopman ridge penalty $\lambda \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 10^2, 10^3, 10^4\}$, optional z-score standardization, bilinear PCA rank $k \in \{32, 64, 192\}$, and rollout damping strictly by minimizing **10-step open-loop rollout MSE** on `val_episodes`.
     - `test_episodes` (`10%`): supplies all paired `(start, goal)` closed-loop MPC evaluation episodes.
   - *Conservative asymmetry note:* Official `quentinll/lewm-*` checkpoints were trained by the upstream authors on the full `.h5` corpus, meaning `LeWM-Official` has seen `test_episodes` during pretraining whereas all Koopman and DINOv2-PCA models are strictly out-of-sample on `test_episodes`. Any parity achieved by Koopman is therefore conservative in favor of `LeWM-Official`. In Experiment 2, all models (`LeWM`, `Pixel-VAE`, `Koopman`, `DINOv2`) train on freshly collected training datasets and evaluate on separately seeded held-out test episodes.
2. **Mandatory Identity Control (`ZeroDyn`):**
   - Every evaluation includes `ZeroDyn` ($\hat{z}_{t+1} = z_t$) and reports **residual delta $R^2$** on $\Delta z_t = z_{t+1} - z_t$ alongside open-loop MSE so trivial temporal autocorrelation cannot masquerade as learned dynamics.
3. **Paired Statistical Inference:**
   - All models run on **exact paired `(episode_idx, start_step, seed)` tuples**.
   - Closed-loop MPC comparisons report **exact two-sided McNemar $p$-values** (on discordant episode pairs) and **1,000-draw paired episode bootstrap 95% confidence intervals** (`seed = 2027`) for both per-model success rates and pairwise differences ($\Delta\text{SR}$ vs `LeWM-Official` and vs `ZeroDyn`).
   - All latent-to-state and latent-to-distractor linear probes (`RidgeCV`) report **5-fold episode-grouped cross-validated out-of-sample $R^2$** (never in-sample $R^2$).

---

## 3. Hard Pilot Gate (Phase 1 — `TwoRoom` & `PushT`, `N = 20` Paired Episodes)

Full 4-environment sweeps and Experiment 2 GPU training are **blocked** until Gates 1A–1D complete and are reviewed at Checkpoint 1:

- **Gate 1A (Official Parity & Precision Audit):**
  - Verify `LeWM-Official + CEMSolver` on 20 paired clean episodes of `TwoRoom` and `PushT` (comparing `history_len = 1` vs `history_len = 3` and locking the faithful upstream setting). Flag and debug immediately if clean success diverges unexpectedly from expected `LeWM` behavior (`>= 65%` on `TwoRoom` and `PushT`).
  - Compare `fp32`, `tf32`, and `bf16` encoding + 5-step CEM rollout on 5 identical episodes (reporting `max_abs_diff` and cosine similarity vs `fp32`), locking a faithful precision mode (`fp32` default if `bf16` induces rollout drift `1 - cos > 1e-3`).
- **Gate 1B (Zero-Dynamics Planner-Leakage Check):**
  - Confirm `LeWM + ZeroDyn` achieves substantially lower MPC success than `LeWM-Official` (`>= 25 pp` below `LeWM-Official` on both pilot envs), ruling out trivial initial-proximity success.
- **Gate 1C (Closed-Form Koopman Conditioning & Stability):**
  - Fit `Ridge-DMDc` and `Bilinear-Koopman` in `float64` (`(Phi^T Phi + Lambda) W = Phi^T \Delta Z`, unpenalized intercept). Record CPU fit time, validation-optimal $\lambda$, spectral radius $\rho(I + A)$, 1-step & 10-step validation residual $\Delta z$ $R^2$, 20-episode pilot MPC success, and ms/step planning latency.
- **Gate 1D (Pre-Authorized Pilot Diagnostics & Recipe Locking):**
  1. If `Bilinear-Koopman` shows spectral instability ($\rho(I + A) > 1.05$ or exploding 10-step validation rollout MSE), evaluate standardized features, $\lambda$ up to $10^4$, PCA-projected bilinear interactions $\tilde{a}_t \otimes (P_k \tilde{z}_t)$ ($k \in \{32, 64, 192\}$), and mild validation-selected rollout norm clamping; lock the single best validation-MSE recipe before Phase 2.
  2. Match `LeWM`'s `H_hist = 3` context window in `DelayK-Koopman`.
  3. Evaluate `Frozen-DINOv2` (`facebook/dinov2-small`) under both `CLS-PCA192` and `SpatialPatch-PCA192` (downsampled `4x4` patch-grid + CLS token reduced via train-split PCA to `d = 192`) so spatial pooling loss in CLS tokens does not strawman frozen DINOv2.

---

## 4. Pre-Registered Hypotheses & Outcome Criteria

### `H1` — Pretrained JEPA Predictor Swap (`LeWM` Transformer vs `<1s` Closed-Form Koopman)
- **Hypothesis:** Joint JEPA + `SIGReg` pretraining regularizes `LeWM`'s `192`-d latent space sufficiently that `<1s` closed-form `Bilinear-Koopman` or `DelayK-Koopman` matches `LeWM-Official`'s 6-layer `Predictor` within `10 pp` closed-loop MPC success on smooth dynamics (`TwoRoom`, `Reacher`) while sharply exceeding `ZeroDyn`, whereas piecewise-smooth contact dynamics (`PushT`, `OGBCube`) induce a larger nonlinear predictor advantage.
- **Pre-Registered Verdicts (evaluated on `N = 50` paired test episodes per env across 4 envs):**
  - **`H1-Strong` (Broad Parity):** Best validation-selected Koopman (`Bilinear-Koopman` or `DelayK-Koopman`) lies within `10.0 pp` of `LeWM-Official` on `>= 3/4` environments (including `>= 1` contact env) AND beats `ZeroDyn` by `>= +25.0 pp` (McNemar $p < 0.01$).
  - **`H1-Partial` (Smooth-vs-Contact Regime Split):** Best Koopman lies within `15.0 pp` of `LeWM-Official` on smooth dynamics (`TwoRoom` and/or `Reacher`) and beats `ZeroDyn` ($p < 0.05$), but trails `LeWM-Official` by `> 15.0 pp` on contact manipulation (`PushT` and/or `OGBCube`). *Triggers Phase 2 Branch B Contact-Nonlinearity Diagnostic (free-space vs active block-contact $\Delta z$ $R^2$ + 2-layer `ResidualMLP` control).*
  - **`H1-Kill` (Transformer Essential Across Regimes):** Best Koopman trails `LeWM-Official` by `> 20.0 pp` on both `TwoRoom` and `Reacher` OR fails to beat `ZeroDyn` ($p \ge 0.05$).

### `H2` — Zero-JEPA Visual Control (`Frozen-DINOv2 + Bilinear-Koopman`)
- **Hypothesis:** Frozen `DINOv2-small` (`d = 192` train-PCA, spatial or CLS selected on validation rollout MSE) + `<1s` `Bilinear-Koopman` achieves closed-loop MPC statistically above `ZeroDyn` on visually grounded 2D tasks (`TwoRoom`, `PushT`), quantifying the exact closed-loop gain attributable to end-to-end JEPA encoder learning.
- **Pre-Registered Verdicts:**
  - **`H2-Strong`:** Within `15.0 pp` of `LeWM + Bilinear-Koopman` on `>= 2/4` environments and beats `ZeroDyn` ($p < 0.05$).
  - **`H2-Partial`:** Beats `ZeroDyn` ($p < 0.05$) on `>= 1` environment, but trails `LeWM + Bilinear-Koopman` by `> 15.0 pp`, demonstrating that task-specific JEPA + `SIGReg` substantially linearizes control-relevant dynamics beyond generic frozen vision tokens.
  - **`H2-Kill`:** Fails to beat `ZeroDyn` ($p \ge 0.05$) on all environments under both `CLS-PCA192` and `SpatialPatch-PCA192`.

### `H3` — 2×2 Relevance × Predictability Distractor Attribution (`LeWM` vs `Pixel-VAE`, `Transformer` vs `Koopman`)
- **Hypothesis:** Under ceteris-paribus architecture (`vit-tiny` `d = 192`, identical `Predictor`, identical training epochs/optimizer) across the 4 distractor cells (`Clean`, `Unpredictable-Irrelevant` Noisy-TV, `Predictable-Irrelevant` Orbiting-Sprites, `Unpredictable-Relevant` Action-Slip, `N = 50` paired test episodes per cell):
  - **`H3a` (Noisy-TV Invariance):** In `Unpredictable-Irrelevant`, `LeWM` outperforms `Pixel-VAE` by `>= +15.0 pp` MPC success ($p < 0.05$) because JEPA avoids reconstructing high-entropy unpredictable background pixels.
  - **`H3b` (Predictable-Distractor Capture):** In `Predictable-Irrelevant`, `LeWM` allocates substantial latent predictability to deterministic orbiting sprites (5-fold episode-CV $R^2_{\text{dist}} \ge 0.25$), reducing `LeWM`'s margin over `Pixel-VAE` relative to `Unpredictable-Irrelevant` (or dropping `>= 10.0 pp` below `Clean` `LeWM`).
  - **`H3c` (Encoder vs Predictor Attribution):** Comparing `LeWM-Encoder + Transformer` vs `LeWM-Encoder + Bilinear-Koopman` within distracted cells isolates whether MPC degradation stems from **encoder capacity hijacking** (both predictors degrade similarly alongside elevated $R^2_{\text{dist}}$ / reduced $R^2_{\text{ctrl}}$) or **predictor dynamics misestimation** (`>= 10.0 pp` divergence between `Transformer` and `Bilinear-Koopman` on the exact same frozen `LeWM` latents).
  - *Negative / Null Verdict:* Any sub-hypothesis failing its pre-registered numeric criterion is reported explicitly as **Not Supported**.
