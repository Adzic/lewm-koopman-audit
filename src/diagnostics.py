"""Mechanistic & statistical diagnostics for lewm-koopman-audit.

Includes:
- Effective rank d_eff = exp(H(sigma_norm)) across multi-step open-loop rollouts
- Residual delta-z R^2 (beating identity-copy ZeroDyn) across horizons h in {1, 5, 10, 20}
- Out-of-sample 5-fold episode-grouped RidgeCV probes (R^2_ctrl, R^2_dist — NEVER in-sample!)
- Exact two-sided paired McNemar test + 1,000-draw paired episode bootstrap 95% CIs
- PushT free-space vs active block-contact nonlinearity regime splitter (Branch B)
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.koopman import BaseKoopmanPredictor, TrajectorySplit, extract_rollout_windows


def compute_effective_rank(z: np.ndarray, eps: float = 1e-12) -> float:
    """Roy & Vetterli (2007) effective rank exp(H(p)) of centered latent singular values."""
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return float("nan")
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    s = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    s = s[s > eps]
    if s.size == 0:
        return 1.0
    p = s / np.sum(s)
    entropy = -np.sum(p * np.log(np.maximum(p, eps)))
    return float(np.exp(entropy))


def compute_residual_delta_r2(
    z_start: np.ndarray,
    z_true_h: np.ndarray,
    z_pred_h: np.ndarray,
) -> float:
    """Variance-weighted R^2 on multi-step displacement Delta z_h = z_{t+h} - z_t.

    Note: ZeroDyn predicts z_pred_h = z_start => Delta_pred = 0 => R^2 <= 0.0 (0.0 if centered).
    """
    delta_true = np.asarray(z_true_h, dtype=np.float64) - np.asarray(z_start, dtype=np.float64)
    delta_pred = np.asarray(z_pred_h, dtype=np.float64) - np.asarray(z_start, dtype=np.float64)
    ss_res = float(np.sum((delta_true - delta_pred) ** 2))
    delta_mean = np.mean(delta_true, axis=0, keepdims=True)
    ss_tot = float(np.sum((delta_true - delta_mean) ** 2))
    if ss_tot <= 1e-12:
        return 1.0 if ss_res <= 1e-12 else 0.0
    return float(1.0 - ss_res / ss_tot)


def compute_cosine_similarity_mean(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    num = np.sum(a64 * b64, axis=-1)
    den = np.maximum(np.linalg.norm(a64, axis=-1) * np.linalg.norm(b64, axis=-1), eps)
    return float(np.mean(num / den))


def evaluate_open_loop_rollouts(
    rollout_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    split: TrajectorySplit,
    horizons: Sequence[int] = (1, 5, 10, 20),
    history_len: int = 1,
    max_windows: int = 2048,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate open-loop MSE, cosine similarity, residual Delta-z R^2, and d_eff across horizons."""
    max_h = max(horizons)
    max_avail = max(
        (min(z.shape[0] - 1, a.shape[0]) for z, a in zip(split.z_seqs, split.a_seqs)),
        default=1,
    )
    eff_horizons = [h for h in horizons if h <= max_avail]
    if not eff_horizons:
        eff_horizons = [max(1, max_avail)]
    top_h = max(eff_horizons)

    z_init, a_past, a_seq, z_true = extract_rollout_windows(
        split,
        horizon=top_h,
        history_len=history_len,
        max_windows=max_windows,
        seed=seed,
    )
    z_pred = rollout_fn(z_init, a_seq, a_past)  # (W, top_h, D)
    z_start = z_init[:, -1, :]

    out: dict[str, Any] = {
        "true_initial_d_eff": compute_effective_rank(z_start),
        "horizons": {},
    }
    for h in eff_horizons:
        yt = z_true[:, h - 1, :]
        yp = z_pred[:, h - 1, :]
        if not np.all(np.isfinite(yp)):
            out["horizons"][str(h)] = {
                "mse": float("inf"),
                "cosine": float("nan"),
                "residual_delta_r2": float("-inf"),
                "pred_d_eff": float("nan"),
                "true_d_eff": compute_effective_rank(yt),
            }
            continue
        mse = float(np.mean((yp - yt) ** 2))
        cos = compute_cosine_similarity_mean(yp, yt)
        r2_delta = compute_residual_delta_r2(z_start, yt, yp)
        out["horizons"][str(h)] = {
            "mse": mse,
            "cosine": cos,
            "residual_delta_r2": r2_delta,
            "pred_d_eff": compute_effective_rank(yp),
            "true_d_eff": compute_effective_rank(yt),
        }
    return out


def evaluate_koopman_open_loop(
    predictor: BaseKoopmanPredictor,
    split: TrajectorySplit,
    horizons: Sequence[int] = (1, 5, 10, 20),
) -> dict[str, Any]:
    return evaluate_open_loop_rollouts(
        rollout_fn=lambda zi, af, ap: predictor.rollout_numpy_with_history(zi, af, a_past=ap),
        split=split,
        horizons=horizons,
        history_len=predictor.history_len,
    )


def evaluate_zerodyn_open_loop(
    split: TrajectorySplit,
    horizons: Sequence[int] = (1, 5, 10, 20),
) -> dict[str, Any]:
    def _zero_rollout(z_init: np.ndarray, a_seq: np.ndarray, _a_past: np.ndarray) -> np.ndarray:
        z0 = z_init[:, -1:, :]
        return np.repeat(z0, a_seq.shape[1], axis=1)

    return evaluate_open_loop_rollouts(
        rollout_fn=_zero_rollout,
        split=split,
        horizons=horizons,
        history_len=1,
    )


def episode_grouped_ridge_probe_r2(
    z_seqs: Sequence[np.ndarray],
    y_seqs: Sequence[np.ndarray],
    episode_ids: Sequence[int] | None = None,
    n_splits: int = 5,
    alphas: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3),
) -> dict[str, Any]:
    """Strictly out-of-sample 5-fold episode-grouped RidgeCV probe (never in-sample!).

    Groups all frames belonging to the same episode into the same CV fold so temporal
    autocorrelation within an episode cannot leak between train and test folds.
    """
    x_list, y_list, g_list = [], [], []
    for idx, (z_ep, y_ep) in enumerate(zip(z_seqs, y_seqs)):
        L = min(z_ep.shape[0], y_ep.shape[0])
        if L == 0:
            continue
        ep_id = int(episode_ids[idx]) if episode_ids is not None and idx < len(episode_ids) else idx
        z_arr = np.asarray(z_ep[:L], dtype=np.float64)
        y_arr = np.asarray(y_ep[:L], dtype=np.float64)
        if y_arr.ndim == 1:
            y_arr = y_arr[:, None]
        valid = np.isfinite(z_arr).all(axis=1) & np.isfinite(y_arr).all(axis=1)
        if not np.any(valid):
            continue
        x_list.append(z_arr[valid])
        y_list.append(y_arr[valid])
        g_list.append(np.full(int(np.sum(valid)), ep_id, dtype=np.int64))

    if not x_list:
        return {"r2_oof": float("nan"), "per_dim_r2": [], "n_samples": 0, "n_episodes": 0}

    X = np.concatenate(x_list, axis=0)
    Y = np.concatenate(y_list, axis=0)
    groups = np.concatenate(g_list, axis=0)
    unique_eps = np.unique(groups)
    k = min(int(n_splits), len(unique_eps))
    if k < 2:
        raise ValueError("episode_grouped_ridge_probe_r2 requires at least 2 distinct episodes.")

    # Drop constant target columns if any (e.g. clean cell dummy distractor)
    y_std = np.std(Y, axis=0)
    varying_cols = y_std > 1e-8
    if not np.any(varying_cols):
        return {
            "r2_oof": 0.0,
            "per_dim_r2": [0.0] * Y.shape[1],
            "n_samples": int(X.shape[0]),
            "n_episodes": int(len(unique_eps)),
        }

    Y_var = Y[:, varying_cols]
    oof_pred = np.zeros_like(Y_var)
    gkf = GroupKFold(n_splits=k)

    for tr_idx, te_idx in gkf.split(X, Y_var, groups=groups):
        x_scaler = StandardScaler().fit(X[tr_idx])
        y_scaler = StandardScaler().fit(Y_var[tr_idx])
        X_tr = x_scaler.transform(X[tr_idx])
        Y_tr = y_scaler.transform(Y_var[tr_idx])
        X_te = x_scaler.transform(X[te_idx])

        reg = RidgeCV(alphas=alphas)
        reg.fit(X_tr, Y_tr)
        pred_scaled = reg.predict(X_te)
        if pred_scaled.ndim == 1:
            pred_scaled = pred_scaled[:, None]
        oof_pred[te_idx] = y_scaler.inverse_transform(pred_scaled)

    per_dim_var = [
        float(r2_score(Y_var[:, j], oof_pred[:, j])) for j in range(Y_var.shape[1])
    ]
    r2_uniform = float(np.mean(per_dim_var))

    full_per_dim: list[float] = []
    ptr = 0
    for is_var in varying_cols:
        if is_var:
            full_per_dim.append(per_dim_var[ptr])
            ptr += 1
        else:
            full_per_dim.append(0.0)

    return {
        "r2_oof": r2_uniform,
        "per_dim_r2": full_per_dim,
        "n_samples": int(X.shape[0]),
        "n_episodes": int(len(unique_eps)),
        "n_folds": int(k),
    }


def paired_mcnemar_and_bootstrap(
    success_a: Sequence[bool | int],
    success_b: Sequence[bool | int],
    n_boot: int = 1000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Paired binary outcome comparison on exact matched (start, goal) test episodes.

    Returns success rates (in %), difference A - B (in percentage points),
    1,000-draw paired bootstrap 95% CIs, discordant counts, and exact two-sided McNemar p-value.
    """
    a = np.asarray(success_a, dtype=bool).reshape(-1)
    b = np.asarray(success_b, dtype=bool).reshape(-1)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Mismatched or empty paired episode arrays: {a.shape} vs {b.shape}")

    n = a.size
    sr_a = float(np.mean(a) * 100.0)
    sr_b = float(np.mean(b) * 100.0)
    diff_pp = sr_a - sr_b

    # Discordant pairs: n10 = A succeeds & B fails; n01 = A fails & B succeeds
    n10 = int(np.sum(a & (~b)))
    n01 = int(np.sum((~a) & b))
    n_disc = n10 + n01
    if n_disc == 0:
        mcnemar_p = 1.0
    else:
        mcnemar_p = float(binomtest(n10, n_disc, p=0.5, alternative="two-sided").pvalue)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_a = np.mean(a[idx], axis=1) * 100.0
    boot_b = np.mean(b[idx], axis=1) * 100.0
    boot_diff = boot_a - boot_b

    return {
        "n_episodes": int(n),
        "sr_a_pct": sr_a,
        "sr_a_ci95": [float(np.percentile(boot_a, 2.5)), float(np.percentile(boot_a, 97.5))],
        "sr_b_pct": sr_b,
        "sr_b_ci95": [float(np.percentile(boot_b, 2.5)), float(np.percentile(boot_b, 97.5))],
        "delta_pp": diff_pp,
        "delta_ci95_pp": [
            float(np.percentile(boot_diff, 2.5)),
            float(np.percentile(boot_diff, 97.5)),
        ],
        "n_a_only": n10,
        "n_b_only": n01,
        "mcnemar_p": mcnemar_p,
    }


def single_rate_bootstrap_ci(
    success: Sequence[bool | int],
    n_boot: int = 1000,
    seed: int = 2027,
) -> tuple[float, list[float]]:
    arr = np.asarray(success, dtype=bool).reshape(-1)
    sr = float(np.mean(arr) * 100.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    boots = np.mean(arr[idx], axis=1) * 100.0
    return sr, [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def pusht_contact_regime_breakdown(
    split: TrajectorySplit,
    predict_one_step_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    pos_eps: float = 1.0,
    angle_eps: float = 0.01,
) -> dict[str, Any]:
    """Partition PushT strided transitions into free-space vs active block-contact steps.

    In PushT (`stable_worldmodel/envs/pusht/env.py`), `state` is 7D:
        [agent_x, agent_y, block_x, block_y, block_angle, agent_vx, agent_vy].
    With zero ambient block drift, block pose changes (||Delta block_xy|| > pos_eps or
    |Delta block_angle| > angle_eps across a 5-step block) occur iff the agent pushes
    the T-block during that interval.
    """
    if not split.s_seqs:
        raise ValueError("TrajectorySplit has no ground-truth state `s_seqs` for PushT breakdown.")

    z_curr_l, a_curr_l, z_next_l, contact_l = [], [], [], []
    for z_seq, a_seq, s_seq in zip(split.z_seqs, split.a_seqs, split.s_seqs):
        L = min(z_seq.shape[0] - 1, a_seq.shape[0], s_seq.shape[0] - 1)
        if L < 1:
            continue
        s0 = np.asarray(s_seq[:L], dtype=np.float64)
        s1 = np.asarray(s_seq[1 : L + 1], dtype=np.float64)
        block_xy_disp = np.linalg.norm(s1[:, 2:4] - s0[:, 2:4], axis=1)
        ang_diff = np.abs((s1[:, 4] - s0[:, 4] + np.pi) % (2.0 * np.pi) - np.pi)
        is_contact = (block_xy_disp > pos_eps) | (ang_diff > angle_eps)

        z_curr_l.append(np.asarray(z_seq[:L], dtype=np.float64))
        a_curr_l.append(np.asarray(a_seq[:L], dtype=np.float64))
        z_next_l.append(np.asarray(z_seq[1 : L + 1], dtype=np.float64))
        contact_l.append(is_contact)

    z_curr = np.concatenate(z_curr_l, axis=0)
    a_curr = np.concatenate(a_curr_l, axis=0)
    z_next = np.concatenate(z_next_l, axis=0)
    contact_mask = np.concatenate(contact_l, axis=0)
    free_mask = ~contact_mask

    z_pred = predict_one_step_fn(z_curr, a_curr)

    def _metrics(mask: np.ndarray) -> dict[str, Any]:
        n_m = int(np.sum(mask))
        if n_m < 2:
            return {"count": n_m, "mse": float("nan"), "residual_delta_r2": float("nan")}
        return {
            "count": n_m,
            "fraction": float(n_m / mask.size),
            "mse": float(np.mean((z_pred[mask] - z_next[mask]) ** 2)),
            "residual_delta_r2": compute_residual_delta_r2(z_curr[mask], z_next[mask], z_pred[mask]),
        }

    return {
        "overall": _metrics(np.ones_like(contact_mask, dtype=bool)),
        "free_space": _metrics(free_mask),
        "active_contact": _metrics(contact_mask),
    }
