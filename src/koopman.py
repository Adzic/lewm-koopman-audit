"""Closed-form float64 Koopman / DMDc predictors and fast nonlinear diagnostic controls.

All closed-form models solve ridge-regularized normal equations in float64:
    (Phi^T Phi + Lambda) W = Phi^T (Z_{t+1} - Z_t)
where the intercept column (last column of Phi) is strictly unpenalized (Lambda[-1, -1] = 0).

Hyperparameters (ridge penalty lambda, feature standardization, bilinear PCA rank k,
and optional rollout norm clamping) are selected strictly on held-out validation
trajectories by minimizing multi-step (default 10-step) open-loop rollout MSE.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import scipy.linalg
import torch
from torch import nn


DEFAULT_LAMBDA_GRID: tuple[float, ...] = (
    1e-4,
    1e-3,
    1e-2,
    1e-1,
    1.0,
    10.0,
    100.0,
    1e3,
    1e4,
)


@dataclass
class TrajectorySplit:
    """Episode-grouped strided latent trajectories.

    Each element of `z_seqs` has shape (L_i, D), `a_seqs` has shape (L_i - 1, M)
    in standardized action-block coordinates matching CEMSolver, and optional
    `s_seqs` has shape (L_i, D_s) ground-truth control state.
    """

    z_seqs: list[np.ndarray]
    a_seqs: list[np.ndarray]
    episode_ids: list[int] = field(default_factory=list)
    s_seqs: list[np.ndarray] | None = None
    d_seqs: list[np.ndarray] | None = None

    @property
    def latent_dim(self) -> int:
        return int(self.z_seqs[0].shape[1])

    @property
    def action_dim(self) -> int:
        return int(self.a_seqs[0].shape[1])

    @property
    def num_transitions(self) -> int:
        return int(sum(max(0, z.shape[0] - 1) for z in self.z_seqs))


def extract_one_step_arrays(
    split: TrajectorySplit,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten episode sequences into (Z_t, A_t, Z_{t+1}) float64 arrays."""
    z_curr, a_curr, z_next = [], [], []
    for z_seq, a_seq in zip(split.z_seqs, split.a_seqs):
        if z_seq.shape[0] < 2:
            continue
        t_len = min(z_seq.shape[0] - 1, a_seq.shape[0])
        z_curr.append(np.asarray(z_seq[:t_len], dtype=np.float64))
        a_curr.append(np.asarray(a_seq[:t_len], dtype=np.float64))
        z_next.append(np.asarray(z_seq[1 : t_len + 1], dtype=np.float64))
    if not z_curr:
        raise ValueError("TrajectorySplit contains zero valid 1-step transitions.")
    return (
        np.concatenate(z_curr, axis=0),
        np.concatenate(a_curr, axis=0),
        np.concatenate(z_next, axis=0),
    )


def extract_delay_arrays(
    split: TrajectorySplit,
    history_len: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build causal history windows ([z_t, ..., z_{t-H+1}], [a_t, ..., a_{t-H+1}], z_{t+1}).

    At episode boundaries t < H - 1, missing earlier latent frames replicate z_0 and
    missing past standardized actions pad with 0.0, matching causal single-frame start
    during closed-loop planning when history buffer has < H frames.
    """
    H = int(history_len)
    assert H >= 1
    z_hist_list, a_hist_list, z_next_list = [], [], []
    for z_seq, a_seq in zip(split.z_seqs, split.a_seqs):
        if z_seq.shape[0] < 2:
            continue
        z_arr = np.asarray(z_seq, dtype=np.float64)
        a_arr = np.asarray(a_seq, dtype=np.float64)
        t_len = min(z_arr.shape[0] - 1, a_arr.shape[0])
        D = z_arr.shape[1]
        M = a_arr.shape[1]
        for t in range(t_len):
            z_win = np.empty((H, D), dtype=np.float64)
            a_win = np.zeros((H, M), dtype=np.float64)
            for lag in range(H):
                idx = t - lag
                z_win[lag] = z_arr[idx] if idx >= 0 else z_arr[0]
                if idx >= 0:
                    a_win[lag] = a_arr[idx]
            z_hist_list.append(z_win.reshape(-1))
            a_hist_list.append(a_win.reshape(-1))
            z_next_list.append(z_arr[t + 1])
    if not z_hist_list:
        raise ValueError("TrajectorySplit contains zero valid delay transitions.")
    return (
        np.stack(z_hist_list, axis=0),
        np.stack(a_hist_list, axis=0),
        np.stack(z_next_list, axis=0),
    )


def solve_ridge_unpenalized_intercept(
    phi: np.ndarray,
    target_delta: np.ndarray,
    reg_lambda: float,
) -> np.ndarray:
    """Solve (Phi^T Phi + Lambda) W = Phi^T target_delta in float64 with Lambda[-1, -1] = 0."""
    phi64 = np.asarray(phi, dtype=np.float64)
    y64 = np.asarray(target_delta, dtype=np.float64)
    n_feat = phi64.shape[1]
    gram = phi64.T @ phi64
    rhs = phi64.T @ y64

    pen = np.full(n_feat, float(reg_lambda), dtype=np.float64)
    pen[-1] = 0.0  # strictly unpenalized intercept
    gram_reg = gram + np.diag(pen)

    try:
        w = scipy.linalg.solve(gram_reg, rhs, assume_a="sym")
    except (scipy.linalg.LinAlgError, ValueError):
        w, _, _, _ = np.linalg.lstsq(gram_reg, rhs, rcond=None)
    return np.asarray(w, dtype=np.float64)


class BaseKoopmanPredictor:
    """Common interface for closed-form Koopman / DMDc predictors."""

    name: str = "BaseKoopman"
    history_len: int = 1

    def __init__(
        self,
        reg_lambda: float = 1.0,
        standardize: bool = True,
        max_z_norm_factor: float | None = None,
    ) -> None:
        self.reg_lambda = float(reg_lambda)
        self.standardize = bool(standardize)
        self.max_z_norm_factor = max_z_norm_factor

        self.w_matrix: np.ndarray | None = None
        self.z_mean: np.ndarray | None = None
        self.z_std: np.ndarray | None = None
        self.a_mean: np.ndarray | None = None
        self.a_std: np.ndarray | None = None
        self.max_train_z_norm: float | None = None
        self.fit_time_sec: float = 0.0
        self.latent_dim: int = 0
        self.action_dim: int = 0

        self._torch_cache: dict[tuple[str, torch.dtype], dict[str, torch.Tensor]] = {}

    def _fit_scalers(self, z: np.ndarray, a: np.ndarray) -> None:
        self.latent_dim = int(z.shape[1])
        self.action_dim = int(a.shape[1])
        norms = np.linalg.norm(z, axis=1)
        self.max_train_z_norm = float(np.max(norms)) if norms.size else 1.0
        if self.standardize:
            self.z_mean = np.mean(z, axis=0, dtype=np.float64)
            self.z_std = np.maximum(np.std(z, axis=0, dtype=np.float64), 1e-6)
            self.a_mean = np.mean(a, axis=0, dtype=np.float64)
            self.a_std = np.maximum(np.std(a, axis=0, dtype=np.float64), 1e-6)
        else:
            self.z_mean = np.zeros(self.latent_dim, dtype=np.float64)
            self.z_std = np.ones(self.latent_dim, dtype=np.float64)
            self.a_mean = np.zeros(self.action_dim, dtype=np.float64)
            self.a_std = np.ones(self.action_dim, dtype=np.float64)
        self._torch_cache.clear()

    def _norm_z(self, z: np.ndarray) -> np.ndarray:
        return (z - self.z_mean) / self.z_std

    def _norm_a(self, a: np.ndarray) -> np.ndarray:
        return (a - self.a_mean) / self.a_std

    def _apply_clamp_np(self, z_next: np.ndarray) -> np.ndarray:
        if self.max_z_norm_factor is None or self.max_train_z_norm is None:
            return z_next
        cap = float(self.max_z_norm_factor) * float(self.max_train_z_norm)
        norms = np.linalg.norm(z_next, axis=-1, keepdims=True)
        scale = np.minimum(1.0, cap / np.maximum(norms, 1e-12))
        return z_next * scale

    def _apply_clamp_torch(self, z_next: torch.Tensor) -> torch.Tensor:
        if self.max_z_norm_factor is None or self.max_train_z_norm is None:
            return z_next
        cap = float(self.max_z_norm_factor) * float(self.max_train_z_norm)
        norms = torch.linalg.norm(z_next, dim=-1, keepdim=True).clamp_min(1e-12)
        scale = torch.clamp(cap / norms, max=1.0)
        return z_next * scale

    def spectral_radius(self) -> float:
        raise NotImplementedError

    def rollout_numpy(self, z_init: np.ndarray, a_seq: np.ndarray) -> np.ndarray:
        """Open-loop rollout on numpy arrays.

        Args:
            z_init: (N, D) or (N, H_init, D) initial latent frame(s).
            a_seq: (N, T, M) future standardized action blocks, or
                   tuple (a_past, a_seq) via `rollout_numpy_with_history`.
        Returns:
            pred_z: (N, T, D) predicted future latent frames (z_{t+1} ... z_{t+T}).
        """
        return self.rollout_numpy_with_history(z_init, a_seq, a_past=None)

    def rollout_numpy_with_history(
        self,
        z_init: np.ndarray,
        a_seq: np.ndarray,
        a_past: np.ndarray | None = None,
    ) -> np.ndarray:
        raise NotImplementedError

    def rollout_torch(
        self,
        z_init: torch.Tensor,
        a_seq: torch.Tensor,
        a_past: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Batched GPU/CPU rollout returning full (N, H_init + T, D) trajectory."""
        raise NotImplementedError

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "reg_lambda": self.reg_lambda,
            "standardize": self.standardize,
            "max_z_norm_factor": self.max_z_norm_factor,
            "fit_time_sec": self.fit_time_sec,
            "spectral_radius": self.spectral_radius(),
            "history_len": self.history_len,
            "num_parameters": int(self.w_matrix.size) if self.w_matrix is not None else 0,
        }


class RidgeDMDc(BaseKoopmanPredictor):
    """Closed-form residual Ridge-DMDc: Delta z_t = A z_t + B a_t + c."""

    name = "Ridge-DMDc"
    history_len = 1

    def fit(self, split: TrajectorySplit) -> "RidgeDMDc":
        t0 = time.perf_counter()
        z_curr, a_curr, z_next = extract_one_step_arrays(split)
        self._fit_scalers(z_curr, a_curr)
        z_tilde = self._norm_z(z_curr)
        a_tilde = self._norm_a(a_curr)
        ones = np.ones((z_curr.shape[0], 1), dtype=np.float64)
        phi = np.concatenate([z_tilde, a_tilde, ones], axis=1)
        delta_z = z_next - z_curr
        self.w_matrix = solve_ridge_unpenalized_intercept(phi, delta_z, self.reg_lambda)
        self.fit_time_sec = time.perf_counter() - t0
        self._torch_cache.clear()
        return self

    def autonomous_jacobian(self) -> np.ndarray:
        """Exact autonomous Jacobian d z_{t+1} / d z_t = I_D + W_z^T diag(1 / sigma_z)."""
        assert self.w_matrix is not None and self.z_std is not None
        D = self.latent_dim
        w_z = self.w_matrix[:D, :]  # (D, D) in row-vector convention
        return np.eye(D, dtype=np.float64) + w_z.T * (1.0 / self.z_std)[None, :]

    def spectral_radius(self) -> float:
        eigs = np.linalg.eigvals(self.autonomous_jacobian())
        return float(np.max(np.abs(eigs)))

    def step_numpy(self, z_t: np.ndarray, a_t: np.ndarray) -> np.ndarray:
        assert self.w_matrix is not None
        z64 = np.asarray(z_t, dtype=np.float64)
        a64 = np.asarray(a_t, dtype=np.float64)
        phi = np.concatenate(
            [self._norm_z(z64), self._norm_a(a64), np.ones((z64.shape[0], 1), dtype=np.float64)],
            axis=1,
        )
        z_next = z64 + phi @ self.w_matrix
        return self._apply_clamp_np(z_next)

    def rollout_numpy_with_history(
        self,
        z_init: np.ndarray,
        a_seq: np.ndarray,
        a_past: np.ndarray | None = None,
    ) -> np.ndarray:
        z_cur = np.asarray(z_init[:, -1] if z_init.ndim == 3 else z_init, dtype=np.float64)
        T = a_seq.shape[1]
        preds = np.empty((z_cur.shape[0], T, self.latent_dim), dtype=np.float64)
        for t in range(T):
            z_cur = self.step_numpy(z_cur, a_seq[:, t])
            preds[:, t] = z_cur
        return preds

    def _get_torch_tensors(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        key = (str(device), dtype)
        if key not in self._torch_cache:
            assert self.w_matrix is not None
            self._torch_cache[key] = {
                "w": torch.as_tensor(self.w_matrix, device=device, dtype=dtype),
                "z_mean": torch.as_tensor(self.z_mean, device=device, dtype=dtype),
                "z_inv_std": torch.as_tensor(1.0 / self.z_std, device=device, dtype=dtype),
                "a_mean": torch.as_tensor(self.a_mean, device=device, dtype=dtype),
                "a_inv_std": torch.as_tensor(1.0 / self.a_std, device=device, dtype=dtype),
            }
        return self._torch_cache[key]

    def rollout_torch(
        self,
        z_init: torch.Tensor,
        a_seq: torch.Tensor,
        a_past: torch.Tensor | None = None,
    ) -> torch.Tensor:
        compute_dtype = torch.float32 if z_init.dtype == torch.bfloat16 else z_init.dtype
        buf = self._get_torch_tensors(z_init.device, compute_dtype)
        z_hist = z_init.to(compute_dtype)
        a_fut = a_seq.to(compute_dtype)
        N, T, _ = a_fut.shape
        ones = torch.ones((N, 1), device=z_init.device, dtype=compute_dtype)

        frames = list(z_hist.unbind(dim=1))
        z_cur = frames[-1]
        for t in range(T):
            z_tilde = (z_cur - buf["z_mean"]) * buf["z_inv_std"]
            a_tilde = (a_fut[:, t] - buf["a_mean"]) * buf["a_inv_std"]
            phi = torch.cat([z_tilde, a_tilde, ones], dim=-1)
            z_cur = self._apply_clamp_torch(z_cur + phi @ buf["w"])
            frames.append(z_cur)
        return torch.stack(frames, dim=1).to(z_init.dtype)


class BilinearKoopman(BaseKoopmanPredictor):
    """Closed-form Bilinear Koopman:
    Delta z_t = A z_t + B a_t + sum_j a_{t,j} N_j (P_k z_t) + c.

    When `pca_rank` is None or >= D, P_k = I_D (exact full bilinear interaction a_t (x) z_t).
    When `pca_rank` < D, P_k projects standardized z_t onto its top-k training principal axes.
    """

    name = "Bilinear-Koopman"
    history_len = 1

    def __init__(
        self,
        reg_lambda: float = 1.0,
        standardize: bool = True,
        pca_rank: int | None = None,
        max_z_norm_factor: float | None = None,
    ) -> None:
        super().__init__(
            reg_lambda=reg_lambda,
            standardize=standardize,
            max_z_norm_factor=max_z_norm_factor,
        )
        self.pca_rank = pca_rank
        self.proj_matrix: np.ndarray | None = None  # (D, k_eff)
        self.effective_rank_k: int = 0

    def _fit_bilinear_basis(self, z_tilde: np.ndarray) -> None:
        D = z_tilde.shape[1]
        if self.pca_rank is None or self.pca_rank >= D:
            self.proj_matrix = np.eye(D, dtype=np.float64)
            self.effective_rank_k = D
        else:
            k = int(self.pca_rank)
            z_centered = z_tilde - np.mean(z_tilde, axis=0, keepdims=True)
            _, _, vt = scipy.linalg.svd(z_centered, full_matrices=False)
            self.proj_matrix = np.asarray(vt[:k].T, dtype=np.float64)  # (D, k)
            self.effective_rank_k = k

    def _build_phi_np(self, z64: np.ndarray, a64: np.ndarray) -> np.ndarray:
        assert self.proj_matrix is not None
        z_tilde = self._norm_z(z64)
        a_tilde = self._norm_a(a64)
        u = z_tilde if self.effective_rank_k == self.latent_dim else (z_tilde @ self.proj_matrix)
        bilin = (a_tilde[:, :, None] * u[:, None, :]).reshape(z64.shape[0], -1)
        ones = np.ones((z64.shape[0], 1), dtype=np.float64)
        return np.concatenate([z_tilde, a_tilde, bilin, ones], axis=1)

    def fit(self, split: TrajectorySplit) -> "BilinearKoopman":
        t0 = time.perf_counter()
        z_curr, a_curr, z_next = extract_one_step_arrays(split)
        self._fit_scalers(z_curr, a_curr)
        z_tilde = self._norm_z(z_curr)
        self._fit_bilinear_basis(z_tilde)
        phi = self._build_phi_np(z_curr, a_curr)
        delta_z = z_next - z_curr
        self.w_matrix = solve_ridge_unpenalized_intercept(phi, delta_z, self.reg_lambda)
        self.fit_time_sec = time.perf_counter() - t0
        self._torch_cache.clear()
        return self

    def autonomous_jacobian(self, a_eq: np.ndarray | None = None) -> np.ndarray:
        """Exact Jacobian d z_{t+1} / d z_t evaluated at equilibrium action a_eq (default 0 in raw/norm)."""
        assert self.w_matrix is not None and self.proj_matrix is not None
        D = self.latent_dim
        M = self.action_dim
        K = self.effective_rank_k
        if a_eq is None:
            a_tilde_eq = np.zeros(M, dtype=np.float64)
        else:
            a_tilde_eq = self._norm_a(np.asarray(a_eq, dtype=np.float64).reshape(1, M))[0]

        w_z = self.w_matrix[:D, :]  # (D, D)
        w_bilin = self.w_matrix[D + M : D + M + M * K, :].reshape(M, K, D)
        # Contribution of bilinear term sum_j a_tilde_j (u @ W_bilin[j]) where u = z_tilde @ P_k
        bilin_grad_z_tilde = np.zeros((D, D), dtype=np.float64)
        for j in range(M):
            if abs(a_tilde_eq[j]) > 0.0:
                bilin_grad_z_tilde += a_tilde_eq[j] * (self.proj_matrix @ w_bilin[j])
        total_w_z = w_z + bilin_grad_z_tilde
        return np.eye(D, dtype=np.float64) + total_w_z.T * (1.0 / self.z_std)[None, :]

    def spectral_radius(self) -> float:
        # Evaluate at zero standardized action (mean training action)
        a_mean_raw = self.a_mean if self.a_mean is not None else None
        eigs = np.linalg.eigvals(self.autonomous_jacobian(a_eq=a_mean_raw))
        return float(np.max(np.abs(eigs)))

    def step_numpy(self, z_t: np.ndarray, a_t: np.ndarray) -> np.ndarray:
        assert self.w_matrix is not None
        z64 = np.asarray(z_t, dtype=np.float64)
        a64 = np.asarray(a_t, dtype=np.float64)
        phi = self._build_phi_np(z64, a64)
        return self._apply_clamp_np(z64 + phi @ self.w_matrix)

    def rollout_numpy_with_history(
        self,
        z_init: np.ndarray,
        a_seq: np.ndarray,
        a_past: np.ndarray | None = None,
    ) -> np.ndarray:
        z_cur = np.asarray(z_init[:, -1] if z_init.ndim == 3 else z_init, dtype=np.float64)
        T = a_seq.shape[1]
        preds = np.empty((z_cur.shape[0], T, self.latent_dim), dtype=np.float64)
        for t in range(T):
            z_cur = self.step_numpy(z_cur, a_seq[:, t])
            preds[:, t] = z_cur
        return preds

    def _get_torch_tensors(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        key = (str(device), dtype)
        if key not in self._torch_cache:
            assert self.w_matrix is not None and self.proj_matrix is not None
            is_identity_proj = self.effective_rank_k == self.latent_dim and np.allclose(
                self.proj_matrix, np.eye(self.latent_dim)
            )
            self._torch_cache[key] = {
                "w": torch.as_tensor(self.w_matrix, device=device, dtype=dtype),
                "proj": None
                if is_identity_proj
                else torch.as_tensor(self.proj_matrix, device=device, dtype=dtype),
                "z_mean": torch.as_tensor(self.z_mean, device=device, dtype=dtype),
                "z_inv_std": torch.as_tensor(1.0 / self.z_std, device=device, dtype=dtype),
                "a_mean": torch.as_tensor(self.a_mean, device=device, dtype=dtype),
                "a_inv_std": torch.as_tensor(1.0 / self.a_std, device=device, dtype=dtype),
            }
        return self._torch_cache[key]

    def rollout_torch(
        self,
        z_init: torch.Tensor,
        a_seq: torch.Tensor,
        a_past: torch.Tensor | None = None,
    ) -> torch.Tensor:
        compute_dtype = torch.float32 if z_init.dtype == torch.bfloat16 else z_init.dtype
        buf = self._get_torch_tensors(z_init.device, compute_dtype)
        z_hist = z_init.to(compute_dtype)
        a_fut = a_seq.to(compute_dtype)
        N, T, _ = a_fut.shape
        ones = torch.ones((N, 1), device=z_init.device, dtype=compute_dtype)
        proj = buf["proj"]

        frames = list(z_hist.unbind(dim=1))
        z_cur = frames[-1]
        for t in range(T):
            z_tilde = (z_cur - buf["z_mean"]) * buf["z_inv_std"]
            a_tilde = (a_fut[:, t] - buf["a_mean"]) * buf["a_inv_std"]
            u = z_tilde if proj is None else (z_tilde @ proj)
            bilin = (a_tilde.unsqueeze(2) * u.unsqueeze(1)).reshape(N, -1)
            phi = torch.cat([z_tilde, a_tilde, bilin, ones], dim=-1)
            z_cur = self._apply_clamp_torch(z_cur + phi @ buf["w"])
            frames.append(z_cur)
        return torch.stack(frames, dim=1).to(z_init.dtype)

    def metadata(self) -> dict[str, Any]:
        meta = super().metadata()
        meta["pca_rank"] = self.effective_rank_k
        return meta


class DelayKoopman(BaseKoopmanPredictor):
    """History-matched Delay-Coordinate Koopman (H_hist = 3 matching LeWM Predictor).

    Uses [z_t, z_{t-1}, ..., z_{t-H+1}] and [a_t, a_{t-1}, ..., a_{t-H+1}],
    plus optional current-step bilinear interaction a_t (x) P_k z_t (when bilinear_rank > 0).
    """

    name = "DelayK-Koopman"

    def __init__(
        self,
        history_len: int = 3,
        reg_lambda: float = 1.0,
        standardize: bool = True,
        bilinear_rank: int = 32,
        max_z_norm_factor: float | None = None,
    ) -> None:
        super().__init__(
            reg_lambda=reg_lambda,
            standardize=standardize,
            max_z_norm_factor=max_z_norm_factor,
        )
        self.history_len = int(history_len)
        self.bilinear_rank = int(bilinear_rank)
        self.proj_matrix: np.ndarray | None = None
        self.effective_rank_k: int = 0

    def fit(self, split: TrajectorySplit) -> "DelayKoopman":
        t0 = time.perf_counter()
        z_curr_1, a_curr_1, _ = extract_one_step_arrays(split)
        # Fit per-frame and per-action-block scalers on 1-step marginals
        self._fit_scalers(z_curr_1, a_curr_1)

        if self.bilinear_rank > 0:
            z_tilde_1 = self._norm_z(z_curr_1)
            k = min(self.bilinear_rank, self.latent_dim)
            if k == self.latent_dim:
                self.proj_matrix = np.eye(self.latent_dim, dtype=np.float64)
            else:
                zc = z_tilde_1 - np.mean(z_tilde_1, axis=0, keepdims=True)
                _, _, vt = scipy.linalg.svd(zc, full_matrices=False)
                self.proj_matrix = np.asarray(vt[:k].T, dtype=np.float64)
            self.effective_rank_k = k
        else:
            self.proj_matrix = None
            self.effective_rank_k = 0

        z_hist_flat, a_hist_flat, z_next = extract_delay_arrays(split, history_len=self.history_len)
        phi = self._build_phi_np(z_hist_flat, a_hist_flat)
        z_t = z_hist_flat[:, : self.latent_dim]
        delta_z = z_next - z_t
        self.w_matrix = solve_ridge_unpenalized_intercept(phi, delta_z, self.reg_lambda)
        self.fit_time_sec = time.perf_counter() - t0
        self._torch_cache.clear()
        return self

    def _build_phi_np(self, z_hist_flat: np.ndarray, a_hist_flat: np.ndarray) -> np.ndarray:
        N = z_hist_flat.shape[0]
        H = self.history_len
        D = self.latent_dim
        M = self.action_dim
        zh = z_hist_flat.reshape(N, H, D)
        ah = a_hist_flat.reshape(N, H, M)
        zh_tilde = (zh - self.z_mean[None, None, :]) / self.z_std[None, None, :]
        ah_tilde = (ah - self.a_mean[None, None, :]) / self.a_std[None, None, :]

        parts = [zh_tilde.reshape(N, H * D), ah_tilde.reshape(N, H * M)]
        if self.effective_rank_k > 0 and self.proj_matrix is not None:
            u0 = zh_tilde[:, 0, :] @ self.proj_matrix
            a0 = ah_tilde[:, 0, :]
            bilin = (a0[:, :, None] * u0[:, None, :]).reshape(N, M * self.effective_rank_k)
            parts.append(bilin)
        parts.append(np.ones((N, 1), dtype=np.float64))
        return np.concatenate(parts, axis=1)

    def spectral_radius(self) -> float:
        """Spectral radius of the (H * D) x (H * D) delay-coordinate companion matrix at mean action."""
        assert self.w_matrix is not None
        H = self.history_len
        D = self.latent_dim
        companion = np.zeros((H * D, H * D), dtype=np.float64)
        # Top D rows: z_{t+1} = z_t + sum_{lag=0..H-1} W_{z,lag}^T diag(1/z_std) z_{t-lag}
        for lag in range(H):
            w_lag = self.w_matrix[lag * D : (lag + 1) * D, :]  # (D, D)
            block = w_lag.T * (1.0 / self.z_std)[None, :]
            if lag == 0:
                block = block + np.eye(D, dtype=np.float64)
            companion[:D, lag * D : (lag + 1) * D] = block
        for lag in range(1, H):
            companion[lag * D : (lag + 1) * D, (lag - 1) * D : lag * D] = np.eye(D, dtype=np.float64)
        eigs = np.linalg.eigvals(companion)
        return float(np.max(np.abs(eigs)))

    def rollout_numpy_with_history(
        self,
        z_init: np.ndarray,
        a_seq: np.ndarray,
        a_past: np.ndarray | None = None,
    ) -> np.ndarray:
        assert self.w_matrix is not None
        H = self.history_len
        D = self.latent_dim
        M = self.action_dim
        z_in = np.asarray(z_init[:, None, :] if z_init.ndim == 2 else z_init, dtype=np.float64)
        N, H_in, _ = z_in.shape
        a_fut = np.asarray(a_seq, dtype=np.float64)
        T = a_fut.shape[1]

        if a_past is None:
            a_hist_in = np.zeros((N, max(0, H_in - 1), M), dtype=np.float64)
        else:
            a_hist_in = np.asarray(a_past, dtype=np.float64)

        z_frames = [z_in[:, i, :] for i in range(H_in)]
        a_all = [a_hist_in[:, i, :] for i in range(a_hist_in.shape[1])] + [
            a_fut[:, t, :] for t in range(T)
        ]

        preds = np.empty((N, T, D), dtype=np.float64)
        for t in range(T):
            curr_idx = H_in - 1 + t
            z_lags = []
            a_lags = []
            for lag in range(H):
                zi = curr_idx - lag
                z_lags.append(z_frames[zi] if zi >= 0 else z_frames[0])
                ai = curr_idx - lag
                a_lags.append(a_all[ai] if ai >= 0 else np.zeros((N, M), dtype=np.float64))
            z_flat = np.concatenate(z_lags, axis=1)
            a_flat = np.concatenate(a_lags, axis=1)
            phi = self._build_phi_np(z_flat, a_flat)
            z_next = self._apply_clamp_np(z_frames[-1] + phi @ self.w_matrix)
            z_frames.append(z_next)
            preds[:, t] = z_next
        return preds

    def _get_torch_tensors(self, device: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        key = (str(device), dtype)
        if key not in self._torch_cache:
            assert self.w_matrix is not None
            self._torch_cache[key] = {
                "w": torch.as_tensor(self.w_matrix, device=device, dtype=dtype),
                "proj": None
                if self.proj_matrix is None
                else torch.as_tensor(self.proj_matrix, device=device, dtype=dtype),
                "z_mean": torch.as_tensor(self.z_mean, device=device, dtype=dtype),
                "z_inv_std": torch.as_tensor(1.0 / self.z_std, device=device, dtype=dtype),
                "a_mean": torch.as_tensor(self.a_mean, device=device, dtype=dtype),
                "a_inv_std": torch.as_tensor(1.0 / self.a_std, device=device, dtype=dtype),
            }
        return self._torch_cache[key]

    def rollout_torch(
        self,
        z_init: torch.Tensor,
        a_seq: torch.Tensor,
        a_past: torch.Tensor | None = None,
    ) -> torch.Tensor:
        compute_dtype = torch.float32 if z_init.dtype == torch.bfloat16 else z_init.dtype
        buf = self._get_torch_tensors(z_init.device, compute_dtype)
        z_hist = z_init.to(compute_dtype)
        a_fut = a_seq.to(compute_dtype)
        N, H_in, D = z_hist.shape
        T = a_fut.shape[1]
        M = a_fut.shape[2]
        H = self.history_len

        if a_past is None:
            a_past_t = torch.zeros((N, max(0, H_in - 1), M), device=z_init.device, dtype=compute_dtype)
        else:
            a_past_t = a_past.to(compute_dtype)

        z_frames = list(z_hist.unbind(dim=1))
        a_all = list(a_past_t.unbind(dim=1)) + list(a_fut.unbind(dim=1))
        zero_a_tilde = (torch.zeros((N, M), device=z_init.device, dtype=compute_dtype) - buf["a_mean"]) * buf["a_inv_std"]
        ones = torch.ones((N, 1), device=z_init.device, dtype=compute_dtype)
        proj = buf["proj"]

        z_tilde_frames = [(zf - buf["z_mean"]) * buf["z_inv_std"] for zf in z_frames]
        a_tilde_all = [(af - buf["a_mean"]) * buf["a_inv_std"] for af in a_all]

        for t in range(T):
            curr_idx = H_in - 1 + t
            z_lags = [
                z_tilde_frames[curr_idx - lag] if (curr_idx - lag) >= 0 else z_tilde_frames[0]
                for lag in range(H)
            ]
            a_lags = [
                a_tilde_all[curr_idx - lag] if (curr_idx - lag) >= 0 else zero_a_tilde
                for lag in range(H)
            ]
            parts = z_lags + a_lags
            if proj is not None:
                u0 = z_lags[0] @ proj
                a0 = a_lags[0]
                parts.append((a0.unsqueeze(2) * u0.unsqueeze(1)).reshape(N, -1))
            parts.append(ones)
            phi = torch.cat(parts, dim=-1)
            z_next = self._apply_clamp_torch(z_frames[-1] + phi @ buf["w"])
            z_frames.append(z_next)
            z_tilde_frames.append((z_next - buf["z_mean"]) * buf["z_inv_std"])
        return torch.stack(z_frames, dim=1).to(z_init.dtype)

    def metadata(self) -> dict[str, Any]:
        meta = super().metadata()
        meta["bilinear_rank"] = self.effective_rank_k
        return meta


class ResidualMLPPredictor(BaseKoopmanPredictor):
    """Fast 2-layer LayerNorm-GELU residual MLP diagnostic control (Branch B).

    Distinguishes 1-step Markov contact nonlinearity from multi-step causal Transformer
    attention when auditing PushT / Cube contact regimes.
    """

    name = "ResidualMLP-2L"
    history_len = 1

    def __init__(
        self,
        hidden_dim: int = 512,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 25,
        batch_size: int = 512,
        seed: int = 42,
    ) -> None:
        super().__init__(reg_lambda=weight_decay, standardize=True)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.net: nn.Module | None = None

    def fit(
        self,
        train_split: TrajectorySplit,
        val_split: TrajectorySplit | None = None,
        device: str = "cpu",
    ) -> "ResidualMLPPredictor":
        t0 = time.perf_counter()
        torch.manual_seed(self.seed)
        z_curr, a_curr, z_next = extract_one_step_arrays(train_split)
        self._fit_scalers(z_curr, a_curr)
        x_np = np.concatenate([self._norm_z(z_curr), self._norm_a(a_curr)], axis=1).astype(np.float32)
        y_np = (z_next - z_curr).astype(np.float32)

        in_dim = self.latent_dim + self.action_dim
        out_dim = self.latent_dim
        net = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, out_dim),
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        x_t = torch.from_numpy(x_np).to(device)
        y_t = torch.from_numpy(y_np).to(device)
        n = x_t.shape[0]
        gen = torch.Generator(device="cpu").manual_seed(self.seed)

        best_state = None
        best_val = float("inf")
        self.net = net

        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(n, generator=gen).to(device)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                pred = net(x_t[idx])
                loss = torch.nn.functional.mse_loss(pred, y_t[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            net.eval()
            if val_split is not None:
                val_mse = compute_validation_rollout_mse(self, val_split, horizon=10)
                if val_mse < best_val:
                    best_val = val_mse
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net = net
        self.fit_time_sec = time.perf_counter() - t0
        return self

    def spectral_radius(self) -> float:
        return float("nan")

    def rollout_numpy_with_history(
        self,
        z_init: np.ndarray,
        a_seq: np.ndarray,
        a_past: np.ndarray | None = None,
    ) -> np.ndarray:
        assert self.net is not None
        device = next(self.net.parameters()).device
        with torch.inference_mode():
            zt = torch.as_tensor(
                z_init[:, None, :] if z_init.ndim == 2 else z_init,
                dtype=torch.float32,
                device=device,
            )
            at = torch.as_tensor(a_seq, dtype=torch.float32, device=device)
            full = self.rollout_torch(zt, at)
            return full[:, zt.shape[1] :, :].cpu().numpy().astype(np.float64)

    def rollout_torch(
        self,
        z_init: torch.Tensor,
        a_seq: torch.Tensor,
        a_past: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.net is not None
        net_dev = next(self.net.parameters()).device
        if net_dev != z_init.device:
            self.net = self.net.to(z_init.device)
        compute_dtype = torch.float32 if z_init.dtype == torch.bfloat16 else z_init.dtype
        z_mean = torch.as_tensor(self.z_mean, device=z_init.device, dtype=compute_dtype)
        z_inv = torch.as_tensor(1.0 / self.z_std, device=z_init.device, dtype=compute_dtype)
        a_mean = torch.as_tensor(self.a_mean, device=z_init.device, dtype=compute_dtype)
        a_inv = torch.as_tensor(1.0 / self.a_std, device=z_init.device, dtype=compute_dtype)

        z_hist = z_init.to(compute_dtype)
        a_fut = a_seq.to(compute_dtype)
        frames = list(z_hist.unbind(dim=1))
        z_cur = frames[-1]
        for t in range(a_fut.shape[1]):
            zt_norm = (z_cur - z_mean) * z_inv
            at_norm = (a_fut[:, t] - a_mean) * a_inv
            delta = self.net(torch.cat([zt_norm, at_norm], dim=-1))
            z_cur = self._apply_clamp_torch(z_cur + delta)
            frames.append(z_cur)
        return torch.stack(frames, dim=1).to(z_init.dtype)


def extract_rollout_windows(
    split: TrajectorySplit,
    horizon: int,
    history_len: int = 1,
    max_windows: int = 4096,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract contiguous multi-step windows for open-loop rollout evaluation.

    Returns:
        z_init: (W, H_hist, D)
        a_past: (W, H_hist - 1, M)
        a_seq:  (W, horizon, M)
        z_true: (W, horizon, D)
    """
    H = int(history_len)
    T = int(horizon)
    z_inits, a_pasts, a_seqs, z_trues = [], [], [], []
    for z_seq, a_seq in zip(split.z_seqs, split.a_seqs):
        L = min(z_seq.shape[0] - 1, a_seq.shape[0])
        if L < T:
            continue
        z_arr = np.asarray(z_seq, dtype=np.float64)
        a_arr = np.asarray(a_seq, dtype=np.float64)
        D = z_arr.shape[1]
        M = a_arr.shape[1]
        for t in range(0, L - T + 1):
            z_win = np.empty((H, D), dtype=np.float64)
            a_p = np.zeros((max(0, H - 1), M), dtype=np.float64)
            for k in range(H):
                idx = t - (H - 1 - k)
                z_win[k] = z_arr[idx] if idx >= 0 else z_arr[0]
            for k in range(H - 1):
                idx = t - (H - 1 - k)
                if idx >= 0:
                    a_p[k] = a_arr[idx]
            z_inits.append(z_win)
            a_pasts.append(a_p)
            a_seqs.append(a_arr[t : t + T])
            z_trues.append(z_arr[t + 1 : t + 1 + T])

    if not z_inits:
        raise ValueError(f"No trajectory windows of horizon={horizon} available in split.")

    n_total = len(z_inits)
    if n_total > max_windows:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(n_total, size=max_windows, replace=False))
        z_inits = [z_inits[i] for i in sel]
        a_pasts = [a_pasts[i] for i in sel]
        a_seqs = [a_seqs[i] for i in sel]
        z_trues = [z_trues[i] for i in sel]

    return (
        np.stack(z_inits, axis=0),
        np.stack(a_pasts, axis=0),
        np.stack(a_seqs, axis=0),
        np.stack(z_trues, axis=0),
    )


def compute_validation_rollout_mse(
    predictor: BaseKoopmanPredictor,
    val_split: TrajectorySplit,
    horizon: int = 10,
) -> float:
    """Compute multi-step open-loop rollout MSE strictly on validation trajectories."""
    max_avail = max((min(z.shape[0] - 1, a.shape[0]) for z, a in zip(val_split.z_seqs, val_split.a_seqs)), default=1)
    h_eff = max(1, min(int(horizon), int(max_avail)))
    z_init, a_past, a_seq, z_true = extract_rollout_windows(
        val_split,
        horizon=h_eff,
        history_len=predictor.history_len,
    )
    preds = predictor.rollout_numpy_with_history(z_init, a_seq, a_past=a_past)
    if not np.all(np.isfinite(preds)):
        return float("inf")
    err = preds - z_true
    # Guard against numerical overflow before squaring
    if np.max(np.abs(err)) > 1e6:
        return float("inf")
    return float(np.mean(err * err))


def select_best_ridge_dmdc(
    train_split: TrajectorySplit,
    val_split: TrajectorySplit,
    lambdas: Sequence[float] = DEFAULT_LAMBDA_GRID,
    standardize_options: Sequence[bool] = (True,),
    val_horizon: int = 10,
) -> tuple[RidgeDMDc, list[dict[str, Any]]]:
    """Select Ridge-DMDc hyperparameters strictly on held-out validation rollout MSE."""
    records: list[dict[str, Any]] = []
    best_model: RidgeDMDc | None = None
    best_mse = float("inf")

    for std_flag in standardize_options:
        for lam in lambdas:
            cand = RidgeDMDc(reg_lambda=lam, standardize=std_flag).fit(train_split)
            val_mse = compute_validation_rollout_mse(cand, val_split, horizon=val_horizon)
            rho = cand.spectral_radius()
            records.append(
                {
                    "reg_lambda": float(lam),
                    "standardize": bool(std_flag),
                    "val_rollout_mse": float(val_mse),
                    "spectral_radius": float(rho),
                    "fit_time_sec": float(cand.fit_time_sec),
                }
            )
            if val_mse < best_mse:
                best_mse = val_mse
                best_model = cand

    assert best_model is not None
    return best_model, records


def select_best_bilinear_koopman(
    train_split: TrajectorySplit,
    val_split: TrajectorySplit,
    lambdas: Sequence[float] = DEFAULT_LAMBDA_GRID,
    pca_ranks: Sequence[int | None] = (None, 64, 32),
    standardize_options: Sequence[bool] = (True, False),
    clamp_factors: Sequence[float | None] = (None, 2.5),
    val_horizon: int = 10,
) -> tuple[BilinearKoopman, list[dict[str, Any]]]:
    """Validation-only model selection for Bilinear-Koopman (including Gate 1D conditioning grid)."""
    records: list[dict[str, Any]] = []
    best_model: BilinearKoopman | None = None
    best_mse = float("inf")

    for std_flag in standardize_options:
        for rank in pca_ranks:
            for lam in lambdas:
                base_cand = BilinearKoopman(
                    reg_lambda=lam,
                    standardize=std_flag,
                    pca_rank=rank,
                    max_z_norm_factor=None,
                ).fit(train_split)
                rho = base_cand.spectral_radius()

                for clamp in clamp_factors:
                    if clamp is None:
                        cand = base_cand
                    else:
                        # Only evaluate clamp if unclamped rollout has elevated norm or rho > 1.02
                        if rho <= 1.02 and best_mse < float("inf"):
                            continue
                        cand = BilinearKoopman(
                            reg_lambda=lam,
                            standardize=std_flag,
                            pca_rank=rank,
                            max_z_norm_factor=clamp,
                        )
                        cand.__dict__.update({k: v for k, v in base_cand.__dict__.items() if k != "max_z_norm_factor"})
                        cand.max_z_norm_factor = clamp

                    val_mse = compute_validation_rollout_mse(cand, val_split, horizon=val_horizon)
                    records.append(
                        {
                            "reg_lambda": float(lam),
                            "standardize": bool(std_flag),
                            "pca_rank": cand.effective_rank_k,
                            "max_z_norm_factor": clamp,
                            "val_rollout_mse": float(val_mse),
                            "spectral_radius": float(rho),
                            "fit_time_sec": float(cand.fit_time_sec),
                        }
                    )
                    if val_mse < best_mse:
                        best_mse = val_mse
                        best_model = cand

    assert best_model is not None
    return best_model, records


def select_best_delay_koopman(
    train_split: TrajectorySplit,
    val_split: TrajectorySplit,
    history_len: int = 3,
    lambdas: Sequence[float] = DEFAULT_LAMBDA_GRID,
    bilinear_ranks: Sequence[int] = (0, 32, 64),
    val_horizon: int = 10,
) -> tuple[DelayKoopman, list[dict[str, Any]]]:
    """Validation-only selection for history-matched DelayK-Koopman (H_hist = 3)."""
    records: list[dict[str, Any]] = []
    best_model: DelayKoopman | None = None
    best_mse = float("inf")

    for brank in bilinear_ranks:
        for lam in lambdas:
            cand = DelayKoopman(
                history_len=history_len,
                reg_lambda=lam,
                standardize=True,
                bilinear_rank=brank,
            ).fit(train_split)
            val_mse = compute_validation_rollout_mse(cand, val_split, horizon=val_horizon)
            rho = cand.spectral_radius()
            records.append(
                {
                    "reg_lambda": float(lam),
                    "bilinear_rank": cand.effective_rank_k,
                    "val_rollout_mse": float(val_mse),
                    "spectral_radius": float(rho),
                    "fit_time_sec": float(cand.fit_time_sec),
                }
            )
            if val_mse < best_mse:
                best_mse = val_mse
                best_model = cand

    assert best_model is not None
    return best_model, records
