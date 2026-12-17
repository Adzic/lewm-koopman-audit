"""Pre-flight mathematical, gauge, zero-leakage & wrapper contract unit tests."""

from __future__ import annotations

import ast
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn

try:
    import gymnasium as gym
    from gymnasium import spaces

    _GymBase = gym.Env
except ImportError:
    gym = None
    spaces = None

    class _GymBase:  # type: ignore[no-redef]
        def reset(self, *, seed=None, options=None):
            return None

from src.data_utils import (
    CachedEvalDataset,
    build_eval_callables,
    make_disjoint_episode_splits,
    remap_vit_v4_to_v5_state_dict,
)
from src.diagnostics import (
    compute_effective_rank,
    compute_residual_delta_r2,
    episode_grouped_ridge_probe_r2,
    evaluate_koopman_open_loop,
    evaluate_zerodyn_open_loop,
    paired_mcnemar_and_bootstrap,
    pusht_contact_regime_breakdown,
)
from src.distractors import DISTRACTOR_CELLS, Distractor2x2Wrapper
from src.koopman import (
    BilinearKoopman,
    DelayKoopman,
    ResidualMLPPredictor,
    RidgeDMDc,
    TrajectorySplit,
    select_best_bilinear_koopman,
    select_best_delay_koopman,
    select_best_ridge_dmdc,
)
from src.pixel_vae import ConvPixelDecoder224, PixelVAEWorldModel, pixel_vae_loss_step
from src.plotting import (
    plot_fig1_exp1_predictor_swap,
    plot_fig2_exp2_2x2_distractors,
    plot_fig3_variance_allocation_and_rank,
)
from src.wrappers import (
    FrozenDINOv2Encoder,
    KoopmanWorldModelWrapper,
    ZeroDynamicsWrapper,
)


ROOT = Path(__file__).resolve().parents[1]


def test_all_python_sources_parse_cleanly_and_notebook_has_no_base64():
    py_files = list((ROOT / "src").glob("*.py")) + list((ROOT / "scripts").glob("*.py"))
    assert len(py_files) >= 12
    for p in py_files:
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    nb_text = (ROOT / "colab_lewm_audit.ipynb").read_text(encoding="utf-8")
    assert "_SCRIPT_B64" not in nb_text
    assert "base64" not in nb_text


def test_ridge_dmdc_unpenalized_intercept_and_exact_jacobian():
    rng = np.random.default_rng(123)
    D, M = 12, 4
    A_true = 0.08 * rng.normal(size=(D, D))
    B_true = 0.15 * rng.normal(size=(D, M))
    c_true = rng.uniform(-3.0, 3.0, size=(D,))

    z_seqs, a_seqs = [], []
    for _ in range(25):
        z = np.zeros((16, D), dtype=np.float64)
        z[0] = rng.normal(size=D)
        a = rng.normal(size=(15, M))
        for t in range(15):
            z[t + 1] = z[t] + z[t] @ A_true.T + a[t] @ B_true.T + c_true
        z_seqs.append(z)
        a_seqs.append(a)

    split = TrajectorySplit(z_seqs=z_seqs, a_seqs=a_seqs)

    # Even under huge lambda=1e4, pure constant drift (A=0, B=0) must recover c_true exactly!
    const_z = [np.outer(np.arange(10), c_true) for _ in range(10)]
    const_a = [rng.normal(size=(9, M)) for _ in range(10)]
    m_const = RidgeDMDc(reg_lambda=1e4, standardize=True).fit(TrajectorySplit(const_z, const_a))
    pred_step = m_const.step_numpy(np.zeros((1, D)), np.zeros((1, M)))[0]
    np.testing.assert_allclose(pred_step, c_true, atol=1e-3)

    model = RidgeDMDc(reg_lambda=1e-8, standardize=True).fit(split)
    z0 = rng.normal(size=(5, D))
    a0 = rng.normal(size=(5, M))
    expected = z0 + z0 @ A_true.T + a0 @ B_true.T + c_true
    np.testing.assert_allclose(model.step_numpy(z0, a0), expected, atol=1e-5)

    # Numerical finite-difference verification of autonomous Jacobian
    jac = model.autonomous_jacobian()
    eps = 1e-6
    num_jac = np.zeros((D, D), dtype=np.float64)
    base_z = rng.normal(size=(1, D))
    base_a = rng.normal(size=(1, M))
    f0 = model.step_numpy(base_z, base_a)[0]
    for j in range(D):
        dz = np.zeros((1, D))
        dz[0, j] = eps
        f1 = model.step_numpy(base_z + dz, base_a)[0]
        num_jac[:, j] = (f1 - f0) / eps
    np.testing.assert_allclose(jac, num_jac, atol=1e-6)


def test_bilinear_and_delay_koopman_beat_linear_on_bilinear_system_and_match_torch():
    rng = np.random.default_rng(99)
    D, M = 10, 3
    A = -0.10 * np.eye(D)
    B = 0.10 * rng.normal(size=(D, M))
    N_mats = [0.22 * rng.normal(size=(D, D)) for _ in range(M)]

    def _gen_split(n_ep: int, seed_off: int) -> TrajectorySplit:
        rg = np.random.default_rng(seed_off)
        zs, acts = [], []
        for _ in range(n_ep):
            z = np.zeros((18, D), dtype=np.float64)
            z[0] = rg.normal(scale=0.5, size=D)
            a = rg.normal(scale=0.7, size=(17, M))
            for t in range(17):
                bilin = sum(a[t, j] * (z[t] @ N_mats[j].T) for j in range(M))
                z[t + 1] = z[t] + z[t] @ A.T + a[t] @ B.T + bilin
            zs.append(z)
            acts.append(a)
        return TrajectorySplit(zs, acts)

    tr = _gen_split(45, 1)
    va = _gen_split(12, 2)

    lin_m, _ = select_best_ridge_dmdc(tr, va, val_horizon=5)
    bil_m, _ = select_best_bilinear_koopman(tr, va, pca_ranks=(None, 6), val_horizon=5)
    del_m, _ = select_best_delay_koopman(tr, va, history_len=3, bilinear_ranks=(0, 6), val_horizon=5)

    ol_lin = evaluate_koopman_open_loop(lin_m, va, horizons=(1, 5))
    ol_bil = evaluate_koopman_open_loop(bil_m, va, horizons=(1, 5))
    ol_zero = evaluate_zerodyn_open_loop(va, horizons=(1, 5))

    assert ol_bil["horizons"]["5"]["mse"] < 0.05 * ol_lin["horizons"]["5"]["mse"]
    assert ol_bil["horizons"]["5"]["residual_delta_r2"] > 0.98
    assert ol_zero["horizons"]["5"]["residual_delta_r2"] <= 1e-6

    # Torch vs Numpy rollout parity across Bilinear and DelayK
    z_init = rng.normal(size=(8, 3, D)).astype(np.float32)
    a_past = rng.normal(size=(8, 2, M)).astype(np.float32)
    a_seq = rng.normal(size=(8, 5, M)).astype(np.float32)

    np_bil = bil_m.rollout_numpy_with_history(z_init, a_seq, a_past=a_past)
    th_bil = bil_m.rollout_torch(torch.from_numpy(z_init), torch.from_numpy(a_seq), torch.from_numpy(a_past))
    assert th_bil.shape == (8, 8, D)
    np.testing.assert_allclose(th_bil[:, 3:, :].numpy(), np_bil, atol=1e-4)

    np_del = del_m.rollout_numpy_with_history(z_init, a_seq, a_past=a_past)
    th_del = del_m.rollout_torch(torch.from_numpy(z_init), torch.from_numpy(a_seq), torch.from_numpy(a_past))
    assert th_del.shape == (8, 8, D)
    np.testing.assert_allclose(th_del[:, 3:, :].numpy(), np_del, atol=1e-4)

    # ResidualMLPPredictor smoke fit & rollout
    mlp = ResidualMLPPredictor(hidden_dim=64, epochs=3, batch_size=64).fit(tr, va)
    th_mlp = mlp.rollout_torch(torch.from_numpy(z_init[:, -1:, :]), torch.from_numpy(a_seq))
    assert th_mlp.shape == (8, 6, D)


class _DummyViTBackbone(nn.Module):
    def __init__(self, dim: int = 32, patches: int = 16):
        super().__init__()
        self.conv = nn.Conv2d(3, dim, kernel_size=14, stride=14)
        self.cls_param = nn.Parameter(torch.zeros(1, 1, dim))
        self.config = SimpleNamespace(num_register_tokens=0)

    def forward(self, pixel_values: torch.Tensor | None = None, *args, **kwargs):
        x = pixel_values if pixel_values is not None else args[0]
        feat = self.conv(x).flatten(2).transpose(1, 2)  # (N, P, D)
        cls_t = feat.mean(dim=1, keepdim=True) + self.cls_param
        tokens = torch.cat([cls_t, feat], dim=1)
        return SimpleNamespace(last_hidden_state=tokens)


class _DummyLeWM(nn.Module):
    def __init__(self, d: int = 32):
        super().__init__()
        self.encoder = _DummyViTBackbone(dim=d)
        self.projector = nn.Linear(d, d)


def test_wrappers_and_pixel_vae_contracts():
    B, S, H, T, D, M = 2, 6, 1, 5, 32, 10
    dummy = _DummyLeWM(d=D).eval()
    rng = np.random.default_rng(7)
    tr = TrajectorySplit(
        [rng.normal(size=(12, D)).astype(np.float32) for _ in range(8)],
        [rng.normal(size=(11, M)).astype(np.float32) for _ in range(8)],
    )
    k_mod = BilinearKoopman(reg_lambda=1.0, pca_rank=8).fit(tr)

    pixels = torch.randn(B, S, H, 3, 224, 224)
    actions = torch.randn(B, S, T, M)

    z_wrap = ZeroDynamicsWrapper(dummy)
    out_z = z_wrap.rollout({"pixels": pixels.clone()}, actions)
    assert out_z["predicted_emb"].shape == (B, S, H + T, D)
    assert torch.allclose(out_z["predicted_emb"][:, :, 0], out_z["predicted_emb"][:, :, -1])

    k_wrap = KoopmanWorldModelWrapper(dummy, k_mod)
    out_k = k_wrap.rollout({"pixels": pixels.clone()}, actions)
    assert out_k["predicted_emb"].shape == (B, S, H + T, D)

    # FrozenDINOv2Encoder both CLS and Spatial PCA modes
    for mode in ("cls_pca192", "spatial_pca192"):
        dino = FrozenDINOv2Encoder(_DummyViTBackbone(dim=24), mode=mode, out_dim=D)
        raw = dino.extract_raw_features(torch.randn(40, 3, 224, 224)).numpy()
        info = dino.fit_pca_from_raw(raw)
        assert info["out_dim"] == D
        dino_wrap = KoopmanWorldModelWrapper(dino, k_mod)
        out_d = dino_wrap.rollout({"pixels": pixels.clone()}, actions)
        assert out_d["predicted_emb"].shape == (B, S, H + T, D)

    # PixelVAE forward, backward & rollout
    class _TinyPred(nn.Module):
        num_frames = 3

        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(D * 2, D)

        def forward(self, emb, act_emb):
            return self.lin(torch.cat([emb, act_emb], dim=-1))

    pvae = PixelVAEWorldModel(
        encoder=_DummyViTBackbone(dim=D),
        predictor=_TinyPred(),
        action_encoder=nn.Linear(M, D),
        latent_dim=D,
    )
    pvae.decoder = ConvPixelDecoder224(latent_dim=D, base_ch=32)
    batch = {
        "pixels": torch.randn(3, 4, 3, 224, 224),
        "action": torch.randn(3, 4, M),
    }
    losses = pixel_vae_loss_step(pvae, batch)
    losses["loss"].backward()
    assert torch.isfinite(losses["recon_loss"])

    pvae.eval()
    ro = pvae.rollout({"pixels": pixels.clone()}, actions)
    assert ro["predicted_emb"].shape == (B, S, H + T, D)


class _ToyGymEnv(_GymBase):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self):
        if spaces is not None:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
            self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(4,), dtype=np.float32)
        else:
            self.action_space = SimpleNamespace(
                low=np.array([-1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32),
                shape=(2,),
            )
            self.observation_space = SimpleNamespace(shape=(4,))
        self.pos = np.zeros(2, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pos = np.zeros(2, dtype=np.float32)
        return np.zeros(4, dtype=np.float32), {"state": self.pos.copy(), "goal": self.render()}

    def step(self, action):
        self.pos = self.pos + np.asarray(action, dtype=np.float32)
        return np.zeros(4, dtype=np.float32), 0.0, False, False, {"state": self.pos.copy()}

    def render(self):
        return np.full((96, 96, 3), 120, dtype=np.uint8)


def test_distractor_2x2_wrappers_and_out_of_sample_probes():
    for cell in DISTRACTOR_CELLS:
        env = Distractor2x2Wrapper(_ToyGymEnv(), cell=cell, base_seed=42, slip_prob=0.5)
        _, info0 = env.reset(seed=10)
        assert info0["distractor_state"].shape == (8,)
        assert info0["control_state"].shape == (2,)
        f0 = env.render()
        assert f0.shape == (96, 96, 3) and f0.dtype == np.uint8
        _, _, _, _, info1 = env.step(np.array([0.2, -0.1], dtype=np.float32))
        f1 = env.render()
        if cell in ("unpredictable_irrelevant", "predictable_irrelevant"):
            assert not np.array_equal(f0, f1)
        if cell == "clean":
            assert np.allclose(info1["distractor_state"], 0.0)

    # Anti-overfitting check: high-dim D=192 random latents MUST NOT get positive R^2 on random targets!
    rng = np.random.default_rng(2027)
    z_rand = [rng.normal(size=(20, 192)) for _ in range(25)]
    y_rand = [rng.normal(size=(20, 4)) for _ in range(25)]
    null_probe = episode_grouped_ridge_probe_r2(z_rand, y_rand, episode_ids=list(range(25)), n_splits=5)
    assert null_probe["r2_oof"] < 0.05

    # True linear signal MUST achieve R^2 > 0.95 when N_train (400) > D (192)
    W_sig = rng.normal(size=(192, 3))
    y_sig = [z @ W_sig + 0.05 * rng.normal(size=(20, 3)) for z in z_rand]
    pos_probe = episode_grouped_ridge_probe_r2(z_rand, y_sig, episode_ids=list(range(25)), n_splits=5)
    assert pos_probe["r2_oof"] > 0.95


def test_mcnemar_bootstrap_splits_contact_and_plotting(tmp_path: Path):
    splits = make_disjoint_episode_splits(100, seed=42)
    assert len(set(splits["train_episodes"]) & set(splits["test_episodes"])) == 0
    assert len(set(splits["val_episodes"]) & set(splits["test_episodes"])) == 0
    assert len(build_eval_callables("tworoom", ["action", "proprio"])) == 2

    a = [True] * 40 + [False] * 10
    b = [True] * 20 + [False] * 30
    stats = paired_mcnemar_and_bootstrap(a, b)
    assert np.isclose(stats["delta_pp"], 40.0)
    assert stats["mcnemar_p"] < 1e-4

    # PushT contact splitter
    s_ep = np.zeros((6, 7), dtype=np.float32)
    s_ep[3:, 2:4] = np.array([[5.0, 0.0], [12.0, 3.0], [20.0, 6.0]])  # contact on last 3 steps
    z_ep = np.square(np.arange(6 * 4, dtype=np.float32).reshape(6, 4))
    a_ep = np.ones((5, 2), dtype=np.float32)
    sp = TrajectorySplit([z_ep], [a_ep], s_seqs=[s_ep])
    bd = pusht_contact_regime_breakdown(sp, lambda _zc, _ac: z_ep[1:].astype(np.float64))
    assert bd["free_space"]["count"] == 2
    assert bd["active_contact"]["count"] == 3
    assert np.isclose(bd["overall"]["residual_delta_r2"], 1.0)

    # CachedEvalDataset round-trip
    ds = CachedEvalDataset(
        {
            "column_names": ["pixels", "state"],
            "pairs": [
                {
                    "episode_idx": 3,
                    "start_step": 10,
                    "columns": {
                        "pixels": np.zeros((2, 32, 32, 3), dtype=np.uint8),
                        "state": np.ones((2, 4), dtype=np.float32),
                    },
                }
            ],
        }
    )
    p = tmp_path / "eval.pt"
    ds.save(p)
    ds2 = CachedEvalDataset.from_file(p)
    chunks = ds2.load_chunk(np.array([3]), np.array([10]), np.array([35]))
    assert chunks[0]["pixels"].shape == (2, 3, 32, 32)

    # Smoke-test all 3 publication figures
    exp1_mock = {
        "envs": {
            "tworoom": {
                "display_name": "TwoRoom",
                "models": {
                    "LeWM-Official": {"success_rate_pct": 90.0, "ci95_pct": [82.0, 96.0], "replan_ms_per_env": 42.0},
                    "LeWM + Bilinear-Koopman": {"success_rate_pct": 86.0, "ci95_pct": [76.0, 94.0], "replan_ms_per_env": 3.2},
                    "LeWM + ZeroDyn": {"success_rate_pct": 12.0, "ci95_pct": [4.0, 22.0], "replan_ms_per_env": 1.1},
                },
                "open_loop": {
                    "LeWM-Official": {"horizons": {"1": {"pred_d_eff": 45.0}, "10": {"pred_d_eff": 41.0}}},
                    "LeWM + Bilinear-Koopman": {"horizons": {"1": {"pred_d_eff": 45.0}, "10": {"pred_d_eff": 39.5}}},
                },
            }
        }
    }
    exp2_mock = {
        "env_display_name": "TwoRoom",
        "cells": {
            c: {
                "models": {
                    "LeWM-Enc + Transformer": {"success_rate_pct": 85.0, "ci95_pct": [75.0, 93.0]},
                    "LeWM-Enc + Bilinear-Koopman": {"success_rate_pct": 83.0, "ci95_pct": [72.0, 92.0]},
                    "Pixel-VAE-Enc + Transformer": {"success_rate_pct": 60.0, "ci95_pct": [46.0, 73.0]},
                    "Frozen-DINOv2 + Bilinear-Koopman": {"success_rate_pct": 52.0, "ci95_pct": [38.0, 66.0]},
                },
                "probes": {
                    "LeWM": {"r2_ctrl": 0.91, "r2_dist": 0.08 if c != "predictable_irrelevant" else 0.54},
                    "Pixel-VAE": {"r2_ctrl": 0.78, "r2_dist": 0.62},
                    "Frozen-DINOv2": {"r2_ctrl": 0.84, "r2_dist": 0.71},
                },
            }
            for c in DISTRACTOR_CELLS
        },
    }
    plot_fig1_exp1_predictor_swap(exp1_mock, tmp_path / "fig1.png")
    plot_fig2_exp2_2x2_distractors(exp2_mock, tmp_path / "fig2.png")
    plot_fig3_variance_allocation_and_rank(exp1_mock, exp2_mock, tmp_path / "fig3.png")
    assert (tmp_path / "fig1.png").is_file()
    assert (tmp_path / "fig2.png").is_file()
    assert (tmp_path / "fig3.png").is_file()


def test_remap_vit_v4_to_v5_state_dict():
    v4_suffixes = [
        "attention.attention.query",
        "attention.attention.key",
        "attention.attention.value",
        "attention.output.dense",
        "layernorm_before",
        "layernorm_after",
        "intermediate.dense",
        "output.dense",
    ]
    v5_suffixes = [
        "attention.q_proj",
        "attention.k_proj",
        "attention.v_proj",
        "attention.o_proj",
        "layernorm_before",
        "layernorm_after",
        "mlp.fc1",
        "mlp.fc2",
    ]
    v4_sd = {
        "encoder.embeddings.cls_token": torch.zeros(1),
        "predictor.net.0.weight": torch.zeros(1),
    }
    v5_target_keys = {"encoder.embeddings.cls_token", "predictor.net.0.weight"}
    for i in range(12):
        for s4, s5 in zip(v4_suffixes, v5_suffixes):
            for wb in ("weight", "bias"):
                v4_sd[f"encoder.encoder.layer.{i}.{s4}.{wb}"] = torch.tensor(float(i))
                v5_target_keys.add(f"encoder.layers.{i}.{s5}.{wb}")

    remapped_sd, n_remapped = remap_vit_v4_to_v5_state_dict(v4_sd, v5_target_keys)
    assert n_remapped == 192
    assert set(remapped_sd.keys()) == v5_target_keys

    # No-op when target keys are already v4
    noop_sd, n_noop = remap_vit_v4_to_v5_state_dict(v4_sd, set(v4_sd.keys()))
    assert n_noop == 0
    assert set(noop_sd.keys()) == set(v4_sd.keys())


if __name__ == "__main__":
    test_all_python_sources_parse_cleanly_and_notebook_has_no_base64()
    print("[PASS] test_all_python_sources_parse_cleanly_and_notebook_has_no_base64")
    test_ridge_dmdc_unpenalized_intercept_and_exact_jacobian()
    print("[PASS] test_ridge_dmdc_unpenalized_intercept_and_exact_jacobian")
    test_bilinear_and_delay_koopman_beat_linear_on_bilinear_system_and_match_torch()
    print("[PASS] test_bilinear_and_delay_koopman_beat_linear_on_bilinear_system_and_match_torch")
    test_wrappers_and_pixel_vae_contracts()
    print("[PASS] test_wrappers_and_pixel_vae_contracts")
    test_distractor_2x2_wrappers_and_out_of_sample_probes()
    print("[PASS] test_distractor_2x2_wrappers_and_out_of_sample_probes")
    with tempfile.TemporaryDirectory() as td:
        test_mcnemar_bootstrap_splits_contact_and_plotting(Path(td))
    print("[PASS] test_mcnemar_bootstrap_splits_contact_and_plotting")
    test_remap_vit_v4_to_v5_state_dict()
    print("[PASS] test_remap_vit_v4_to_v5_state_dict")
    print("ALL 7 UNIT TEST SUITES PASSED!")
