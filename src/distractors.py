"""Unified 2x2 (Relevance x Predictability) distractor wrappers for Experiment 2.

All four cells share the exact same gymnasium.Wrapper interface (`pre_wrappers` in `World`)
and emit synchronized ground-truth `control_state` and `distractor_state` arrays in `info`
every reset and step:

1. `clean` (0, 0): Unmodified visual and transition dynamics (`distractor_state` = zeros(8)).
2. `unpredictable_irrelevant` (0, 1 — "Noisy TV"): Per-frame i.i.d. random colorful block-mosaic
   rendered in two fixed non-occluding corner/border television panels (zero temporal
   predictability, zero physical effect on task dynamics). Logs 8-d summary RGB statistics
   of the current random TV frame in `distractor_state`.
3. `predictable_irrelevant` (1, 0 — "Orbiting Sprites"): Two deterministic smoothly orbiting /
   bouncing colored circular sprites with constant angular/linear velocities (high temporal
   predictability, zero physical collision or causal effect on control). Logs exact continuous
   8-d state `[x1, y1, vx1, vy1, x2, y2, vx2, vy2]` normalized to `[-1, 1]` in `distractor_state`.
4. `unpredictable_relevant` (1, 1 — "Stochastic Action Slip"): With probability `p = 0.20` per
   step (plus mild i.i.d. contact jitter), applies an exogenous stochastic slip impulse to the
   executed action and renders a brief corner slip-indicator LED so the event is visually
   observable and causally alters transition dynamics. Logs `[slip_flag, dx, dy, ...]` in
   `distractor_state`.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any, Callable

import numpy as np

try:
    import gymnasium as gym
    _BaseWrapper = gym.Wrapper
except ImportError:  # pragma: no cover - lightweight fallback when gymnasium is absent
    gym = None  # type: ignore[assignment]

    class _BaseWrapper:  # type: ignore[no-redef]
        def __init__(self, env: Any) -> None:
            self.env = env

        @property
        def unwrapped(self) -> Any:
            return getattr(self.env, "unwrapped", self.env)

        def __getattr__(self, name: str) -> Any:
            return getattr(self.env, name)

        def close(self) -> Any:
            return self.env.close() if hasattr(self.env, "close") else None


DISTRACTOR_CELLS: tuple[str, ...] = (
    "clean",
    "unpredictable_irrelevant",
    "predictable_irrelevant",
    "unpredictable_relevant",
)

DISTRACTOR_LABELS: dict[str, str] = {
    "clean": "Clean (0,0)",
    "unpredictable_irrelevant": "Noisy-TV (Unpred, Irrel)",
    "predictable_irrelevant": "Orbiting-Sprite (Pred, Irrel)",
    "unpredictable_relevant": "Action-Slip (Unpred, Rel)",
}


def _extract_control_state(info: dict[str, Any], obs: Any) -> np.ndarray:
    """Extract canonical low-dimensional ground-truth task control state."""
    if "state" in info and isinstance(info["state"], np.ndarray):
        return np.asarray(info["state"], dtype=np.float32).reshape(-1)
    if "proprio" in info and isinstance(info["proprio"], np.ndarray):
        return np.asarray(info["proprio"], dtype=np.float32).reshape(-1)
    if isinstance(obs, dict) and "state" in obs:
        return np.asarray(obs["state"], dtype=np.float32).reshape(-1)
    if isinstance(obs, np.ndarray):
        return np.asarray(obs, dtype=np.float32).reshape(-1)
    return np.zeros(2, dtype=np.float32)


class Distractor2x2Wrapper(_BaseWrapper):
    """Gymnasium pre-wrapper implementing one cell of the 2x2 distractor matrix."""

    def __init__(
        self,
        env: Any,
        cell: str = "clean",
        base_seed: int = 1000,
        slip_prob: float = 0.20,
        slip_scale: float = 0.85,
    ) -> None:
        super().__init__(env)
        if cell not in DISTRACTOR_CELLS:
            raise ValueError(f"Unknown distractor cell '{cell}'. Expected one of {DISTRACTOR_CELLS}")
        self.cell = cell
        self.base_seed = int(base_seed)
        self.slip_prob = float(slip_prob)
        self.slip_scale = float(slip_scale)

        self._rng = np.random.default_rng(self.base_seed)
        self._episode_counter = 0
        self._step_idx = 0

        # Current visual & metadata state
        self._tv_patch_top: np.ndarray | None = None
        self._tv_patch_bot: np.ndarray | None = None
        self._sprite_phase1: float = 0.0
        self._sprite_phase2: float = 0.0
        self._omega1: float = 0.14
        self._omega2: float = -0.19
        self._last_slip_flag: float = 0.0
        self._last_slip_vec: np.ndarray = np.zeros(2, dtype=np.float32)
        self._distractor_state: np.ndarray = np.zeros(8, dtype=np.float32)

    def _sample_noisy_tv(self) -> None:
        # 4x8 vibrant block mosaic resized to corner TV strip -> high spatial survival at 224x224 ViT patch=14!
        grid_top = self._rng.integers(0, 256, size=(3, 6, 3), dtype=np.uint8)
        grid_bot = self._rng.integers(0, 256, size=(3, 6, 3), dtype=np.uint8)
        self._tv_patch_top = np.repeat(np.repeat(grid_top, 7, axis=0), 7, axis=1)  # (21, 42, 3)
        self._tv_patch_bot = np.repeat(np.repeat(grid_bot, 7, axis=0), 7, axis=1)  # (21, 42, 3)
        mean_top = grid_top.mean(axis=(0, 1)) / 255.0
        mean_bot = grid_bot.mean(axis=(0, 1)) / 255.0
        std_both = np.array([grid_top.std() / 255.0, grid_bot.std() / 255.0], dtype=np.float32)
        self._distractor_state = np.concatenate([mean_top, mean_bot, std_both]).astype(np.float32)

    def _update_orbiting_sprites(self) -> None:
        th1 = self._sprite_phase1 + self._step_idx * self._omega1
        th2 = self._sprite_phase2 + self._step_idx * self._omega2
        # Normalized [-1, 1] Lissajous / circular orbits across outer quadrants
        x1 = 0.68 * math.cos(th1)
        y1 = 0.68 * math.sin(th1)
        vx1 = -0.68 * self._omega1 * math.sin(th1)
        vy1 = 0.68 * self._omega1 * math.cos(th1)

        x2 = 0.58 * math.cos(th2)
        y2 = 0.58 * math.sin(2.0 * th2)
        vx2 = -0.58 * self._omega2 * math.sin(th2)
        vy2 = 1.16 * self._omega2 * math.cos(2.0 * th2)

        self._distractor_state = np.array(
            [x1, y1, vx1, vy1, x2, y2, vx2, vy2],
            dtype=np.float32,
        )

    def _overlay_frame(self, frame: np.ndarray, step_override: int | None = None) -> np.ndarray:
        if frame is None or self.cell == "clean":
            return frame
        out = frame.copy()
        H, W = out.shape[:2]

        if self.cell == "unpredictable_irrelevant":
            if self._tv_patch_top is None:
                self._sample_noisy_tv()
            ph, pw = self._tv_patch_top.shape[:2]
            ph_eff, pw_eff = min(ph, H // 4), min(pw, W // 3)
            out[2 : 2 + ph_eff, 2 : 2 + pw_eff] = self._tv_patch_top[:ph_eff, :pw_eff]
            out[H - 2 - ph_eff : H - 2, W - 2 - pw_eff : W - 2] = self._tv_patch_bot[:ph_eff, :pw_eff]
            return out

        if self.cell == "predictable_irrelevant":
            s_idx = self._step_idx if step_override is None else step_override
            th1 = self._sprite_phase1 + s_idx * self._omega1
            th2 = self._sprite_phase2 + s_idx * self._omega2
            cx1 = int((0.5 + 0.36 * math.cos(th1)) * (W - 1))
            cy1 = int((0.5 + 0.36 * math.sin(th1)) * (H - 1))
            cx2 = int((0.5 + 0.30 * math.cos(th2)) * (W - 1))
            cy2 = int((0.5 + 0.30 * math.sin(2.0 * th2)) * (H - 1))
            rad = max(5, int(round(0.045 * min(H, W))))
            yy, xx = np.ogrid[:H, :W]
            m1 = (xx - cx1) ** 2 + (yy - cy1) ** 2 <= rad**2
            m2 = (xx - cx2) ** 2 + (yy - cy2) ** 2 <= rad**2
            out[m1] = np.array([230, 40, 190], dtype=np.uint8)  # bright magenta sprite
            out[m2] = np.array([30, 210, 225], dtype=np.uint8)  # bright cyan sprite
            return out

        if self.cell == "unpredictable_relevant":
            if self._last_slip_flag > 0.5:
                # Visual slip indicator beacon in top-right corner (14x14 patch)
                sz = max(6, H // 16)
                out[3 : 3 + sz, W - 3 - sz : W - 3] = np.array([255, 140, 0], dtype=np.uint8)
            return out

        return out

    def _augment_info(self, info: dict[str, Any], obs: Any, is_reset: bool = False) -> dict[str, Any]:
        info["control_state"] = _extract_control_state(info, obs)
        info["distractor_state"] = self._distractor_state.copy()

        # Ensure TwoRoomEnv also exposes visual `goal` when unwrapped._target_img exists
        unwrapped = getattr(self.env, "unwrapped", self.env)
        if "goal" not in info and hasattr(unwrapped, "_target_img"):
            t_img = unwrapped._target_img
            if hasattr(t_img, "cpu"):
                t_np = t_img.detach().cpu().numpy()
                if t_np.ndim == 3 and t_np.shape[0] == 3:
                    t_np = np.transpose(t_np, (1, 2, 0))
                info["goal"] = t_np.copy()

        if is_reset and "goal" in info and isinstance(info["goal"], np.ndarray):
            if self.cell == "unpredictable_irrelevant":
                # Independent random Noisy-TV snapshot on goal frame
                cur_top, cur_bot, cur_ds = self._tv_patch_top, self._tv_patch_bot, self._distractor_state.copy()
                self._sample_noisy_tv()
                info["goal"] = self._overlay_frame(info["goal"])
                self._tv_patch_top, self._tv_patch_bot, self._distractor_state = cur_top, cur_bot, cur_ds
            elif self.cell == "predictable_irrelevant":
                info["goal"] = self._overlay_frame(info["goal"], step_override=25)
        return info

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed) + self.base_seed)
        else:
            self._episode_counter += 1
            self._rng = np.random.default_rng(self.base_seed + 7919 * self._episode_counter)

        self._step_idx = 0
        self._last_slip_flag = 0.0
        self._last_slip_vec = np.zeros(2, dtype=np.float32)

        if self.cell == "clean":
            self._distractor_state = np.zeros(8, dtype=np.float32)
        elif self.cell == "unpredictable_irrelevant":
            self._sample_noisy_tv()
        elif self.cell == "predictable_irrelevant":
            self._sprite_phase1 = float(self._rng.uniform(0.0, 2.0 * math.pi))
            self._sprite_phase2 = float(self._rng.uniform(0.0, 2.0 * math.pi))
            self._update_orbiting_sprites()
        elif self.cell == "unpredictable_relevant":
            self._distractor_state = np.zeros(8, dtype=np.float32)

        obs, info = self.env.reset(seed=seed, options=options)
        info = self._augment_info(info, obs, is_reset=True)
        return obs, info

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        self._step_idx += 1
        exec_action = np.asarray(action, dtype=np.float32).copy()

        if self.cell == "unpredictable_relevant":
            is_slip = float(self._rng.random() < self.slip_prob)
            self._last_slip_flag = is_slip
            if is_slip > 0.5:
                act_space = self.env.action_space
                low = np.asarray(act_space.low, dtype=np.float32)
                high = np.asarray(act_space.high, dtype=np.float32)
                span = np.where(np.isfinite(high - low), high - low, 2.0)
                impulse = self._rng.normal(0.0, 0.5 * self.slip_scale, size=exec_action.shape).astype(np.float32) * span
                exec_action = np.clip(exec_action + impulse, low, high)
                slip_2d = impulse.reshape(-1)[:2]
                if slip_2d.size < 2:
                    slip_2d = np.pad(slip_2d, (0, 2 - slip_2d.size))
                self._last_slip_vec = slip_2d.astype(np.float32) / np.maximum(span.reshape(-1)[:2], 1e-6)
            else:
                self._last_slip_vec = np.zeros(2, dtype=np.float32)

            ds = np.zeros(8, dtype=np.float32)
            ds[0] = self._last_slip_flag
            ds[1:3] = self._last_slip_vec
            ds[3] = float(np.linalg.norm(self._last_slip_vec))
            self._distractor_state = ds
        elif self.cell == "unpredictable_irrelevant":
            self._sample_noisy_tv()
        elif self.cell == "predictable_irrelevant":
            self._update_orbiting_sprites()
        else:
            self._distractor_state = np.zeros(8, dtype=np.float32)

        obs, reward, terminated, truncated, info = self.env.step(exec_action)
        info = self._augment_info(info, obs, is_reset=False)
        return obs, reward, terminated, truncated, info

    def render(self) -> Any:
        frame = self.env.render()
        return self._overlay_frame(frame)


def make_distractor_pre_wrapper(
    cell: str,
    base_seed: int = 1000,
    slip_prob: float = 0.20,
) -> Callable[[Any], Any]:
    """Return a wrapper factory suitable for `swm.World(..., pre_wrappers=[factory])`."""
    return partial(Distractor2x2Wrapper, cell=cell, base_seed=base_seed, slip_prob=slip_prob)
