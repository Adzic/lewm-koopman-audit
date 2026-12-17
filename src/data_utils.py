"""Streaming Hugging Face dataset extraction, zero-leakage episode splitting,
latent trajectory caching, and resumable paired closed-loop MPC evaluation.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src.koopman import TrajectorySplit


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class EnvSpec:
    key: str
    display_name: str
    hf_repo: str
    archive_filename: str
    h5_filename: str
    env_name: str
    raw_action_dim: int
    frameskip: int = 5
    goal_offset_steps: int = 25
    eval_budget: int = 50
    regime: str = "smooth"
    world_kwargs: dict[str, Any] = field(default_factory=dict)

    @property
    def action_block_dim(self) -> int:
        return self.raw_action_dim * self.frameskip


ENV_SPECS: dict[str, EnvSpec] = {
    "tworoom": EnvSpec(
        key="tworoom",
        display_name="TwoRoom",
        hf_repo="quentinll/lewm-tworooms",
        archive_filename="tworoom.tar.zst",
        h5_filename="tworoom.h5",
        env_name="swm/TwoRoom-v1",
        raw_action_dim=2,
        regime="smooth",
    ),
    "reacher": EnvSpec(
        key="reacher",
        display_name="Reacher",
        hf_repo="quentinll/lewm-reacher",
        archive_filename="reacher.tar.zst",
        h5_filename="reacher.h5",
        env_name="swm/ReacherDMControl-v0",
        raw_action_dim=2,
        regime="smooth",
        world_kwargs={"task": "qpos_match"},
    ),
    "pusht": EnvSpec(
        key="pusht",
        display_name="PushT",
        hf_repo="quentinll/lewm-pusht",
        archive_filename="pusht_expert_train.h5.zst",
        h5_filename="pusht_expert_train.h5",
        env_name="swm/PushT-v1",
        raw_action_dim=2,
        regime="contact",
    ),
    "cube": EnvSpec(
        key="cube",
        display_name="OGBCube",
        hf_repo="quentinll/lewm-cube",
        archive_filename="cube_single_expert.tar.zst",
        h5_filename="cube_single_expert.h5",
        env_name="swm/OGBCube-v0",
        raw_action_dim=5,
        regime="contact",
        world_kwargs={
            "env_type": "single",
            "ob_type": "states",
            "multiview": False,
            "width": 224,
            "height": 224,
            "visualize_info": False,
            "terminate_at_goal": True,
        },
    ),
}


def build_eval_callables(env_key: str, available_columns: Sequence[str]) -> list[dict[str, Any]]:
    """Construct `World.evaluate(..., callables=...)` matching upstream configs and actual HDF5 columns."""
    cols = set(available_columns)
    if env_key == "tworoom":
        # Upstream plan/config/tworoom.yaml uses pos_agent while legacy le-wm used proprio
        if "pos_agent" in cols:
            st_col = "pos_agent"
        elif "proprio" in cols:
            st_col = "proprio"
        else:
            st_col = "state"
        return [
            {"method": "_set_state", "args": {"state": {"value": st_col, "in_dataset": True}}},
            {
                "method": "_set_goal_state",
                "args": {"goal_state": {"value": f"goal_{st_col}", "in_dataset": True}},
            },
        ]

    if env_key == "pusht":
        return [
            {"method": "_set_state", "args": {"state": {"value": "state", "in_dataset": True}}},
            {
                "method": "_set_goal_state",
                "args": {"goal_state": {"value": "goal_state", "in_dataset": True}},
            },
        ]

    if env_key == "reacher":
        return [
            {
                "method": "set_state",
                "args": {
                    "qpos": {"value": "qpos", "in_dataset": True},
                    "qvel": {"value": "qvel", "in_dataset": True},
                },
            },
            {
                "method": "set_target_qpos",
                "args": {"target_qpos": {"value": "goal_qpos", "in_dataset": True}},
            },
        ]

    if env_key == "cube":
        pos_col = "privileged_block_0_pos" if "privileged_block_0_pos" in cols else "block_pos"
        quat_col = "privileged_block_0_quat" if "privileged_block_0_quat" in cols else "block_quat"
        return [
            {
                "method": "set_state",
                "args": {
                    "qpos": {"value": "qpos", "in_dataset": True},
                    "qvel": {"value": "qvel", "in_dataset": True},
                },
            },
            {
                "method": "set_target_pos",
                "args": {
                    "cube_id": {"value": 0, "in_dataset": False},
                    "target_pos": {"value": f"goal_{pos_col}", "in_dataset": True},
                    "target_quat": {"value": f"goal_{quat_col}", "in_dataset": True},
                },
            },
        ]

    raise ValueError(f"Unknown env_key: {env_key}")


def make_imagenet_transform(img_size: int = 224, dtype: torch.dtype = torch.float32):
    """Exact ImageNet + Resize transform used by `stable-worldmodel` `eval_wm.py`."""
    from torchvision.transforms import v2 as transforms

    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(dtype, scale=True),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.Resize(size=img_size, antialias=True),
        ]
    )


def normalize_uint8_nhwc_batch(
    frames_nhwc: np.ndarray,
    img_size: int = 224,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Vectorized GPU/CPU uint8 (N, H, W, 3) -> ImageNet-normalized (N, 3, img_size, img_size)."""
    import torch.nn.functional as F

    x = torch.from_numpy(np.ascontiguousarray(frames_nhwc)).to(device=device)
    if x.ndim == 4 and x.shape[-1] in (1, 3):
        x = x.permute(0, 3, 1, 2)
    x = x.to(torch.float32) / 255.0
    if x.shape[-2] != img_size or x.shape[-1] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False, antialias=True)
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    x = (x - mean) / std
    return x.to(dtype)


def decompress_zst_archive(archive_path: Path, out_dir: Path, expected_h5_name: str) -> Path:
    """Stream-decompress either `.tar.zst` or `.h5.zst` and delete the `.zst` upon verification."""
    import zstandard as zstd

    out_dir.mkdir(parents=True, exist_ok=True)
    target_h5 = out_dir / expected_h5_name
    if target_h5.is_file():
        return target_h5

    zstd_bin = shutil.which("zstd")
    is_tar = archive_path.name.endswith(".tar.zst")
    t0 = time.perf_counter()

    if is_tar:
        if zstd_bin is not None:
            cmd = f'"{zstd_bin}" -d -c "{archive_path}" | tar -xf - -C "{out_dir}"'
            subprocess.run(["bash", "-c", cmd], check=True)
        else:
            with archive_path.open("rb") as fin:
                dctx = zstd.ZstdDecompressor()
                with dctx.stream_reader(fin) as reader:
                    with tarfile.open(fileobj=reader, mode="r|") as tf:
                        tf.extractall(path=out_dir)

        if not target_h5.is_file():
            found = list(out_dir.rglob("*.h5"))
            if not found:
                raise FileNotFoundError(f"No .h5 file found after extracting {archive_path}")
            found[0].replace(target_h5)
    else:
        tmp_h5 = out_dir / f".tmp_{expected_h5_name}"
        if zstd_bin is not None:
            subprocess.run([zstd_bin, "-d", "-f", str(archive_path), "-o", str(tmp_h5)], check=True)
        else:
            with archive_path.open("rb") as fin, tmp_h5.open("wb") as fout:
                dctx = zstd.ZstdDecompressor()
                dctx.copy_stream(fin, fout, read_size=8 * 1024 * 1024)
        tmp_h5.replace(target_h5)

    # Verify HDF5 header before unlinking compressed archive
    with h5py.File(target_h5, "r") as f:
        _ = f["ep_len"][:]
    archive_path.unlink(missing_ok=True)
    elapsed = time.perf_counter() - t0
    print(f"[data_utils] Decompressed {expected_h5_name} ({target_h5.stat().st_size / 1e9:.2f} GB) in {elapsed:.1f}s")
    return target_h5


def ensure_hf_h5_dataset(env_key: str, scratch_dir: Path) -> Path:
    """Download & decompress the official `quentinll/lewm-*` HDF5 dataset onto local scratch SSD."""
    from huggingface_hub import hf_hub_download

    spec = ENV_SPECS[env_key]
    env_scratch = scratch_dir / "datasets" / env_key
    env_scratch.mkdir(parents=True, exist_ok=True)
    target_h5 = env_scratch / spec.h5_filename
    if target_h5.is_file():
        return target_h5

    print(f"[data_utils] Downloading {spec.hf_repo}/{spec.archive_filename} to {env_scratch}...")
    dl_path = Path(
        hf_hub_download(
            repo_id=spec.hf_repo,
            filename=spec.archive_filename,
            repo_type="dataset",
            local_dir=str(env_scratch / "_dl"),
        )
    )
    h5_path = decompress_zst_archive(dl_path, env_scratch, spec.h5_filename)
    shutil.rmtree(env_scratch / "_dl", ignore_errors=True)
    return h5_path


def remap_vit_v4_to_v5_state_dict(
    state_dict: dict[str, Any],
    model_keys: set[str] | torch.nn.Module,
) -> tuple[dict[str, Any], int]:
    """Remap transformers v4 ViTModel state_dict keys (`encoder.encoder.layer.*`) to v5 (`encoder.layers.*`)."""
    target_keys = set(model_keys.state_dict().keys()) if isinstance(model_keys, torch.nn.Module) else set(model_keys)
    needs_v5 = any(k.startswith("encoder.layers.") for k in target_keys)
    has_v4 = any(k.startswith("encoder.encoder.layer.") for k in state_dict)
    if not (needs_v5 and has_v4):
        return state_dict, 0

    suffix_map = (
        (".attention.attention.query.", ".attention.q_proj."),
        (".attention.attention.key.", ".attention.k_proj."),
        (".attention.attention.value.", ".attention.v_proj."),
        (".attention.output.dense.", ".attention.o_proj."),
        (".intermediate.dense.", ".mlp.fc1."),
        (".output.dense.", ".mlp.fc2."),
    )
    remapped: dict[str, Any] = {}
    n_remapped = 0
    for k, v in state_dict.items():
        if k.startswith("encoder.encoder.layer."):
            nk = "encoder.layers." + k[len("encoder.encoder.layer.") :]
            for old_s, new_s in suffix_map:
                nk = nk.replace(old_s, new_s)
            remapped[nk] = v
            n_remapped += 1
        else:
            remapped[k] = v
    return remapped, n_remapped


def load_lewm_pretrained(repo_id: str, scratch_dir: Path) -> torch.nn.Module:
    """Download and instantiate a Hugging Face `quentinll/lewm-*` model robustly."""
    from hydra.utils import instantiate
    from huggingface_hub import hf_hub_download

    model_dir = Path(scratch_dir) / "hf_models" / repo_id.replace("/", "--")
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"[load_lewm_pretrained] Downloading config.json from {repo_id}...")
    config_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename="config.json",
            repo_type="model",
            local_dir=str(model_dir),
        )
    )
    print(f"[load_lewm_pretrained] Downloading weights.pt from {repo_id}...")
    weights_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename="weights.pt",
            repo_type="model",
            local_dir=str(model_dir),
        )
    )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    print(f"[load_lewm_pretrained] Instantiating target={config.get('_target_')}...")
    model = instantiate(config)

    print(f"[load_lewm_pretrained] Loading weights from {weights_path}...")
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    state_dict, n_remapped = remap_vit_v4_to_v5_state_dict(state_dict, model)
    if n_remapped > 0:
        print(f"[load_lewm_pretrained] Remapped {n_remapped} transformers v4->v5 ViT keys.")
    model.load_state_dict(state_dict, strict=True)
    return model


def make_disjoint_episode_splits(
    num_episodes: int,
    seed: int = 42,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
) -> dict[str, np.ndarray]:
    """Partition episode indices into disjoint 80/10/10 train/val/test episode sets."""
    if num_episodes < 5:
        raise ValueError(f"Need >= 5 episodes for disjoint train/val/test splits, got {num_episodes}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_episodes)
    n_train = max(2, int(round(num_episodes * train_frac)))
    n_val = max(1, int(round(num_episodes * val_frac)))
    if n_train + n_val >= num_episodes:
        n_train = max(2, num_episodes - 2)
        n_val = 1
    train_eps = np.sort(perm[:n_train])
    val_eps = np.sort(perm[n_train : n_train + n_val])
    test_eps = np.sort(perm[n_train + n_val :])
    return {
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "test_episodes": test_eps,
    }


class CachedEvalDataset:
    """Compact disk-backed evaluation dataset shim compatible with `World._evaluate_from_dataset`.

    Stores only the start (`t0`) and goal (`t0 + goal_offset`) snapshots for paired test episodes
    (~10-25 MB for 100 episodes), allowing closed-loop MPC evaluation and resume even after
    deleting 30-95 GB raw `.h5` training files from scratch disk.
    """

    def __init__(self, payload: dict[str, Any]) -> None:
        self.column_names: list[str] = list(payload["column_names"])
        self.episode_column_names: list[str] = list(payload.get("episode_column_names", []))
        self.pairs: list[dict[str, Any]] = list(payload["pairs"])
        self._lookup: dict[tuple[int, int], dict[str, Any]] = {
            (int(item["episode_idx"]), int(item["start_step"])): item for item in self.pairs
        }

    @classmethod
    def from_file(cls, path: str | Path) -> "CachedEvalDataset":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return cls(payload)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "column_names": self.column_names,
                "episode_column_names": self.episode_column_names,
                "pairs": self.pairs,
            },
            p,
        )

    @property
    def episodes_idx(self) -> np.ndarray:
        return np.array([int(p["episode_idx"]) for p in self.pairs], dtype=np.int64)

    @property
    def start_steps(self) -> np.ndarray:
        return np.array([int(p["start_step"]) for p in self.pairs], dtype=np.int64)

    def subset(self, indices: Sequence[int]) -> tuple["CachedEvalDataset", np.ndarray, np.ndarray]:
        sub_pairs = [self.pairs[i] for i in indices]
        sub_ds = CachedEvalDataset(
            {
                "column_names": self.column_names,
                "episode_column_names": self.episode_column_names,
                "pairs": sub_pairs,
            }
        )
        return sub_ds, sub_ds.episodes_idx, sub_ds.start_steps

    def get_episode_data(self, episodes_idx: Sequence[int]) -> dict[str, list[Any]]:
        out: dict[str, list[Any]] = {c: [] for c in self.episode_column_names}
        by_ep = {int(p["episode_idx"]): p.get("episode_data", {}) for p in self.pairs}
        for ep in episodes_idx:
            ed = by_ep.get(int(ep), {})
            for c in self.episode_column_names:
                out[c].append(ed.get(c))
        return out

    def load_chunk(
        self,
        episodes_idx: np.ndarray,
        start: np.ndarray,
        end: np.ndarray,
    ) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        for ep, s, _e in zip(episodes_idx, start, end):
            key = (int(ep), int(s))
            if key not in self._lookup:
                raise KeyError(f"Requested eval pair {key} not present in CachedEvalDataset.")
            rec = self._lookup[key]
            step_dict: dict[str, Any] = {}
            for col in self.column_names:
                if col not in rec["columns"]:
                    continue
                val = rec["columns"][col]
                if isinstance(val, np.ndarray):
                    t_val = torch.from_numpy(val)
                    # HDF5Dataset returns pixels in (T, C, H, W) so _extract_init_goal permutes to HWC
                    if col.startswith("pixels") and t_val.ndim == 4 and t_val.shape[-1] in (1, 3):
                        t_val = t_val.permute(0, 3, 1, 2)
                    step_dict[col] = t_val
                else:
                    step_dict[col] = val
            chunks.append(step_dict)
        return chunks


def build_cached_eval_pack_from_h5(
    h5_path: Path,
    test_episodes: np.ndarray,
    num_eval: int = 100,
    goal_offset_steps: int = 25,
    seed: int = 42,
) -> CachedEvalDataset:
    """Sample `num_eval` deterministic paired (start, goal) slices strictly from `test_episodes`."""
    with h5py.File(h5_path, "r") as f:
        ep_len = f["ep_len"][:]
        ep_offset = f["ep_offset"][:]
        col_names = [k for k in f.keys() if k not in ("ep_len", "ep_offset")]

        candidates: list[tuple[int, int]] = []
        for ep_id in test_episodes:
            L = int(ep_len[ep_id])
            max_s = L - goal_offset_steps - 1
            if max_s >= 0:
                for s in range(0, max_s + 1):
                    candidates.append((int(ep_id), int(s)))

        if len(candidates) < num_eval:
            raise ValueError(
                f"Only {len(candidates)} valid test starting points in {h5_path.name}, requested {num_eval}."
            )

        rng = np.random.default_rng(seed)
        chosen_idx = np.sort(rng.choice(len(candidates), size=num_eval, replace=False))

        pairs: list[dict[str, Any]] = []
        for ci in chosen_idx:
            ep_id, s_step = candidates[int(ci)]
            g_start = int(ep_offset[ep_id]) + s_step
            g_goal = g_start + goal_offset_steps
            col_payload: dict[str, Any] = {}
            for col in col_names:
                ds = f[col]
                v0 = ds[g_start]
                v1 = ds[g_goal]
                if isinstance(v0, (bytes, str)) or np.asarray(v0).dtype.kind in ("S", "U", "O"):
                    val_s = v0.decode() if isinstance(v0, bytes) else v0
                    col_payload[col] = val_s
                else:
                    col_payload[col] = np.stack([np.asarray(v0), np.asarray(v1)], axis=0)
            pairs.append(
                {
                    "episode_idx": ep_id,
                    "start_step": s_step,
                    "columns": col_payload,
                }
            )

    return CachedEvalDataset(
        {
            "column_names": col_names,
            "episode_column_names": [],
            "pairs": pairs,
        }
    )


def fit_action_scaler_from_h5(
    h5_path: Path,
    train_episodes: np.ndarray,
) -> StandardScaler:
    """Fit 1-step action `StandardScaler` strictly on `train_episodes`."""
    with h5py.File(h5_path, "r") as f:
        ep_len = f["ep_len"][:]
        ep_offset = f["ep_offset"][:]
        all_actions = f["action"][:]

    chunks = []
    for ep_id in train_episodes:
        off = int(ep_offset[ep_id])
        ln = int(ep_len[ep_id])
        act = all_actions[off : off + ln]
        act = act[~np.isnan(act).any(axis=-1)]
        if act.size > 0:
            chunks.append(act)
    mat = np.concatenate(chunks, axis=0)
    scaler = StandardScaler()
    scaler.fit(mat)
    return scaler


def save_scaler_json(scaler: StandardScaler, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "var": scaler.var_.tolist(),
        "n_features_in": int(scaler.n_features_in_),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_scaler_json(path: Path) -> StandardScaler:
    payload = json.loads(path.read_text(encoding="utf-8"))
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(payload["mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(payload["scale"], dtype=np.float64)
    scaler.var_ = np.asarray(payload["var"], dtype=np.float64)
    scaler.n_features_in_ = int(payload["n_features_in"])
    return scaler


def _resolve_state_array_from_h5(f: h5py.File, g_start: int, g_end: int, frameskip: int) -> np.ndarray | None:
    for key in ("control_state", "state", "proprio", "pos_agent", "qpos"):
        if key in f:
            arr = np.asarray(f[key][g_start:g_end:frameskip], dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            return arr
    return None


def _resolve_distractor_array_from_h5(f: h5py.File, g_start: int, g_end: int, frameskip: int) -> np.ndarray | None:
    if "distractor_state" in f:
        arr = np.asarray(f["distractor_state"][g_start:g_end:frameskip], dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        return arr
    return None


@torch.inference_mode()
def extract_strided_trajectories_from_h5(
    h5_path: Path,
    episode_ids: np.ndarray,
    encode_fn: Any,
    action_scaler: StandardScaler,
    frameskip: int = 5,
    img_size: int = 224,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    max_episodes: int | None = None,
) -> TrajectorySplit:
    """Extract strided (frameskip=5) latent trajectories (Z_ep, A_ep, S_ep, D_ep) directly from HDF5."""
    sel_eps = np.asarray(episode_ids, dtype=np.int64)
    if max_episodes is not None and sel_eps.size > max_episodes:
        rng = np.random.default_rng(42)
        sel_eps = np.sort(rng.choice(sel_eps, size=max_episodes, replace=False))

    z_seqs: list[np.ndarray] = []
    a_seqs: list[np.ndarray] = []
    s_seqs: list[np.ndarray] = []
    d_seqs: list[np.ndarray] = []
    kept_ep_ids: list[int] = []
    has_state = False
    has_dist = False

    with h5py.File(h5_path, "r") as f:
        ep_len = f["ep_len"][:]
        ep_offset = f["ep_offset"][:]
        all_actions = f["action"][:]
        pix_ds = f["pixels"]

        frame_buffer: list[np.ndarray] = []
        ep_slices: list[tuple[int, int]] = []
        pending_actions: list[np.ndarray] = []
        pending_states: list[np.ndarray | None] = []
        pending_dists: list[np.ndarray | None] = []

        for ep_id in sel_eps:
            L = int(ep_len[ep_id])
            K = (L - 1) // frameskip
            if K < 1:
                continue
            off = int(ep_offset[ep_id])
            end_frame_idx = off + K * frameskip + 1
            frames = pix_ds[off:end_frame_idx:frameskip]  # (K + 1, H, W, 3) uint8
            raw_act = np.nan_to_num(all_actions[off : off + K * frameskip], nan=0.0)
            norm_act = action_scaler.transform(raw_act).reshape(K, -1).astype(np.float32)

            st_arr = _resolve_state_array_from_h5(f, off, end_frame_idx, frameskip)
            ds_arr = _resolve_distractor_array_from_h5(f, off, end_frame_idx, frameskip)
            if st_arr is not None:
                has_state = True
            if ds_arr is not None:
                has_dist = True

            start_buf = sum(fr.shape[0] for fr in frame_buffer)
            frame_buffer.append(frames)
            ep_slices.append((start_buf, start_buf + frames.shape[0]))
            pending_actions.append(norm_act)
            pending_states.append(st_arr)
            pending_dists.append(ds_arr)
            kept_ep_ids.append(int(ep_id))

        if not frame_buffer:
            raise ValueError(f"No valid episodes extracted from {h5_path}")

        all_frames = np.concatenate(frame_buffer, axis=0)
        del frame_buffer

    total_frames = all_frames.shape[0]
    emb_chunks: list[np.ndarray] = []
    for start in range(0, total_frames, batch_size):
        end = min(start + batch_size, total_frames)
        x = normalize_uint8_nhwc_batch(all_frames[start:end], img_size=img_size, device=device, dtype=dtype)
        z = encode_fn(x)
        emb_chunks.append(z.float().cpu().numpy().astype(np.float32))
    all_embs = np.concatenate(emb_chunks, axis=0)

    for idx, (s_i, e_i) in enumerate(ep_slices):
        z_seqs.append(all_embs[s_i:e_i])
        a_seqs.append(pending_actions[idx])
        if has_state and pending_states[idx] is not None:
            s_seqs.append(pending_states[idx])
        if has_dist and pending_dists[idx] is not None:
            d_seqs.append(pending_dists[idx])

    return TrajectorySplit(
        z_seqs=z_seqs,
        a_seqs=a_seqs,
        episode_ids=kept_ep_ids,
        s_seqs=s_seqs if (has_state and len(s_seqs) == len(z_seqs)) else None,
        d_seqs=d_seqs if (has_dist and len(d_seqs) == len(z_seqs)) else None,
    )


def save_trajectory_split(split: TrajectorySplit, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "z_seqs": split.z_seqs,
            "a_seqs": split.a_seqs,
            "episode_ids": split.episode_ids,
            "s_seqs": split.s_seqs,
            "d_seqs": split.d_seqs,
        },
        path,
    )


def load_trajectory_split(path: Path) -> TrajectorySplit:
    d = torch.load(path, map_location="cpu", weights_only=False)
    return TrajectorySplit(
        z_seqs=d["z_seqs"],
        a_seqs=d["a_seqs"],
        episode_ids=d.get("episode_ids", []),
        s_seqs=d.get("s_seqs"),
        d_seqs=d.get("d_seqs"),
    )


class TimedWorldModelPolicy:
    """Thin timing proxy around `swm.policy.WorldModelPolicy` logging ms/replan step."""

    def __init__(self, inner_policy: Any, sync_cuda: bool = True) -> None:
        self.inner = inner_policy
        self.sync_cuda = bool(sync_cuda and torch.cuda.is_available())
        self.replan_times_ms: list[float] = []
        self.call_times_ms: list[float] = []
        self._step_counter = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def set_env(self, env: Any) -> None:
        self.inner.set_env(env)

    def get_action(self, info_dict: dict[str, Any], **kwargs: Any) -> np.ndarray:
        # WorldModelPolicy replans whenever action_buffer is empty
        buf = getattr(self.inner, "action_buffer", None)
        is_replan = buf is None or (hasattr(buf, "shape") and buf.shape[1] == 0)
        if self.sync_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        act = self.inner.get_action(info_dict, **kwargs)
        if self.sync_cuda:
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.call_times_ms.append(dt_ms)
        if is_replan:
            self.replan_times_ms.append(dt_ms)
        self._step_counter += 1
        return act


def run_paired_mpc_evaluation(
    env_key: str,
    model_name: str,
    dynamics_model: torch.nn.Module,
    eval_dataset: CachedEvalDataset,
    action_scaler: StandardScaler,
    jsonl_log_path: Path,
    num_episodes: int = 50,
    eval_batch_size: int = 10,
    history_len: int = 1,
    num_samples: int = 300,
    n_steps: int = 30,
    topk: int = 30,
    var_scale: float = 1.0,
    seed: int = 42,
    device: str = "cuda",
    img_dtype: torch.dtype = torch.float32,
    pre_wrappers: list[Any] | None = None,
) -> dict[str, Any]:
    """Run paired closed-loop CEM MPC in resumable episode batches with atomic JSONL logging."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    import stable_worldmodel as swm

    spec = ENV_SPECS[env_key]
    total_n = min(int(num_episodes), len(eval_dataset.pairs))
    jsonl_log_path.parent.mkdir(parents=True, exist_ok=True)

    # Load already-completed episodes for clean resume after Colab disconnect
    completed: dict[int, dict[str, Any]] = {}
    if jsonl_log_path.is_file():
        for line in jsonl_log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("model") == model_name and rec.get("env") == env_key:
                completed[int(rec["pair_id"])] = rec

    callables = build_eval_callables(env_key, eval_dataset.column_names)
    transform = {
        "pixels": make_imagenet_transform(224, dtype=img_dtype),
        "goal": make_imagenet_transform(224, dtype=img_dtype),
    }
    process = {"action": action_scaler}

    pending_ids = [i for i in range(total_n) if i not in completed]
    if pending_ids:
        print(
            f"[mpc] {env_key} | {model_name}: running {len(pending_ids)}/{total_n} episodes "
            f"(resumed {len(completed)} cached)..."
        )

    for b_start in range(0, len(pending_ids), eval_batch_size):
        batch_pair_ids = pending_ids[b_start : b_start + eval_batch_size]
        bs = len(batch_pair_ids)
        sub_ds, ep_idx_arr, start_arr = eval_dataset.subset(batch_pair_ids)

        world = swm.World(
            env_name=spec.env_name,
            num_envs=bs,
            image_shape=(224, 224),
            max_episode_steps=2 * spec.eval_budget,
            pre_wrappers=pre_wrappers,
            **spec.world_kwargs,
        )
        try:
            plan_cfg = swm.PlanConfig(
                horizon=5,
                receding_horizon=5,
                action_block=spec.frameskip,
                history_len=history_len,
            )
            objective = swm.planning.GoalMSE()
            cost = swm.planning.ShootingCostEvaluator(dynamics_model, objective)
            solver = swm.planning.CEMSolver(
                cost=cost,
                batch_size=bs,
                num_samples=num_samples,
                var_scale=var_scale,
                n_steps=n_steps,
                topk=topk,
                device=device,
                seed=seed + int(batch_pair_ids[0]),
            )
            base_policy = swm.policy.WorldModelPolicy(
                solver=solver,
                config=plan_cfg,
                process=process,
                transform=transform,
            )
            timed_policy = TimedWorldModelPolicy(base_policy, sync_cuda=(device.startswith("cuda")))
            world.set_policy(timed_policy)

            res = world.evaluate(
                dataset=sub_ds,
                episodes_idx=ep_idx_arr,
                start_steps=start_arr,
                goal_offset=spec.goal_offset_steps,
                eval_budget=spec.eval_budget,
                callables=callables,
            )
            per_env_replan_ms = (
                float(np.mean(timed_policy.replan_times_ms)) / max(1, bs)
                if timed_policy.replan_times_ms
                else 0.0
            )
            per_env_step_ms = (
                float(np.mean(timed_policy.call_times_ms)) / max(1, bs)
                if timed_policy.call_times_ms
                else 0.0
            )

            with jsonl_log_path.open("a", encoding="utf-8") as fout:
                for local_i, pair_id in enumerate(batch_pair_ids):
                    rec = {
                        "env": env_key,
                        "model": model_name,
                        "pair_id": int(pair_id),
                        "episode_idx": int(ep_idx_arr[local_i]),
                        "start_step": int(start_arr[local_i]),
                        "success": bool(res["episode_successes"][local_i]),
                        "replan_ms_per_env": per_env_replan_ms,
                        "step_ms_per_env": per_env_step_ms,
                        "history_len": int(history_len),
                    }
                    fout.write(json.dumps(rec) + "\n")
                    completed[int(pair_id)] = rec
                fout.flush()
        finally:
            try:
                world.close()
            except Exception:
                pass

    ordered = [completed[i] for i in range(total_n)]
    successes = [bool(r["success"]) for r in ordered]
    mean_replan_ms = float(np.mean([r["replan_ms_per_env"] for r in ordered]))
    mean_step_ms = float(np.mean([r["step_ms_per_env"] for r in ordered]))
    return {
        "env": env_key,
        "model": model_name,
        "n_episodes": total_n,
        "success_rate_pct": float(np.mean(successes) * 100.0),
        "episode_successes": successes,
        "replan_ms_per_env": mean_replan_ms,
        "step_ms_per_env": mean_step_ms,
    }
