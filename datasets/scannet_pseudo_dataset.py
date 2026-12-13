"""Block-sampled ScanNet dataset backed by compact per-scene NPZ caches."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


IGNORE_INDEX = -100
VALID_MODES = {"T0", "T1", "T2", "T3", "T4"}


@dataclass(frozen=True)
class SceneCacheInfo:
    scene_id: str
    path: Path
    point_count: int


def read_scene_list(path: str | Path) -> list[str]:
    source = Path(path)
    scene_ids = [
        line.strip()
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not scene_ids:
        raise ValueError(f"No scene IDs were found in {source}")
    return scene_ids


def _load_cache(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        required = {
            "xyz",
            "rgb",
            "gt_labels",
            "b0_labels",
            "b2_labels",
            "b4_confidence",
        }
        missing = required.difference(payload.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        return {name: payload[name] for name in required}


def _classwise_confidence_thresholds(
    labels: np.ndarray,
    confidence: np.ndarray,
    keep_ratio: float,
    num_classes: int = 4,
) -> np.ndarray:
    keep_ratio = float(np.clip(keep_ratio, 0.01, 1.0))
    thresholds = np.full(num_classes, -np.inf, dtype=np.float32)
    if keep_ratio >= 1.0:
        return thresholds

    lower_quantile = 1.0 - keep_ratio
    for class_index in range(num_classes):
        values = confidence[labels == class_index]
        if len(values):
            thresholds[class_index] = float(
                np.quantile(values, lower_quantile, method="linear")
            )
    return thresholds


def build_supervision(
    cache: dict[str, np.ndarray],
    mode: str,
    keep_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    mode = mode.upper()
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown supervision mode {mode!r}")

    # T0 selects FRG targets; T1 selects GeoSPL targets. Neither reads the
    # ground-truth array in this function. T4 supplies manual training targets
    # for the reference and the common validation targets for every run.
    if mode == "T0":
        labels = cache["b0_labels"].astype(np.int64, copy=True)
        weights = np.ones(len(labels), dtype=np.float32)
    elif mode == "T1":
        labels = cache["b2_labels"].astype(np.int64, copy=True)
        weights = np.ones(len(labels), dtype=np.float32)
    elif mode in {"T2", "T3"}:
        labels = cache["b2_labels"].astype(np.int64, copy=True)
        confidence = cache["b4_confidence"].astype(np.float32, copy=False)
        thresholds = _classwise_confidence_thresholds(
            labels,
            confidence,
            keep_ratio=keep_ratio,
        )
        keep = confidence >= thresholds[labels]
        labels[~keep] = IGNORE_INDEX
        if mode == "T2":
            weights = keep.astype(np.float32)
        else:
            weights = confidence.copy()
            weights[~keep] = 0.0
    else:
        labels = cache["gt_labels"].astype(np.int64, copy=True)
        valid = (labels >= 0) & (labels < 4)
        labels[~valid] = IGNORE_INDEX
        weights = valid.astype(np.float32)

    return labels, weights


def estimate_class_weights(
    cache_root: str | Path,
    scene_ids: Iterable[str],
    mode: str,
    keep_ratio: float,
    num_classes: int = 4,
) -> np.ndarray:
    counts = np.zeros(num_classes, dtype=np.int64)
    root = Path(cache_root)
    for scene_id in scene_ids:
        cache = _load_cache(root / f"{scene_id}.npz")
        labels, _ = build_supervision(cache, mode, keep_ratio)
        valid = (labels >= 0) & (labels < num_classes)
        counts += np.bincount(labels[valid], minlength=num_classes)

    # The weighting rule is shared, but each run derives frequencies from its
    # own supervision. Identical optimization settings do not imply identical
    # numeric class weights; see the recorded per-seed training configurations.
    frequencies = counts / max(int(counts.sum()), 1)
    # ENet-style inverse-log weighting is stable for heavily imbalanced scenes.
    weights = 1.0 / np.log(1.20 + np.maximum(frequencies, 1e-12))
    weights /= weights.mean()
    return weights.astype(np.float32)


class ScanNetPseudoBlockDataset(Dataset):
    """Random XY-block sampler for T0--T4 downstream experiments."""

    def __init__(
        self,
        cache_root: str | Path,
        scene_list: str | Path,
        mode: str,
        num_points: int = 8192,
        blocks_per_scene: int = 8,
        block_size: float = 1.5,
        keep_ratio: float = 0.80,
        training: bool = True,
        seed: int = 2026,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.scene_ids = read_scene_list(scene_list)
        self.mode = mode.upper()
        if self.mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {sorted(VALID_MODES)}")
        self.num_points = int(num_points)
        self.blocks_per_scene = max(1, int(blocks_per_scene))
        self.block_size = float(block_size)
        self.keep_ratio = float(keep_ratio)
        self.training = bool(training)
        self.seed = int(seed)
        self.epoch = 0

        self.scene_info: list[SceneCacheInfo] = []
        for scene_id in self.scene_ids:
            path = self.cache_root / f"{scene_id}.npz"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing cache for {scene_id}: {path}. Run "
                    "tools/prepare_downstream_cache.py first."
                )
            with np.load(path, allow_pickle=False) as payload:
                point_count = int(payload["xyz"].shape[0])
            self.scene_info.append(SceneCacheInfo(scene_id, path, point_count))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.scene_info) * self.blocks_per_scene

    def _rng(self, index: int) -> np.random.Generator:
        return np.random.default_rng(
            self.seed + 1000003 * self.epoch + 9176 * index
        )

    def _sample_indices(
        self,
        xyz: np.ndarray,
        labels: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        # Only supervised points can be block centers when such points exist.
        # If all twelve attempts fail the density threshold, the fallback samples
        # the whole scene. Small candidate sets are sampled with replacement.
        valid_centers = np.flatnonzero(labels != IGNORE_INDEX)
        if len(valid_centers) == 0:
            valid_centers = np.arange(len(xyz), dtype=np.int64)

        half = self.block_size * 0.5
        candidates = np.arange(len(xyz), dtype=np.int64)
        for _ in range(12):
            center_index = int(rng.choice(valid_centers))
            center = xyz[center_index]
            in_block = (
                (np.abs(xyz[:, 0] - center[0]) <= half)
                & (np.abs(xyz[:, 1] - center[1]) <= half)
            )
            current = np.flatnonzero(in_block)
            if len(current) >= min(512, self.num_points // 4):
                candidates = current
                break

        replace = len(candidates) < self.num_points
        return rng.choice(
            candidates,
            size=self.num_points,
            replace=replace,
        )

    def __getitem__(self, index: int):
        scene_position = index // self.blocks_per_scene
        scene = self.scene_info[scene_position]
        cache = _load_cache(scene.path)
        labels, weights = build_supervision(
            cache,
            mode=self.mode,
            keep_ratio=self.keep_ratio,
        )

        rng = self._rng(index)
        selected = self._sample_indices(cache["xyz"], labels, rng)
        xyz = cache["xyz"][selected].astype(np.float32, copy=True)
        rgb = cache["rgb"][selected].astype(np.float32, copy=True)
        selected_labels = labels[selected].astype(np.int64, copy=False)
        selected_weights = weights[selected].astype(np.float32, copy=False)

        # Local coordinates preserve metric scale while reducing translation.
        xyz -= xyz.mean(axis=0, keepdims=True)
        rgb -= 0.5

        if self.training:
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            cosine, sine = np.cos(angle), np.sin(angle)
            rotation = np.asarray(
                [[cosine, -sine], [sine, cosine]],
                dtype=np.float32,
            )
            xyz[:, :2] = xyz[:, :2] @ rotation.T
            scale = float(rng.uniform(0.90, 1.10))
            xyz *= scale
            xyz += rng.normal(0.0, 0.005, size=xyz.shape).astype(np.float32)
            rgb += rng.normal(0.0, 0.02, size=rgb.shape).astype(np.float32)
            rgb = np.clip(rgb, -0.5, 0.5)

        features = np.concatenate([xyz, rgb], axis=1).astype(np.float32)
        return (
            torch.from_numpy(features),
            torch.from_numpy(selected_labels.copy()),
            torch.from_numpy(selected_weights.copy()),
            scene.scene_id,
        )
