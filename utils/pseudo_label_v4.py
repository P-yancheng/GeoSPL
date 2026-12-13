"""Scene-adaptive confidence refinement for ScanNet coarse pseudo-labels.

B4 intentionally keeps the B2 hard labels unchanged. It estimates a point-wise
confidence using three signals:

1. B2 geometric confidence.
2. Scene-adaptive support from global vertical-plane hypotheses.
3. Local supersegment-label consistency and boundary entropy.

This avoids B3's unstable hard wall-to-object conversion while preserving its
useful structural diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math

import numpy as np

from utils.pseudo_label_v2 import V2Parameters
from utils.pseudo_label_v3 import (
    V3Parameters,
    V3SceneFeatures,
    prepare_v3_scene_features,
)


@dataclass(frozen=True)
class V4Parameters:
    plane_angle_degrees: float = 12.0
    plane_offset_distance: float = 0.18
    plane_color_distance: float = 80.0

    wall_base_weight: float = 0.40
    wall_plane_weight: float = 0.40
    wall_local_weight: float = 0.20

    other_base_weight: float = 0.60
    other_local_weight: float = 0.40

    boundary_entropy_weight: float = 0.35
    confidence_floor: float = 0.05
    confidence_ceiling: float = 0.99


class _DisjointSet:
    def __init__(self, count: int) -> None:
        self.parent = np.arange(count, dtype=np.int64)
        self.size = np.ones(count, dtype=np.int64)

    def find(self, item: int) -> int:
        root = int(item)
        while self.parent[root] != root:
            self.parent[root] = self.parent[self.parent[root]]
            root = int(self.parent[root])
        return root

    def union(self, first: int, second: int) -> None:
        root_a = self.find(first)
        root_b = self.find(second)
        if root_a == root_b:
            return
        if self.size[root_a] < self.size[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        self.size[root_a] += self.size[root_b]


def _canonical_horizontal_planes(
    features: V3SceneFeatures,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normals_xy = np.asarray(features.segment_normal[:, :2], dtype=np.float64)
    norms = np.linalg.norm(normals_xy, axis=1)
    valid = norms > 1e-8

    unit = np.zeros_like(normals_xy)
    unit[valid] = normals_xy[valid] / norms[valid, None]

    angles = np.zeros(features.segment_count, dtype=np.float64)
    angles[valid] = np.mod(
        np.arctan2(unit[valid, 1], unit[valid, 0]),
        np.pi,
    )

    canonical = np.column_stack([np.cos(angles), np.sin(angles)])
    offsets = np.sum(
        canonical * features.centroid[:, :2],
        axis=1,
    )
    return angles, offsets, valid


def _angle_difference(first: float, second: float) -> float:
    difference = abs(first - second)
    return min(difference, math.pi - difference)


def _weighted_rank(
    values: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    data = np.asarray(values, dtype=np.float64)
    mass = np.asarray(weights, dtype=np.float64)
    if len(data) == 0:
        return np.empty(0, dtype=np.float64)
    if len(data) == 1:
        return np.ones(1, dtype=np.float64)

    order = np.argsort(data, kind="mergesort")
    sorted_mass = np.maximum(mass[order], 1.0)
    cumulative = np.cumsum(sorted_mass)
    total = float(cumulative[-1])
    ranks_sorted = (cumulative - 0.5 * sorted_mass) / max(total, 1e-12)

    ranks = np.empty_like(ranks_sorted)
    ranks[order] = ranks_sorted
    return np.clip(ranks, 0.0, 1.0)


def _global_wall_plane_support(
    features: V3SceneFeatures,
    parameters: V4Parameters,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
    wall_indices = np.flatnonzero(features.base_labels == 1)
    segment_support = np.full(features.segment_count, 0.50, dtype=np.float64)
    plane_id = np.full(features.segment_count, -1, dtype=np.int64)
    if len(wall_indices) == 0:
        return segment_support, plane_id, []

    angles, offsets, valid_plane = _canonical_horizontal_planes(features)
    dsu = _DisjointSet(len(wall_indices))
    angle_limit = math.radians(parameters.plane_angle_degrees)

    for first_position in range(len(wall_indices)):
        first = int(wall_indices[first_position])
        if not valid_plane[first]:
            continue

        for second_position in range(first_position + 1, len(wall_indices)):
            second = int(wall_indices[second_position])
            if not valid_plane[second]:
                continue

            if _angle_difference(angles[first], angles[second]) > angle_limit:
                continue
            if abs(offsets[first] - offsets[second]) > parameters.plane_offset_distance:
                continue

            color_distance = float(
                np.linalg.norm(
                    features.mean_lab[first] - features.mean_lab[second]
                )
            )
            if color_distance > parameters.plane_color_distance:
                continue

            dsu.union(first_position, second_position)

    groups: dict[int, list[int]] = {}
    for position, segment_index in enumerate(wall_indices):
        root = dsu.find(position)
        groups.setdefault(root, []).append(int(segment_index))

    raw_scores: list[float] = []
    group_weights: list[float] = []
    diagnostics: list[dict[str, float]] = []

    for output_id, members in enumerate(groups.values()):
        indices = np.asarray(members, dtype=np.int64)
        point_total = int(features.point_count[indices].sum())
        z_min = float(features.segment_min_z[indices].min())
        z_max = float(features.segment_max_z[indices].max())
        z_span = z_max - z_min
        z_coverage = z_span / max(features.scene_height, 1e-6)

        valid_members = indices[valid_plane[indices]]
        if len(valid_members):
            doubled_cos = np.mean(np.cos(2.0 * angles[valid_members]))
            doubled_sin = np.mean(np.sin(2.0 * angles[valid_members]))
            mean_angle = 0.5 * math.atan2(doubled_sin, doubled_cos)
            if mean_angle < 0.0:
                mean_angle += math.pi
            tangent = np.asarray(
                [-math.sin(mean_angle), math.cos(mean_angle)],
                dtype=np.float64,
            )
            projections = features.centroid[indices, :2] @ tangent
            tangent_span = float(np.ptp(projections))
        else:
            tangent_span = 0.0

        boundary_distance = float(
            np.average(
                features.segment_boundary[indices],
                weights=features.point_count[indices],
            )
        )
        touch_floor = z_min <= features.floor_level + 0.25
        touch_ceiling = z_max >= features.ceiling_level - 0.25
        touch_score = 0.5 * (float(touch_floor) + float(touch_ceiling))

        height_score = float(np.clip(z_coverage / 0.75, 0.0, 1.0))
        width_score = float(np.clip(tangent_span / 1.50, 0.0, 1.0))
        size_score = float(
            np.clip(
                np.log1p(point_total) / np.log1p(2000.0),
                0.0,
                1.0,
            )
        )
        boundary_score = float(np.exp(-boundary_distance / 0.50))

        raw_score = (
            0.30 * height_score
            + 0.20 * width_score
            + 0.15 * size_score
            + 0.25 * touch_score
            + 0.10 * boundary_score
        )
        raw_scores.append(raw_score)
        group_weights.append(float(point_total))

        for segment_index in indices:
            plane_id[segment_index] = output_id

        diagnostics.append(
            {
                "plane_id": float(output_id),
                "segment_count": float(len(indices)),
                "point_count": float(point_total),
                "z_coverage": float(z_coverage),
                "tangent_span": float(tangent_span),
                "boundary_distance": float(boundary_distance),
                "touch_floor": float(touch_floor),
                "touch_ceiling": float(touch_ceiling),
                "raw_support": float(raw_score),
            }
        )

    ranks = _weighted_rank(
        np.asarray(raw_scores, dtype=np.float64),
        np.asarray(group_weights, dtype=np.float64),
    )
    for output_id, rank in enumerate(ranks):
        members = np.flatnonzero(plane_id == output_id)
        segment_support[members] = rank
        diagnostics[output_id]["scene_adaptive_rank"] = float(rank)

    return segment_support, plane_id, diagnostics


def _local_label_statistics(
    features: V3SceneFeatures,
) -> tuple[np.ndarray, np.ndarray]:
    class_count = 4
    votes = np.zeros(
        (features.segment_count, class_count),
        dtype=np.float64,
    )

    for first, second in zip(features.edge_u, features.edge_v):
        first = int(first)
        second = int(second)
        votes[first, features.base_labels[second]] += 1.0
        votes[second, features.base_labels[first]] += 1.0

    totals = votes.sum(axis=1)
    own_votes = votes[
        np.arange(features.segment_count),
        features.base_labels,
    ]
    consistency = np.divide(
        own_votes,
        totals,
        out=np.full(features.segment_count, 0.50, dtype=np.float64),
        where=totals > 0,
    )

    probabilities = np.divide(
        votes,
        totals[:, None],
        out=np.zeros_like(votes),
        where=totals[:, None] > 0,
    )
    safe = np.clip(probabilities, 1e-12, 1.0)
    entropy = -np.sum(probabilities * np.log(safe), axis=1) / np.log(class_count)
    entropy[totals == 0] = 0.50

    return np.clip(consistency, 0.0, 1.0), np.clip(entropy, 0.0, 1.0)


def refine_v4_confidence(
    features: V3SceneFeatures,
    parameters: V4Parameters,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    labels = features.base_labels.copy()
    base = np.asarray(features.base_confidence, dtype=np.float64)

    plane_support, plane_id, plane_diagnostics = (
        _global_wall_plane_support(features, parameters)
    )
    local_consistency, boundary_entropy = _local_label_statistics(features)

    confidence = (
        parameters.other_base_weight * base
        + parameters.other_local_weight * local_consistency
    )

    wall = labels == 1
    confidence[wall] = (
        parameters.wall_base_weight * base[wall]
        + parameters.wall_plane_weight * plane_support[wall]
        + parameters.wall_local_weight * local_consistency[wall]
    )

    confidence *= (
        1.0
        - parameters.boundary_entropy_weight * boundary_entropy
    )
    confidence = np.clip(
        confidence,
        parameters.confidence_floor,
        parameters.confidence_ceiling,
    )

    diagnostics: dict[str, Any] = {
        "wall_segment_count": int(np.sum(wall)),
        "wall_plane_count": int(
            len(np.unique(plane_id[wall])) if np.any(wall) else 0
        ),
        "mean_confidence": float(confidence.mean()),
        "mean_wall_confidence": (
            float(confidence[wall].mean()) if np.any(wall) else 0.0
        ),
        "mean_boundary_entropy": float(boundary_entropy.mean()),
        "plane_diagnostics": plane_diagnostics,
    }
    return labels, confidence, diagnostics


def generate_v4_pseudo_labels(
    points: np.ndarray,
    rgb: np.ndarray,
    seg_indices: np.ndarray,
    axis_alignment: np.ndarray | None,
    b2_parameters: V2Parameters,
    v4_parameters: V4Parameters | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    parameters = v4_parameters or V4Parameters()
    graph_parameters = V3Parameters(
        adjacency_k=5,
        adjacency_radius=0.08,
        wall_edge_normal_cos=0.80,
        wall_edge_plane_distance=0.12,
        wall_edge_color_distance=80.0,
    )
    features = prepare_v3_scene_features(
        points,
        rgb,
        seg_indices,
        axis_alignment,
        b2_parameters,
        graph_parameters,
    )
    segment_labels, segment_confidence, diagnostics = refine_v4_confidence(
        features,
        parameters,
    )
    return (
        segment_labels[features.inverse],
        segment_confidence[features.inverse].astype(np.float32),
        diagnostics,
    )
