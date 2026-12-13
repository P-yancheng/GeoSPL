"""Geometry-appearance component refinement for coarse ScanNet pseudo-labels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from utils.pseudo_label_v2 import (
    V2Parameters,
    _distance_to_convex_hull,
    _histogram_mode,
    _segment_median,
    _segment_min_max,
    apply_axis_alignment,
    estimate_normals,
)


@dataclass(frozen=True)
class V3Parameters:
    adjacency_k: int = 5
    adjacency_radius: float = 0.08
    wall_edge_normal_cos: float = 0.90
    wall_edge_plane_distance: float = 0.12
    wall_edge_color_distance: float = 30.0
    wall_component_keep_threshold: float = 0.60
    wall_recovery_support: float = 1.10  # > 1 disables recovery
    wall_recovery_min_neighbors: int = 2
    color_sigma: float = 25.0
    plane_sigma: float = 0.12


@dataclass
class V3SceneFeatures:
    inverse: np.ndarray
    segment_count: int
    point_count: np.ndarray
    centroid: np.ndarray
    mean_lab: np.ndarray
    segment_normal: np.ndarray
    segment_abs_normal_z: np.ndarray
    segment_curvature: np.ndarray
    segment_boundary: np.ndarray
    segment_min_z: np.ndarray
    segment_max_z: np.ndarray
    segment_z_span: np.ndarray
    base_labels: np.ndarray
    base_confidence: np.ndarray
    floor_level: float
    ceiling_level: float
    scene_height: float
    edge_u: np.ndarray
    edge_v: np.ndarray
    edge_normal_cos: np.ndarray
    edge_plane_distance: np.ndarray
    edge_color_distance: np.ndarray


def _segment_mean(values: np.ndarray, inverse: np.ndarray, count: int) -> np.ndarray:
    data = np.asarray(values, dtype=np.float64)
    counts = np.bincount(inverse, minlength=count).astype(np.float64)
    if data.ndim == 1:
        sums = np.bincount(inverse, weights=data, minlength=count)
        return sums / np.maximum(counts, 1.0)
    columns = [
        np.bincount(inverse, weights=data[:, index], minlength=count)
        / np.maximum(counts, 1.0)
        for index in range(data.shape[1])
    ]
    return np.column_stack(columns)


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    color = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    linear = np.where(
        color <= 0.04045,
        color / 12.92,
        ((color + 0.055) / 1.055) ** 2.4,
    )
    matrix = np.asarray(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = linear @ matrix.T
    normalized = xyz / np.asarray([0.95047, 1.0, 1.08883])
    delta = 6.0 / 29.0
    transformed = np.where(
        normalized > delta**3,
        np.cbrt(normalized),
        normalized / (3.0 * delta**2) + 4.0 / 29.0,
    )
    return np.column_stack(
        [
            116.0 * transformed[:, 1] - 16.0,
            500.0 * (transformed[:, 0] - transformed[:, 1]),
            200.0 * (transformed[:, 1] - transformed[:, 2]),
        ]
    )


def _segment_pca_normals(
    xyz: np.ndarray,
    inverse: np.ndarray,
    segment_count: int,
) -> np.ndarray:
    normals = np.zeros((segment_count, 3), dtype=np.float64)
    for segment_index in range(segment_count):
        points = xyz[inverse == segment_index]
        if len(points) < 3:
            normals[segment_index] = (0.0, 0.0, 1.0)
            continue
        centered = points - points.mean(axis=0, keepdims=True)
        covariance = centered.T @ centered / max(len(points) - 1, 1)
        _, eigenvectors = np.linalg.eigh(covariance)
        normal = eigenvectors[:, 0]
        if normal[2] < 0.0:
            normal = -normal
        normals[segment_index] = normal / max(np.linalg.norm(normal), 1e-12)
    return normals


def _build_segment_edges(
    xyz: np.ndarray,
    inverse: np.ndarray,
    segment_count: int,
    k: int,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    neighbor_count = max(2, min(int(k), len(xyz)))
    tree = cKDTree(xyz)
    try:
        distances, indices = tree.query(xyz, k=neighbor_count, workers=-1)
    except TypeError:
        distances, indices = tree.query(xyz, k=neighbor_count)

    if neighbor_count == 2:
        distances = distances.reshape(-1, 2)
        indices = indices.reshape(-1, 2)

    source = np.repeat(inverse, neighbor_count - 1)
    target = inverse[indices[:, 1:].reshape(-1)]
    edge_distance = distances[:, 1:].reshape(-1)
    valid = (source != target) & np.isfinite(edge_distance) & (edge_distance <= radius)
    if not np.any(valid):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    first = np.minimum(source[valid], target[valid]).astype(np.int64)
    second = np.maximum(source[valid], target[valid]).astype(np.int64)
    encoded = np.unique(first * segment_count + second)
    return encoded // segment_count, encoded % segment_count


def prepare_v3_scene_features(
    points: np.ndarray,
    rgb: np.ndarray,
    seg_indices: np.ndarray,
    axis_alignment: np.ndarray | None,
    b2_parameters: V2Parameters,
    graph_parameters: V3Parameters | None = None,
) -> V3SceneFeatures:
    graph = graph_parameters or V3Parameters()
    xyz = apply_axis_alignment(points, axis_alignment)
    colors = np.asarray(rgb, dtype=np.float64)
    segments = np.asarray(seg_indices, dtype=np.int64).reshape(-1)
    if len(xyz) != len(colors) or len(xyz) != len(segments):
        raise ValueError("XYZ, RGB, and segment arrays must have identical lengths")

    point_normals, curvature = estimate_normals(xyz, b2_parameters.normal_k)
    abs_normal_z = np.abs(point_normals[:, 2].astype(np.float64))
    z = xyz[:, 2]
    point_boundary = _distance_to_convex_hull(xyz[:, :2])

    floor_candidates = z[
        (abs_normal_z >= b2_parameters.floor_normal_min)
        & (z <= np.quantile(z, 0.25))
    ]
    floor_level = _histogram_mode(
        floor_candidates,
        b2_parameters.histogram_bin,
        float(np.quantile(z, 0.02)),
    )
    ceiling_candidates = z[
        (abs_normal_z >= b2_parameters.ceiling_normal_min)
        & (z >= np.quantile(z, 0.90))
    ]
    ceiling_level = _histogram_mode(
        ceiling_candidates,
        b2_parameters.histogram_bin,
        float(np.quantile(z, 0.98)),
    )

    _, inverse = np.unique(segments, return_inverse=True)
    segment_count = int(inverse.max()) + 1
    point_count = np.bincount(inverse, minlength=segment_count).astype(np.int64)

    centroid = _segment_mean(xyz, inverse, segment_count)
    mean_rgb = _segment_mean(colors, inverse, segment_count)
    mean_lab = _rgb_to_lab(mean_rgb)
    segment_abs_normal_z = _segment_median(abs_normal_z, inverse, segment_count)
    segment_curvature = _segment_median(curvature, inverse, segment_count)
    segment_boundary = _segment_median(point_boundary, inverse, segment_count)
    segment_z = _segment_median(z, inverse, segment_count)
    segment_min_z, segment_max_z = _segment_min_max(z, inverse, segment_count)
    segment_z_span = segment_max_z - segment_min_z
    segment_normal = _segment_pca_normals(xyz, inverse, segment_count)

    base_labels = np.full(segment_count, 3, dtype=np.int64)
    base_confidence = np.full(segment_count, 0.50, dtype=np.float64)

    floor_mask = (
        (segment_z <= floor_level + b2_parameters.floor_offset)
        & (segment_abs_normal_z >= b2_parameters.floor_normal_min)
    )
    ceiling_mask = (
        (~floor_mask)
        & (segment_z >= ceiling_level - b2_parameters.ceiling_offset)
        & (segment_abs_normal_z >= b2_parameters.ceiling_normal_min)
    )
    wall_mask = (
        (~floor_mask)
        & (~ceiling_mask)
        & (segment_abs_normal_z <= b2_parameters.wall_normal_max)
        & (
            (segment_boundary <= b2_parameters.wall_boundary_distance)
            | (segment_z_span >= b2_parameters.wall_vertical_span)
        )
    )
    base_labels[floor_mask] = 0
    base_labels[ceiling_mask] = 2
    base_labels[wall_mask] = 1

    floor_height_score = np.clip(
        1.0
        - np.abs(segment_z - floor_level)
        / max(b2_parameters.floor_offset, 1e-6),
        0.0,
        1.0,
    )
    floor_normal_score = np.clip(
        (segment_abs_normal_z - b2_parameters.floor_normal_min)
        / max(1.0 - b2_parameters.floor_normal_min, 1e-6),
        0.0,
        1.0,
    )
    base_confidence[floor_mask] = (
        0.55 * floor_height_score[floor_mask]
        + 0.45 * floor_normal_score[floor_mask]
    )

    ceiling_height_score = np.clip(
        1.0
        - np.abs(segment_z - ceiling_level)
        / max(b2_parameters.ceiling_offset, 1e-6),
        0.0,
        1.0,
    )
    ceiling_normal_score = np.clip(
        (segment_abs_normal_z - b2_parameters.ceiling_normal_min)
        / max(1.0 - b2_parameters.ceiling_normal_min, 1e-6),
        0.0,
        1.0,
    )
    base_confidence[ceiling_mask] = (
        0.55 * ceiling_height_score[ceiling_mask]
        + 0.45 * ceiling_normal_score[ceiling_mask]
    )

    wall_vertical_score = np.clip(
        1.0
        - segment_abs_normal_z / max(b2_parameters.wall_normal_max, 1e-6),
        0.0,
        1.0,
    )
    wall_boundary_score = np.clip(
        1.0
        - segment_boundary / max(b2_parameters.wall_boundary_distance, 1e-6),
        0.0,
        1.0,
    )
    wall_span_score = np.clip(
        segment_z_span / max(b2_parameters.wall_vertical_span, 1e-6),
        0.0,
        1.0,
    )
    base_confidence[wall_mask] = (
        0.45 * wall_vertical_score[wall_mask]
        + 0.30 * wall_boundary_score[wall_mask]
        + 0.25 * wall_span_score[wall_mask]
    )

    object_mask = base_labels == 3
    object_planarity_penalty = np.maximum(floor_normal_score, ceiling_normal_score)
    base_confidence[object_mask] = np.clip(
        0.65
        + 0.20 * segment_curvature[object_mask]
        - 0.15 * object_planarity_penalty[object_mask],
        0.25,
        0.90,
    )

    edge_u, edge_v = _build_segment_edges(
        xyz,
        inverse,
        segment_count,
        graph.adjacency_k,
        graph.adjacency_radius,
    )
    if len(edge_u):
        delta = centroid[edge_v] - centroid[edge_u]
        edge_normal_cos = np.abs(
            np.sum(segment_normal[edge_u] * segment_normal[edge_v], axis=1)
        )
        plane_u = np.abs(np.sum(delta * segment_normal[edge_u], axis=1))
        plane_v = np.abs(np.sum(delta * segment_normal[edge_v], axis=1))
        edge_plane_distance = np.maximum(plane_u, plane_v)
        edge_color_distance = np.linalg.norm(
            mean_lab[edge_u] - mean_lab[edge_v], axis=1
        )
    else:
        edge_normal_cos = np.empty(0, dtype=np.float64)
        edge_plane_distance = np.empty(0, dtype=np.float64)
        edge_color_distance = np.empty(0, dtype=np.float64)

    return V3SceneFeatures(
        inverse=inverse,
        segment_count=segment_count,
        point_count=point_count,
        centroid=centroid,
        mean_lab=mean_lab,
        segment_normal=segment_normal,
        segment_abs_normal_z=segment_abs_normal_z,
        segment_curvature=segment_curvature,
        segment_boundary=segment_boundary,
        segment_min_z=segment_min_z,
        segment_max_z=segment_max_z,
        segment_z_span=segment_z_span,
        base_labels=base_labels,
        base_confidence=np.clip(base_confidence, 0.0, 1.0),
        floor_level=float(floor_level),
        ceiling_level=float(ceiling_level),
        scene_height=float(np.ptp(z)),
        edge_u=edge_u,
        edge_v=edge_v,
        edge_normal_cos=edge_normal_cos,
        edge_plane_distance=edge_plane_distance,
        edge_color_distance=edge_color_distance,
    )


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


def _wall_component_reliability(
    features: V3SceneFeatures,
    parameters: V3Parameters,
) -> tuple[np.ndarray, np.ndarray]:
    wall = features.base_labels == 1
    compatible = (
        wall[features.edge_u]
        & wall[features.edge_v]
        & (features.edge_normal_cos >= parameters.wall_edge_normal_cos)
        & (features.edge_plane_distance <= parameters.wall_edge_plane_distance)
        & (features.edge_color_distance <= parameters.wall_edge_color_distance)
    )

    dsu = _DisjointSet(features.segment_count)
    for first, second in zip(
        features.edge_u[compatible], features.edge_v[compatible]
    ):
        dsu.union(int(first), int(second))

    components: dict[int, list[int]] = {}
    for segment_index in np.flatnonzero(wall):
        components.setdefault(dsu.find(int(segment_index)), []).append(int(segment_index))

    reliability = np.zeros(features.segment_count, dtype=np.float64)
    component_id = np.full(features.segment_count, -1, dtype=np.int64)
    for output_id, members in enumerate(components.values()):
        indices = np.asarray(members, dtype=np.int64)
        point_total = int(features.point_count[indices].sum())
        z_min = float(features.segment_min_z[indices].min())
        z_max = float(features.segment_max_z[indices].max())
        z_span = z_max - z_min
        x_span = float(np.ptp(features.centroid[indices, 0])) if len(indices) > 1 else 0.0
        y_span = float(np.ptp(features.centroid[indices, 1])) if len(indices) > 1 else 0.0
        horizontal_span = max(x_span, y_span)
        boundary_min = float(features.segment_boundary[indices].min())
        touch_floor = z_min <= features.floor_level + 0.25
        touch_ceiling = z_max >= features.ceiling_level - 0.25
        touch_score = 0.5 * (float(touch_floor) + float(touch_ceiling))

        height_score = np.clip(
            z_span / max(0.70 * features.scene_height, 1e-6), 0.0, 1.0
        )
        width_score = np.clip(horizontal_span / 1.0, 0.0, 1.0)
        size_score = np.clip(
            np.log1p(point_total) / np.log1p(1500.0), 0.0, 1.0
        )
        boundary_score = float(np.exp(-boundary_min / 0.40))
        score = (
            0.25 * height_score
            + 0.20 * width_score
            + 0.15 * size_score
            + 0.20 * boundary_score
            + 0.20 * touch_score
        )
        reliability[indices] = score
        component_id[indices] = output_id

    return reliability, component_id


def refine_v3_segments(
    features: V3SceneFeatures,
    parameters: V3Parameters,
    b2_parameters: V2Parameters,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    labels = features.base_labels.copy()
    confidence = features.base_confidence.copy()
    reliability, component_id = _wall_component_reliability(features, parameters)

    initial_wall = labels == 1
    pruned = initial_wall & (
        reliability < parameters.wall_component_keep_threshold
    )
    labels[pruned] = 3
    confidence[pruned] = np.maximum(
        confidence[pruned],
        np.clip(1.0 - reliability[pruned], 0.50, 0.90),
    )

    recovered = np.zeros(features.segment_count, dtype=bool)
    if parameters.wall_recovery_support <= 1.0 and len(features.edge_u):
        compatible = (
            (features.edge_normal_cos >= parameters.wall_edge_normal_cos)
            & (features.edge_plane_distance <= parameters.wall_edge_plane_distance)
            & (features.edge_color_distance <= parameters.wall_edge_color_distance)
        )
        edge_u = features.edge_u[compatible]
        edge_v = features.edge_v[compatible]
        color_distance = features.edge_color_distance[compatible]
        plane_distance = features.edge_plane_distance[compatible]
        normal_cos = features.edge_normal_cos[compatible]
        weights = (
            np.exp(-(color_distance / max(parameters.color_sigma, 1e-6)) ** 2)
            * np.exp(-(plane_distance / max(parameters.plane_sigma, 1e-6)) ** 2)
            * normal_cos
        )

        wall_weight = np.zeros(features.segment_count, dtype=np.float64)
        total_weight = np.zeros(features.segment_count, dtype=np.float64)
        wall_neighbors = np.zeros(features.segment_count, dtype=np.int64)
        for first, second, weight in zip(edge_u, edge_v, weights):
            first = int(first)
            second = int(second)
            total_weight[first] += weight
            total_weight[second] += weight
            if labels[second] == 1:
                wall_weight[first] += weight * confidence[second]
                wall_neighbors[first] += 1
            if labels[first] == 1:
                wall_weight[second] += weight * confidence[first]
                wall_neighbors[second] += 1

        support = wall_weight / np.maximum(total_weight, 1e-12)
        structural = (
            (features.segment_abs_normal_z <= b2_parameters.wall_normal_max + 0.05)
            & (
                (features.segment_boundary <= b2_parameters.wall_boundary_distance + 0.15)
                | (features.segment_z_span >= 0.50)
            )
        )
        recovered = (
            (labels == 3)
            & structural
            & (support >= parameters.wall_recovery_support)
            & (wall_neighbors >= parameters.wall_recovery_min_neighbors)
        )
        labels[recovered] = 1
        confidence[recovered] = np.clip(support[recovered], 0.50, 0.95)

    diagnostics: dict[str, Any] = {
        "initial_wall_segments": int(initial_wall.sum()),
        "pruned_wall_segments": int(pruned.sum()),
        "recovered_wall_segments": int(recovered.sum()),
        "mean_wall_component_reliability": (
            float(reliability[initial_wall].mean()) if np.any(initial_wall) else 0.0
        ),
        "wall_component_count": int(
            len(np.unique(component_id[initial_wall])) if np.any(initial_wall) else 0
        ),
    }
    return labels, np.clip(confidence, 0.0, 1.0), diagnostics


def generate_v3_pseudo_labels(
    points: np.ndarray,
    rgb: np.ndarray,
    seg_indices: np.ndarray,
    axis_alignment: np.ndarray | None,
    b2_parameters: V2Parameters,
    v3_parameters: V3Parameters,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    features = prepare_v3_scene_features(
        points,
        rgb,
        seg_indices,
        axis_alignment,
        b2_parameters,
        v3_parameters,
    )
    segment_labels, segment_confidence, diagnostics = refine_v3_segments(
        features,
        v3_parameters,
        b2_parameters,
    )
    return (
        segment_labels[features.inverse],
        segment_confidence[features.inverse].astype(np.float32),
        diagnostics,
    )
