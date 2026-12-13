"""Pure-PyTorch PointNet++ building blocks.

The implementation follows the standard PointNet++ single-scale grouping
pipeline and avoids custom CUDA extensions. It is intentionally portable across
the user's Windows CPU environment and a later Linux CUDA environment.
"""
from __future__ import annotations

from typing import Iterable

import torch
from torch import nn


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Pairwise squared Euclidean distances.

    Args:
        src: (B, N, C)
        dst: (B, M, C)
    Returns:
        (B, N, M)
    """
    return (
        torch.sum(src * src, dim=-1, keepdim=True)
        - 2.0 * torch.matmul(src, dst.transpose(1, 2))
        + torch.sum(dst * dst, dim=-1).unsqueeze(1)
    ).clamp_min_(0.0)


def index_points(points: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather points with arbitrary batched index shape."""
    batch_size = points.shape[0]
    view_shape = [batch_size] + [1] * (indices.ndim - 1)
    repeat_shape = [1] + list(indices.shape[1:])
    batch_indices = torch.arange(
        batch_size,
        dtype=torch.long,
        device=points.device,
    ).view(view_shape).repeat(repeat_shape)
    return points[batch_indices, indices]


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Iterative farthest-point sampling.

    This implementation is extension-free. It is slow on CPU for large point
    sets but executes efficiently enough on CUDA for the planned experiments.
    """
    batch_size, point_count, _ = xyz.shape
    npoint = min(int(npoint), point_count)
    centroids = torch.zeros(
        batch_size,
        npoint,
        dtype=torch.long,
        device=xyz.device,
    )
    distance = torch.full(
        (batch_size, point_count),
        1e10,
        dtype=xyz.dtype,
        device=xyz.device,
    )
    farthest = torch.randint(
        0,
        point_count,
        (batch_size,),
        dtype=torch.long,
        device=xyz.device,
    )
    batch_indices = torch.arange(batch_size, device=xyz.device)

    for index in range(npoint):
        centroids[:, index] = farthest
        centroid = xyz[batch_indices, farthest].unsqueeze(1)
        current_distance = torch.sum((xyz - centroid) ** 2, dim=-1)
        distance = torch.minimum(distance, current_distance)
        farthest = torch.max(distance, dim=-1).indices
    return centroids


def query_ball_point(
    radius: float,
    nsample: int,
    xyz: torch.Tensor,
    new_xyz: torch.Tensor,
) -> torch.Tensor:
    """Find up to ``nsample`` neighbors within ``radius`` for each centroid."""
    batch_size, point_count, _ = xyz.shape
    centroid_count = new_xyz.shape[1]
    nsample = min(int(nsample), point_count)

    distances = square_distance(new_xyz, xyz)
    indices = torch.arange(
        point_count,
        dtype=torch.long,
        device=xyz.device,
    ).view(1, 1, point_count).expand(batch_size, centroid_count, point_count)
    indices = indices.masked_fill(distances > radius * radius, point_count)
    indices = indices.sort(dim=-1).values[:, :, :nsample]

    first = indices[:, :, :1].expand(-1, -1, nsample)
    no_neighbor = first == point_count
    if torch.any(no_neighbor):
        nearest = distances.argmin(dim=-1, keepdim=True).expand(-1, -1, nsample)
        first = torch.where(no_neighbor, nearest, first)
    indices = torch.where(indices == point_count, first, indices)
    return indices


def sample_and_group(
    npoint: int,
    radius: float,
    nsample: int,
    xyz: torch.Tensor,
    points: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    sampled_indices = farthest_point_sample(xyz, npoint)
    new_xyz = index_points(xyz, sampled_indices)
    group_indices = query_ball_point(radius, nsample, xyz, new_xyz)
    grouped_xyz = index_points(xyz, group_indices)
    grouped_xyz_normalized = grouped_xyz - new_xyz.unsqueeze(2)

    if points is None:
        grouped = grouped_xyz_normalized
    else:
        grouped_points = index_points(points, group_indices)
        grouped = torch.cat([grouped_xyz_normalized, grouped_points], dim=-1)
    return new_xyz, grouped


def sample_and_group_all(
    xyz: torch.Tensor,
    points: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, point_count, _ = xyz.shape
    new_xyz = torch.zeros(
        batch_size,
        1,
        3,
        dtype=xyz.dtype,
        device=xyz.device,
    )
    grouped_xyz = xyz.view(batch_size, 1, point_count, 3)
    if points is None:
        grouped = grouped_xyz
    else:
        grouped = torch.cat(
            [grouped_xyz, points.view(batch_size, 1, point_count, -1)],
            dim=-1,
        )
    return new_xyz, grouped


class PointNetSetAbstraction(nn.Module):
    """PointNet++ set-abstraction layer with single-scale grouping."""

    def __init__(
        self,
        npoint: int | None,
        radius: float | None,
        nsample: int | None,
        in_channel: int,
        mlp: Iterable[int],
        group_all: bool = False,
    ) -> None:
        super().__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.group_all = group_all

        channels = [in_channel, *list(mlp)]
        self.convolutions = nn.ModuleList(
            nn.Conv2d(channels[index], channels[index + 1], 1)
            for index in range(len(channels) - 1)
        )
        self.normalizations = nn.ModuleList(
            nn.BatchNorm2d(channels[index + 1])
            for index in range(len(channels) - 1)
        )

    def forward(
        self,
        xyz: torch.Tensor,
        points: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # xyz: (B, 3, N), points: (B, D, N)
        xyz_transposed = xyz.transpose(1, 2).contiguous()
        points_transposed = (
            None
            if points is None
            else points.transpose(1, 2).contiguous()
        )

        if self.group_all:
            new_xyz, grouped = sample_and_group_all(
                xyz_transposed,
                points_transposed,
            )
        else:
            if self.npoint is None or self.radius is None or self.nsample is None:
                raise ValueError("npoint/radius/nsample are required when group_all=False")
            new_xyz, grouped = sample_and_group(
                self.npoint,
                self.radius,
                self.nsample,
                xyz_transposed,
                points_transposed,
            )

        # (B, S, K, C) -> (B, C, K, S)
        grouped = grouped.permute(0, 3, 2, 1).contiguous()
        for convolution, normalization in zip(
            self.convolutions,
            self.normalizations,
        ):
            grouped = torch.relu(normalization(convolution(grouped)))

        new_points = torch.max(grouped, dim=2).values
        return new_xyz.transpose(1, 2).contiguous(), new_points


class PointNetFeaturePropagation(nn.Module):
    """PointNet++ inverse-distance feature-propagation layer."""

    def __init__(self, in_channel: int, mlp: Iterable[int]) -> None:
        super().__init__()
        channels = [in_channel, *list(mlp)]
        self.convolutions = nn.ModuleList(
            nn.Conv1d(channels[index], channels[index + 1], 1)
            for index in range(len(channels) - 1)
        )
        self.normalizations = nn.ModuleList(
            nn.BatchNorm1d(channels[index + 1])
            for index in range(len(channels) - 1)
        )

    def forward(
        self,
        xyz_dense: torch.Tensor,
        xyz_sparse: torch.Tensor,
        points_dense: torch.Tensor | None,
        points_sparse: torch.Tensor,
    ) -> torch.Tensor:
        # Coordinates to (B, N, 3)
        dense = xyz_dense.transpose(1, 2).contiguous()
        sparse = xyz_sparse.transpose(1, 2).contiguous()
        sparse_features = points_sparse.transpose(1, 2).contiguous()

        batch_size, dense_count, _ = dense.shape
        sparse_count = sparse.shape[1]
        if sparse_count == 1:
            interpolated = sparse_features.repeat(1, dense_count, 1)
        else:
            distances = square_distance(dense, sparse)
            neighbor_count = min(3, sparse_count)
            distances, indices = distances.sort(dim=-1)
            distances = distances[:, :, :neighbor_count]
            indices = indices[:, :, :neighbor_count]
            reciprocal = 1.0 / (distances + 1e-8)
            weights = reciprocal / reciprocal.sum(dim=-1, keepdim=True)
            interpolated = torch.sum(
                index_points(sparse_features, indices) * weights.unsqueeze(-1),
                dim=2,
            )

        if points_dense is not None:
            dense_features = points_dense.transpose(1, 2).contiguous()
            merged = torch.cat([dense_features, interpolated], dim=-1)
        else:
            merged = interpolated

        output = merged.transpose(1, 2).contiguous()
        for convolution, normalization in zip(
            self.convolutions,
            self.normalizations,
        ):
            output = torch.relu(normalization(convolution(output)))
        return output
