"""Standard PointNet++ SSG semantic-segmentation backbone."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from models.pointnet2_modules import (
    PointNetFeaturePropagation,
    PointNetSetAbstraction,
)


@dataclass(frozen=True)
class PointNet2Architecture:
    sa1_npoint: int
    sa2_npoint: int
    sa3_npoint: int
    sa1_nsample: int
    sa2_nsample: int
    sa3_nsample: int


STANDARD_ARCHITECTURE = PointNet2Architecture(
    sa1_npoint=1024,
    sa2_npoint=256,
    sa3_npoint=64,
    sa1_nsample=32,
    sa2_nsample=32,
    sa3_nsample=32,
)

SMOKE_ARCHITECTURE = PointNet2Architecture(
    sa1_npoint=128,
    sa2_npoint=32,
    sa3_npoint=8,
    sa1_nsample=16,
    sa2_nsample=16,
    sa3_nsample=8,
)


class PointNet2SemSeg(nn.Module):
    """PointNet++ SSG for four-class indoor point-cloud segmentation.

    Input tensor shape: ``(B, N, 6)`` with XYZ in meters and RGB normalized to
    roughly ``[-0.5, 0.5]``. XYZ drives grouping and RGB is the initial point
    feature.
    """

    def __init__(
        self,
        num_classes: int = 4,
        smoke_model: bool = False,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        architecture = (
            SMOKE_ARCHITECTURE if smoke_model else STANDARD_ARCHITECTURE
        )

        self.sa1 = PointNetSetAbstraction(
            architecture.sa1_npoint,
            radius=0.10,
            nsample=architecture.sa1_nsample,
            in_channel=3 + 3,
            mlp=[32, 32, 64],
        )
        self.sa2 = PointNetSetAbstraction(
            architecture.sa2_npoint,
            radius=0.20,
            nsample=architecture.sa2_nsample,
            in_channel=64 + 3,
            mlp=[64, 64, 128],
        )
        self.sa3 = PointNetSetAbstraction(
            architecture.sa3_npoint,
            radius=0.40,
            nsample=architecture.sa3_nsample,
            in_channel=128 + 3,
            mlp=[128, 128, 256],
        )
        self.sa4 = PointNetSetAbstraction(
            npoint=None,
            radius=None,
            nsample=None,
            in_channel=256 + 3,
            mlp=[256, 512, 1024],
            group_all=True,
        )

        self.fp4 = PointNetFeaturePropagation(1024 + 256, [256, 256])
        self.fp3 = PointNetFeaturePropagation(256 + 128, [256, 256])
        self.fp2 = PointNetFeaturePropagation(256 + 64, [256, 128])
        # Dense skip features are XYZ + RGB (6 channels).
        self.fp1 = PointNetFeaturePropagation(128 + 6, [128, 128, 128])

        self.classifier = nn.Sequential(
            nn.Conv1d(128, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Conv1d(128, num_classes, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[-1] != 6:
            raise ValueError(
                f"PointNet2SemSeg expects (B, N, 6), got {tuple(inputs.shape)}"
            )

        xyz0 = inputs[:, :, :3].transpose(1, 2).contiguous()
        rgb0 = inputs[:, :, 3:6].transpose(1, 2).contiguous()
        dense_skip = inputs.transpose(1, 2).contiguous()

        xyz1, points1 = self.sa1(xyz0, rgb0)
        xyz2, points2 = self.sa2(xyz1, points1)
        xyz3, points3 = self.sa3(xyz2, points2)
        xyz4, points4 = self.sa4(xyz3, points3)

        points3 = self.fp4(xyz3, xyz4, points3, points4)
        points2 = self.fp3(xyz2, xyz3, points2, points3)
        points1 = self.fp2(xyz1, xyz2, points1, points2)
        points0 = self.fp1(xyz0, xyz1, dense_skip, points1)
        return self.classifier(points0)


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
