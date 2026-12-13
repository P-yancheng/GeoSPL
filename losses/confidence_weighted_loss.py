"""Confidence-weighted point-wise segmentation loss."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConfidenceWeightedCrossEntropy(nn.Module):
    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        ignore_index: int = -100,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__()
        if class_weights is not None:
            self.register_buffer(
                "class_weights",
                class_weights.to(dtype=torch.float32),
            )
        else:
            self.class_weights = None
        self.ignore_index = int(ignore_index)
        self.epsilon = float(epsilon)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        point_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if logits.ndim != 3:
            raise ValueError(f"logits must be (B, C, N), got {logits.shape}")
        if targets.shape != (logits.shape[0], logits.shape[2]):
            raise ValueError(
                f"target shape {targets.shape} is incompatible with {logits.shape}"
            )

        point_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        valid = targets != self.ignore_index

        if point_weights is None:
            effective_weights = valid.to(dtype=point_loss.dtype)
        else:
            if point_weights.shape != targets.shape:
                raise ValueError(
                    "point_weights must have the same (B, N) shape as targets"
                )
            effective_weights = (
                point_weights.to(dtype=point_loss.dtype)
                * valid.to(dtype=point_loss.dtype)
            )

        denominator = effective_weights.sum().clamp_min(self.epsilon)
        return (point_loss * effective_weights).sum() / denominator
