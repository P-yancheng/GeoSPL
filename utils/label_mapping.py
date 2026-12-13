"""Label definitions for the four-class SCI experiment."""
from __future__ import annotations

import numpy as np

IGNORE_INDEX = -1
NUM_CLASSES = 4

CLASS_NAMES = ("floor", "wall", "ceiling", "object")
CLASS_NAMES_ZH = ("\u5730\u677f", "\u5899\u58c1", "\u5929\u82b1\u677f", "\u5ba4\u5185\u7269\u4f53")

# RGB values used only for figures; values are in [0, 1].
CLASS_COLORS = np.asarray(
    [
        [0.55, 0.32, 0.16],  # floor
        [0.35, 0.55, 0.85],  # wall
        [0.72, 0.72, 0.72],  # ceiling
        [0.80, 0.48, 0.22],  # object
    ],
    dtype=np.float32,
)


def map_nyu40_to_four(raw_labels: np.ndarray) -> np.ndarray:
    """Map NYU40 labels to floor/wall/ceiling/object.

    NYU40 label 0 (unannotated) is ignored. Labels 3..40, except ceiling (22),
    are grouped as the coarse `object` category. This broader category is more
    correct than calling every residual point `furniture`.
    """
    raw = np.asarray(raw_labels, dtype=np.int32)
    mapped = np.full(raw.shape, IGNORE_INDEX, dtype=np.int64)
    mapped[raw == 2] = 0
    mapped[raw == 1] = 1
    mapped[raw == 22] = 2
    object_mask = (raw >= 3) & (raw <= 40) & (raw != 22)
    mapped[object_mask] = 3
    return mapped
