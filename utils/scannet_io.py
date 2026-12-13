"""ScanNet v2 low-resolution mesh and semantic-label readers.

This module reads the vertex block of ScanNet PLY files directly, including the
`label` property in *_vh_clean_2.labels.ply. It does not depend on Open3D or
plyfile, so it is suitable for CPU-only experiment machines.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Tuple

import numpy as np


_PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}


@dataclass(frozen=True)
class SceneData:
    xyz: np.ndarray
    rgb: np.ndarray
    raw_labels: np.ndarray | None
    axis_alignment: np.ndarray | None


def _parse_ply_header(path: Path) -> Tuple[int, np.dtype, int, str]:
    """Return vertex_count, vertex_dtype, header_size and format."""
    properties: List[Tuple[str, str]] = []
    vertex_count: int | None = None
    current_element: str | None = None

    with path.open("rb") as stream:
        first = stream.readline()
        if first.strip() != b"ply":
            raise ValueError(f"Not a PLY file: {path}")

        ply_format = ""
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"Unexpected end of PLY header: {path}")
            text = line.decode("ascii", errors="strict").strip()

            if text.startswith("format "):
                ply_format = text.split()[1]
            elif text.startswith("element "):
                parts = text.split()
                current_element = parts[1]
                if current_element == "vertex":
                    vertex_count = int(parts[2])
            elif text.startswith("property ") and current_element == "vertex":
                parts = text.split()
                if parts[1] == "list":
                    raise ValueError("List properties are not expected in the vertex block")
                ply_type, name = parts[1], parts[2]
                if ply_type not in _PLY_TYPES:
                    raise ValueError(f"Unsupported PLY type {ply_type!r} in {path}")
                properties.append((name, _PLY_TYPES[ply_type]))
            elif text == "end_header":
                header_size = stream.tell()
                break

    if vertex_count is None:
        raise ValueError(f"No vertex element found in {path}")
    if not properties:
        raise ValueError(f"No vertex properties found in {path}")

    dtype = np.dtype(properties)
    return vertex_count, dtype, header_size, ply_format


def read_ply_vertices(path: str | Path) -> np.ndarray:
    """Read only the vertex block from a ScanNet PLY file."""
    ply_path = Path(path)
    vertex_count, dtype, header_size, ply_format = _parse_ply_header(ply_path)
    if ply_format != "binary_little_endian":
        raise ValueError(
            f"This experiment reader expects binary_little_endian PLY, got {ply_format!r}: {ply_path}"
        )

    with ply_path.open("rb") as stream:
        stream.seek(header_size)
        vertices = np.fromfile(stream, dtype=dtype, count=vertex_count)

    if len(vertices) != vertex_count:
        raise ValueError(
            f"Vertex block is incomplete in {ply_path}: expected {vertex_count}, got {len(vertices)}"
        )
    return vertices


def read_axis_alignment(metadata_path: str | Path) -> np.ndarray | None:
    """Read the 4x4 axisAlignment matrix from sceneXXXX_XX.txt."""
    path = Path(metadata_path)
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore")
    match = re.search(r"^axisAlignment\s*=\s*(.+)$", text, flags=re.MULTILINE)
    if match is None:
        return None
    values = np.fromstring(match.group(1), sep=" ", dtype=np.float64)
    if values.size != 16:
        raise ValueError(f"axisAlignment must contain 16 values: {path}")
    return values.reshape(4, 4)


def load_scannet_scene(scene_dir: str | Path, scene_id: str | None = None) -> SceneData:
    """Load XYZ/RGB and optional semantic labels for one ScanNet scene."""
    scene_path = Path(scene_dir)
    scene_name = scene_id or scene_path.name

    mesh_path = scene_path / f"{scene_name}_vh_clean_2.ply"
    label_path = scene_path / f"{scene_name}_vh_clean_2.labels.ply"
    metadata_path = scene_path / f"{scene_name}.txt"

    if not mesh_path.exists():
        raise FileNotFoundError(f"Missing point-cloud mesh: {mesh_path}")

    mesh_vertices = read_ply_vertices(mesh_path)
    required = {"x", "y", "z", "red", "green", "blue"}
    if not required.issubset(mesh_vertices.dtype.names or ()):
        raise ValueError(f"PLY is missing XYZ/RGB properties: {mesh_path}")

    xyz = np.column_stack(
        [mesh_vertices["x"], mesh_vertices["y"], mesh_vertices["z"]]
    ).astype(np.float32, copy=False)
    rgb = np.column_stack(
        [mesh_vertices["red"], mesh_vertices["green"], mesh_vertices["blue"]]
    ).astype(np.float32) / 255.0

    raw_labels: np.ndarray | None = None
    if label_path.exists():
        label_vertices = read_ply_vertices(label_path)
        if "label" not in (label_vertices.dtype.names or ()):
            raise ValueError(f"PLY has no `label` vertex property: {label_path}")
        if len(label_vertices) != len(mesh_vertices):
            raise ValueError(
                f"Mesh/label vertex mismatch: {len(mesh_vertices)} vs {len(label_vertices)}"
            )

        label_xyz = np.column_stack(
            [label_vertices["x"], label_vertices["y"], label_vertices["z"]]
        ).astype(np.float32, copy=False)
        max_error = float(np.max(np.abs(label_xyz - xyz)))
        if max_error > 1e-5:
            raise ValueError(
                f"Mesh and label vertices are not aligned; maximum coordinate error={max_error:.6g}"
            )
        raw_labels = label_vertices["label"].astype(np.int32, copy=False)

    return SceneData(
        xyz=xyz,
        rgb=rgb,
        raw_labels=raw_labels,
        axis_alignment=read_axis_alignment(metadata_path),
    )
