"""Boundary conditions and a tiny geometry-only binary PLY end-to-end test."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from tools.predict_scene import predict
from utils import pseudo_label_v2 as geo
from scannetpp.evaluate_scannetpp import segment_median


class GeometryTests(unittest.TestCase):
    def test_finite_candidate_gate_and_range(self):
        nine = np.linspace(1.0, 1.1, 9)
        self.assertEqual(geo._histogram_mode(np.r_[nine, np.nan, np.inf], .02, -1), -1)
        self.assertEqual(geo._histogram_mode(np.ones(120), .02, -1), -1)
        self.assertEqual(geo._histogram_mode(np.linspace(1, 1+1e-9, 30), .02, -1), -1)
        # Exactly ten valid values, split equally into two nonadjacent bins.
        self.assertAlmostEqual(geo._histogram_mode(np.repeat([1., 1.05], 5), .02, -1), 1.01)

    def test_degenerate_hull(self):
        for points in ([[0, 0], [0, 1]], [[0, 0], [0, 1], [0, 2], [0, 3]]):
            self.assertTrue(np.all(np.isinf(geo._distance_to_convex_hull(np.array(points)))))
        with self.assertRaises(ValueError):
            geo.generate_v2_pseudo_labels(np.ones((5, 3)), np.zeros(4))
        with self.assertRaises(ValueError):
            geo.estimate_normals(np.zeros((3, 3)))

    def test_grouped_median(self):
        values = np.array([8, 3, -5, 2, 2, 6, 12], dtype=float)
        inv = np.array([0, 2, 1, 0, 1, 2, 1])
        np.testing.assert_allclose(segment_median(values, inv, 3), [5, 2, 4.5])

    def test_two_planes_without_colors_or_annotations(self):
        # Two exactly horizontal planes: each histogram has many candidates
        # but no spread. The scene quantiles must still recover both levels.
        xyz = np.array([[x/10, y/10, z] for z in (0., 3.) for x in range(6)
                        for y in range(6)], dtype="<f4")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            sid = folder.name
            header = ("ply\nformat binary_little_endian 1.0\nelement vertex 72\n"
                      "property float x\nproperty float y\nproperty float z\nend_header\n")
            (folder / f"{sid}_vh_clean_2.ply").write_bytes(header.encode() + xyz.tobytes())
            (folder / f"{sid}_vh_clean_2.0.010000.segs.json").write_text(
                json.dumps({"segIndices": [19]*36 + [2]*36}))
            with self.assertRaisesRegex(ValueError, "axisAlignment"):
                predict(folder)
            (folder / f"{sid}.txt").write_text("axisAlignment = 1 0 0 0 0 1 0 0 0 0 1 2 0 0 0 1\n")
            labels, confidence, d = predict(folder)
            np.testing.assert_array_equal(labels, [0]*36 + [2]*36)
            self.assertEqual((d["floor_level"], d["ceiling_level"]), (2., 5.))
            self.assertTrue(np.isfinite(confidence).all())
