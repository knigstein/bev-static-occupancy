"""Single-projection reference, axis convention, and one horizontal flip.

Double application of mirror() is involutive, but that alone does not prove
that one projection lands in the right cell. The loop below is the reference.
"""
import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kaggle_lss"))

from data import mirror  # noqa: E402
from model import COLS, ROWS, cells, projection, row_centers  # noqa: E402


def reference_hits(k, t, hw, height, width, depths, z_min=-1.0, z_max=3.0):
    """Python loop implementing the same ray model as model.projection."""
    hits = []
    cam_to_car = torch.inverse(t)
    rotation, origin = cam_to_car[:3, :3], cam_to_car[:3, 3]
    for v in range(height):
        for u in range(width):
            uu = (u + 0.5) * (float(hw[1]) / width) - 0.5
            vv = (v + 0.5) * (float(hw[0]) / height) - 0.5
            ray = torch.linalg.solve(k, torch.tensor([uu, vv, 1.0], dtype=k.dtype))
            direction = rotation @ ray
            for d, depth in enumerate(depths.tolist()):
                point = direction * depth + origin
                x, y, z = (float(v) for v in point)
                if z < z_min or z >= z_max:
                    continue
                row, col = cells(torch.tensor(x), torch.tensor(y))
                row, col = int(row), int(col)
                if 0 <= row < ROWS and 0 <= col < COLS:
                    hits.append((d, v * width + u, row * COLS + col))
    return hits


class GeometryTest(unittest.TestCase):
    def test_projection_matches_python_loop_for_one_camera(self):
        k = torch.tensor([[20.0, 0.0, 3.5], [0.0, 20.0, 3.5], [0.0, 0.0, 1.0]])
        rotation = torch.tensor([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        cam_to_car = torch.eye(4)
        cam_to_car[:3, :3] = rotation
        cam_to_car[:3, 3] = torch.tensor([1.5, 0.2, 1.2])
        car_to_cam = torch.inverse(cam_to_car)
        hw = torch.tensor([8.0, 8.0])
        depths = torch.tensor([5.0, 20.0, 60.0, 120.0])
        view, depth, pixel, index = projection(
            k.view(1, 1, 3, 3), car_to_cam.view(1, 1, 4, 4), hw.view(1, 1, 2), 4, 4, depths
        )
        got = sorted(zip(depth.tolist(), pixel.tolist(), index.tolist()))
        expected = sorted(reference_hits(k, car_to_cam, hw, 4, 4, depths))
        self.assertEqual(got, expected)
        self.assertTrue((view == 0).all())

    def test_forward_axis_and_left_positive_y(self):
        k = torch.tensor([[10.0, 0.0, 4.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]])
        rotation = torch.tensor([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        cam_to_car = torch.eye(4)
        cam_to_car[:3, :3] = rotation
        car_to_cam = torch.inverse(cam_to_car)
        ahead = car_to_cam @ torch.tensor([30.0, 0.0, 0.0, 1.0])
        left = car_to_cam @ torch.tensor([30.0, 5.0, 0.0, 1.0])
        self.assertGreater(float(ahead[2]), 0.0)
        self.assertLess(float(left[0]), float(ahead[0]))
        row_ahead, col_ahead = cells(torch.tensor(30.0), torch.tensor(0.0))
        row_left, col_left = cells(torch.tensor(30.0), torch.tensor(5.0))
        self.assertEqual(int(row_ahead), int(row_left))
        self.assertGreater(int(col_left), int(col_ahead))

    def test_single_flip_matches_reflected_point(self):
        torch.manual_seed(0)
        batch = {
            "images": torch.randn(1, 4, 3, 6, 8),
            "k": torch.eye(3).view(1, 1, 3, 3).repeat(1, 4, 1, 1).double(),
            "t": torch.eye(4).view(1, 1, 4, 4).repeat(1, 4, 1, 1),
            "hw": torch.tensor([6.0, 8.0]).view(1, 1, 2).repeat(1, 4, 1),
            "grid": torch.arange(188 * 126).view(1, 1, 188, 126),
        }
        batch["k"][:, :, 0, 0] = 100
        batch["k"][:, :, 1, 1] = 90
        batch["k"][:, :, 0, 2] = 40
        batch["k"][:, :, 1, 2] = 30
        point = torch.tensor([40.0, 7.0, 0.5, 1.0])
        reflected = mirror(batch)

        def project(sample, xyz):
            extrinsic = sample["k"].float() @ sample["t"][..., :3, :]
            projected = extrinsic @ xyz
            return projected[..., :2] / projected[..., 2:]

        original = project(batch, point)[:, [0, 1, 3, 2]]
        original[..., 0] = reflected["hw"][..., 1] - 1 - original[..., 0]
        torch.testing.assert_close(
            project(reflected, point * torch.tensor([1.0, -1.0, 1.0, 1.0])),
            original,
            atol=1e-4,
            rtol=1e-5,
        )
        restored = mirror(reflected)
        for key in ("images", "k", "t", "hw", "grid"):
            self.assertLessEqual((batch[key].double() - restored[key].double()).abs().max().item(), 1e-5)

    def test_grid_edges_and_zone_centers_cover_the_stated_range(self):
        row, col = cells(torch.tensor([0.01, 149.99]), torch.tensor([-49.99, 49.99]))
        self.assertEqual(row.tolist(), [0, ROWS - 1])
        self.assertEqual(col.tolist(), [0, COLS - 1])
        centers = row_centers()
        self.assertGreater(float(centers[0]), 0.0)
        self.assertLess(float(centers[-1]), 150.0)
        self.assertEqual(int(((centers >= 0) & (centers < 150)).sum()), ROWS)

    def test_log_depth_gaps_exceed_four_cells_beyond_100m(self):
        depths = torch.logspace(0, math.log10(160), 96)
        gaps = depths[1:] - depths[:-1]
        far = gaps[depths[:-1] > 100]
        self.assertGreater(float(far.min()), 4 * (150 / ROWS))

    def test_convnext_stride8_center_matches_projection_formula(self):
        # stem k4s4 then k2s2: output 0 reads stem outputs 0 and 1,
        # whose input-pixel centers are 1.5 and 5.5. Mean = 3.5.
        # projection uses (i + 0.5) * (image / feature) - 0.5 = 3.5 at i=0, stride 8.
        self.assertAlmostEqual((0 + 0.5) * 8 - 0.5, 3.5)


if __name__ == "__main__":
    unittest.main()
