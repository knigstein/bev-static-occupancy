"""Reference checks for depth/feature pairing and the notebook reshape.

The Kaggle model indexes depth as (camera, depth, pixel). The contest notebook
views a (B, D, H, W) tensor as (B, H*W, D) without permuting. These tests pin
both behaviours to an explicit loop.
"""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kaggle_lss"))

from model import LSS, Config, projection  # noqa: E402


def notebook_view(depth_prob):
    """The expression in lss_bev_occupancy.ipynb cell 8, without a permute."""
    batch, num_bins, height, width = depth_prob.shape
    return depth_prob.view(batch, 1, height * width, num_bins)[:, 0]


def reference_pixel_depth(depth_prob):
    return depth_prob.permute(0, 2, 3, 1).reshape(depth_prob.shape[0], -1, depth_prob.shape[1])


class TensorLayoutTest(unittest.TestCase):
    def test_notebook_view_scrambles_depth_and_pixel(self):
        depth = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).view(2, 3, 4, 5)
        scrambled = notebook_view(depth)
        reference = reference_pixel_depth(depth)
        self.assertFalse(torch.equal(scrambled, reference))
        # A correct repair is the permute the geometry tensors already use.
        repaired = depth.permute(0, 2, 3, 1).reshape(2, 4 * 5, 3)
        self.assertTrue(torch.equal(repaired, reference))

    def test_kaggle_flatten_matches_pixel_major_index(self):
        prob = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).view(2, 3, 4, 5)
        flat = prob.flatten(2)  # (B, D, H*W), the indexing used by LSS.forward
        for b, d, h, w in [(0, 2, 3, 4), (1, 0, 1, 2), (1, 2, 0, 0)]:
            pixel = h * 5 + w
            self.assertEqual(flat[b, d, pixel].item(), prob[b, d, h, w].item())

    def test_vectorized_splat_matches_python_loop(self):
        torch.manual_seed(0)
        batch, cams, channels, depth, height, width = 2, 1, 3, 4, 3, 5
        prob = torch.softmax(torch.randn(batch * cams, depth, height, width), dim=1)
        feat = torch.randn(batch * cams, channels, height, width)
        # Arbitrary but in-range BEV targets, including a deliberate duplicate.
        target = torch.tensor([
            [[0, 1, 2, 3, 4], [7, 7, 8, 9, 10], [11, 12, 13, 14, 15]],
            [[15, 14, 13, 12, 11], [0, 0, 1, 2, 3], [4, 5, 6, 7, 8]],
            [[1, 1, 1, 1, 1], [2, 3, 4, 5, 6], [7, 8, 9, 10, 11]],
            [[0, 2, 4, 6, 8], [1, 3, 5, 7, 9], [2, 4, 6, 8, 10]],
        ], dtype=torch.long)
        cells = batch * 4 * 4
        sums = feat.new_zeros(batch * cells, channels)
        mass = feat.new_zeros(batch * cells, 1)
        for b in range(batch):
            for d in range(depth):
                for h in range(height):
                    for w in range(width):
                        pixel = h * width + w
                        index = b * cells + int(target[d, h, w])
                        weight = prob[b, d, h, w]
                        sums[index] += feat[b, :, h, w] * weight
                        mass[index] += weight

        # Production indexing is (camera, depth, flattened pixel), which is the
        # C-order of (B, D, H, W) after the last two axes are flattened.
        view, bin_index, pixel = [], [], []
        expected = []
        for b in range(batch):
            for d in range(depth):
                for h in range(height):
                    for w in range(width):
                        view.append(b)
                        bin_index.append(d)
                        pixel.append(h * width + w)
                        expected.append(b * cells + int(target[d, h, w]))
        view = torch.tensor(view)
        bin_index = torch.tensor(bin_index)
        pixel = torch.tensor(pixel)
        index = torch.tensor(expected)
        weight = prob.flatten(2)[view, bin_index, pixel, None]
        features = feat.flatten(2).transpose(1, 2)[view, pixel]
        fast_sums = features.new_zeros(batch * cells, channels).index_add_(0, index, features * weight)
        fast_mass = features.new_zeros(batch * cells, 1).index_add_(0, index, weight)
        torch.testing.assert_close(fast_sums, sums)
        torch.testing.assert_close(fast_mass, mass)

    def test_real_forward_matches_reference_loop(self):
        torch.manual_seed(1)
        batch, height, width, depth, channels = 1, 2, 2, 3, 2
        net = LSS(Config(D=depth, use_log_depth=False, channels=96), pretrained=False)
        prob = torch.softmax(torch.randn(batch * 4, depth, height, width), dim=1)
        context = torch.randn(batch * 4, 96, height, width)
        captured = {}

        class Encoder(torch.nn.Module):
            def forward(self, images):
                return context

        class Head(torch.nn.Module):
            def forward(self, feat, k, t, hw):
                return prob, context

        net.backbone = Encoder()
        net.depth_head = Head()

        def grab(_module, inputs, _output):
            captured["bev"] = inputs[0].detach()

        net.bev_decoder.register_forward_hook(grab)
        k, t, hw = _forward_camera(batch)
        images = torch.zeros(batch, 4, 3, 8, 8)
        net(images, k, t, hw)
        view, bins, pixel, index = projection(k.float(), t.float(), hw, height, width, net.depths)
        reference = context.new_zeros(batch * 188 * 126, 96)
        ref_mass = context.new_zeros(batch * 188 * 126, 1)
        for v, d, p, cell in zip(view.tolist(), bins.tolist(), pixel.tolist(), index.tolist()):
            weight = prob[v, d].flatten()[p]
            reference[cell] += context[v].flatten(1)[:, p] * weight
            ref_mass[cell] += weight
        bev = torch.cat((reference / ref_mass.clamp_min(1e-6), ref_mass.log1p()), 1)
        expected = bev.view(batch, 188, 126, 97).permute(0, 3, 1, 2)
        torch.testing.assert_close(captured["bev"], expected)


def _forward_camera(batch):
    """OpenCV camera at the origin looking along +X, with +Y to the left."""
    k = torch.tensor([[8.0, 0.0, 1.0], [0.0, 8.0, 1.0], [0.0, 0.0, 1.0]]).double()
    # Camera axes in the car frame: x right = -Y, y down = -Z, z forward = +X.
    rotation = torch.tensor([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]).double()
    cam_to_car = torch.eye(4).double()
    cam_to_car[:3, :3] = rotation
    car_to_cam = torch.inverse(cam_to_car)
    k = k.view(1, 1, 3, 3).repeat(batch, 4, 1, 1)
    t = car_to_cam.view(1, 1, 4, 4).repeat(batch, 4, 1, 1)
    hw = torch.tensor([8.0, 8.0]).view(1, 1, 2).repeat(batch, 4, 1)
    return k, t, hw


if __name__ == "__main__":
    unittest.main()
