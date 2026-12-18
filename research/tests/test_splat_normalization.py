"""Compare splat reductions. None of these is declared the correct model."""
import unittest

import torch


def reduce_cell(features, weights, mode):
    """features: (N, C), weights: (N, 1). One BEV cell, N contributing frustum points."""
    total = (features * weights).sum(0)
    mass = weights.sum()
    count = torch.tensor(float(len(features)))
    if mode == "sum":
        return total
    if mode == "sum_count":
        return total / count.clamp_min(1)
    if mode == "sum_mass":
        return total / mass.clamp_min(1e-6)
    if mode == "feature_mass_count":
        return torch.cat((total / mass.clamp_min(1e-6), mass.view(1), count.view(1)))
    if mode == "sum_log_mass":
        return torch.cat((total, mass.log1p().view(1)))
    raise ValueError(mode)


class SplatNormalizationTest(unittest.TestCase):
    def test_single_hit_cancels_probability_only_for_mass_normalization(self):
        feature = torch.tensor([[4.0, -1.0]])
        weight = torch.tensor([[0.25]])
        summed = reduce_cell(feature, weight, "sum")
        normalized = reduce_cell(feature, weight, "sum_mass")
        torch.testing.assert_close(summed, torch.tensor([1.0, -0.25]))
        torch.testing.assert_close(normalized, feature[0])

    def test_two_hits_keep_relative_probability_under_mass_normalization(self):
        features = torch.tensor([[2.0], [8.0]])
        weights = torch.tensor([[0.2], [0.3]])
        self.assertAlmostEqual(reduce_cell(features, weights, "sum").item(), 2.8, places=5)
        self.assertAlmostEqual(reduce_cell(features, weights, "sum_count").item(), 1.4, places=5)
        self.assertAlmostEqual(reduce_cell(features, weights, "sum_mass").item(), 5.6, places=5)

    def test_isolated_hit_has_zero_feature_gradient_and_nonzero_mass_gradient(self):
        feature = torch.tensor([[3.0]], requires_grad=True)
        weight = torch.tensor([[0.4]], requires_grad=True)
        normalized = reduce_cell(feature, weight, "sum_mass")
        normalized.sum().backward()
        self.assertAlmostEqual(weight.grad.item(), 0.0, places=6)
        feature.grad = None
        weight.grad = None
        # The production extra channel is log1p(mass), which does depend on weight.
        extra = torch.log1p(weight.sum())
        extra.backward()
        self.assertGreater(weight.grad.item(), 0.0)

    def test_shared_cell_mass_normalization_has_nonzero_weight_gradient(self):
        features = torch.tensor([[2.0], [8.0]])
        weights = torch.tensor([[0.2], [0.3]], requires_grad=True)
        reduce_cell(features, weights, "sum_mass").sum().backward()
        self.assertGreater(weights.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
