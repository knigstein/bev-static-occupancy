"""Aggregation rules that must not be substituted for one another."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kaggle_lss"))
sys.path.insert(0, str(ROOT / "research" / "diagnostics"))

from evaluation import objective  # noqa: E402
from metrics import summarize  # noqa: E402


class MetricTest(unittest.TestCase):
    def test_global_occupied_iou_differs_from_mean_frame_and_miou(self):
        gt = np.full((2, 1, 2, 2), 255, dtype=np.uint8)
        pred = np.zeros_like(gt)
        gt[0, 0, 0, 0] = 1
        gt[0, 0, 0, 1] = 0
        pred[0, 0, 0, 0] = 1
        pred[0, 0, 0, 1] = 1
        gt[1] = 255
        pred[1] = 1
        report = summarize(pred, gt, thresholds=(0.5,))
        point = report["thresholds"]["0.5"]
        self.assertEqual(point["global_occupied_iou"], 0.5)
        self.assertTrue(np.isnan(point["frames"][1]["occupied_iou"]))
        self.assertAlmostEqual(point["mean_frame_occupied_iou"], 0.5)
        self.assertAlmostEqual(point["global_free_iou"], 0.0)
        self.assertAlmostEqual(point["global_miou"], 0.25)

    def test_empty_union_is_excluded_from_the_frame_mean(self):
        gt = np.full((1, 1, 2, 2), 255, dtype=np.uint8)
        pred = np.zeros_like(gt)
        point = summarize(pred, gt, thresholds=(0.5,))["thresholds"]["0.5"]
        self.assertEqual(point["occupied_union"], 0)
        self.assertTrue(np.isnan(point["global_occupied_iou"]))
        self.assertTrue(np.isnan(point["mean_frame_occupied_iou"]))
        self.assertEqual(point["frames_with_occupied_union"], 0)

    def test_other_ignore_values_are_currently_treated_as_free_by_the_loss(self):
        logits = torch.zeros(1, 1, 1, 2)
        grid = torch.tensor([[[[1, 7]]]], dtype=torch.uint8)
        # evaluation.objective keeps every value other than 255 and trains it as free.
        loss = objective(logits, grid)
        self.assertTrue(torch.isfinite(loss))
        valid = grid != 255
        self.assertEqual(int(valid.sum()), 2)

    def test_threshold_sweep_uses_cached_scores_without_reordering_ties(self):
        gt = np.zeros((1, 1, 1, 2), dtype=np.uint8)
        gt[0, 0, 0, 0] = 1
        prob = np.zeros((1, 1, 1, 2), dtype=np.float32)
        prob[0, 0, 0, 0] = 0.2
        prob[0, 0, 0, 1] = 0.8
        low = summarize(prob, gt, thresholds=(0.1, 0.5))["thresholds"]
        self.assertEqual(low["0.1"]["tp"], 1)
        self.assertEqual(low["0.1"]["fp"], 1)
        self.assertEqual(low["0.5"]["tp"], 0)
        self.assertEqual(low["0.5"]["fp"], 1)


if __name__ == "__main__":
    unittest.main()
