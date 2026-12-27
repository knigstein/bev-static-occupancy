import unittest
import numpy as np
import torch

import train_bev as bev
from experiments.prepare import GAP, selection
from experiments.replay import (
    counts,
    metrics,
    decisions,
    prefix,
    select,
    example,
)


class ExperimentTests(unittest.TestCase):
    def test_unknown_and_single_class_frames(self):
        y = np.array([[[0, 0]], [[1, 0]], [[255, -1]]])
        pred = np.array([[[0, 0]], [[1, 1]], [[1, 0]]], bool)
        table = counts(pred, y)
        np.testing.assert_array_equal(table, [[0, 2, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]])
        self.assertEqual(metrics(table), (62.5, 50.0))
        self.assertEqual(bev.score(pred, y), 0.625)
        with self.assertRaises(ValueError):
            metrics(table[-1:])

    def test_connected_vehicle_days(self):
        def row(car, day, stamp):
            return dict(rover=car, ride_date=day, header_ts=str(stamp))

        train = [
            row("a", 1, 0),
            row("a", 1, 9 * GAP),
            row("a", 2, 10 * GAP),
            row("b", 2, 11 * GAP),
            row("a", 4, 14 * GAP),
        ]
        np.testing.assert_array_equal(
            selection(train, [row("a", 3, 11 * GAP)]), [0, 0, 0, 1, 1]
        )

    def test_quantized_cutoffs(self):
        x = np.array(
            [
                [148] * 4 + [166] * 4,
                [147] * 4 + [166] * 4,
                [107] * 4 + [89] * 4,
                [107] * 4 + [90] * 4,
                [95, 96] * 4,
                [96, 96] * 4,
            ],
            np.uint8,
        )
        accepted, _, secondary, _ = decisions(
            x, np.arange(6) >= 2, np.ones(6, bool), np.ones(6, bool)
        )
        np.testing.assert_array_equal(accepted, [1, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(secondary, [0, 0, 0, 0, 1, 0])

    def test_prefix_stops_on_overflow(self):
        got = prefix(np.ones(3, bool), np.zeros(3), np.array([2, 5, 1]), 3)
        np.testing.assert_array_equal(got, [0])

    def test_discard_secondary_as_a_group(self):
        base = np.ones((1, 188, 126), bool)
        data = dict(
            cell=np.array([0, 37 * 126, 37 * 126 + 1]),
            cost=np.array([2, 1, 1]),
            total=np.array([400]),
            spent=np.array([[0, 0]]),
            prob=np.zeros((3, 8), np.uint8),
            clean=np.array([1, 0, 0], bool),
            nomap=np.array([True]),
            external=np.array([False]),
        )
        got = select(data, base)
        np.testing.assert_array_equal(got["secondary"], data["cell"][1:])
        np.testing.assert_array_equal(got["c101"], [0])

    def test_ipm_size_and_shapes(self):
        model = bev.Road().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 121904)
        x = torch.zeros(1, 94, 63, 16, dtype=torch.uint8)
        self.assertEqual(tuple(model(x).shape), (1, 2, 188, 126))

    def test_example(self):
        masks, _, target = example()
        self.assertEqual(np.count_nonzero(masks["primary"] ^ masks["c100"]), 21)
        self.assertEqual(np.count_nonzero(masks["secondary"] ^ masks["c100"]), 5)
        np.testing.assert_array_equal(masks["c101"], target)


if __name__ == "__main__":
    unittest.main()
