"""Replay the Kaggle scheduler construction on a tiny optimizer."""
import math
import unittest

import torch
from torch import nn


class ScheduleTest(unittest.TestCase):
    def test_constructor_order_and_epoch_loop_match_the_trainer(self):
        torch.manual_seed(0)
        backbone = nn.Linear(1, 1, bias=False)
        head = nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone.parameters(), "lr": 1e-4},
                {"params": head.parameters(), "lr": 5e-4},
            ],
            weight_decay=0.0,
        )
        steps_per_epoch = 4
        horizon = 4
        warm = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.05, total_iters=steps_per_epoch
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=horizon)
        observed = []
        epochs = horizon
        for epoch in range(1, epochs + 1):
            for _ in range(steps_per_epoch):
                observed.append((epoch, [group["lr"] for group in optimizer.param_groups]))
                optimizer.step()
                if epoch == 1:
                    warm.step()
            if epoch > 1:
                cosine.step()

        first = observed[0][1]
        epoch2 = observed[steps_per_epoch][1]
        # LinearLR's constructor applies start_factor immediately. Creating
        # CosineAnnealingLR afterwards keeps that value and keeps the original
        # base rate, so epoch 1 really does start at 5% of the configured LR.
        self.assertAlmostEqual(first[0], 0.05 * 1e-4, places=12)
        self.assertAlmostEqual(first[1], 0.05 * 5e-4, places=12)
        self.assertEqual(cosine.base_lrs, [1e-4, 5e-4])
        # The warmup reaches the configured base before epoch 2. Epoch 2 itself
        # still runs at that peak because cosine.step() happens after it.
        self.assertAlmostEqual(epoch2[0], 1e-4, places=12)
        self.assertAlmostEqual(epoch2[1], 5e-4, places=12)
        # Epoch 3 is the first decayed epoch: T_cur=1, T_max=4.
        epoch3 = observed[2 * steps_per_epoch][1]
        expected = 0.5 * (1 + math.cos(math.pi / horizon)) * 1e-4
        self.assertAlmostEqual(epoch3[0], float(expected), places=8)
        self.assertEqual(warm.last_epoch, steps_per_epoch)
        self.assertEqual(cosine.last_epoch, horizon - 1)


if __name__ == "__main__":
    unittest.main()
