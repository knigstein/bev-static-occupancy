import math

import torch
from torch import nn
from torch.nn import functional as F

from bev_camera_fusion import CameraFusionBEV


class DepthAwareBEV(CameraFusionBEV):
    """Gate each lifted feature by learned compatibility with camera depth."""

    def __init__(self, base: nn.Module, lift_hw: tuple[int, int], bev_hw: tuple[int, int],
                 depth_bins: int = 24):
        super().__init__(base, lift_hw, bev_hw)
        self.depth_bins = depth_bins
        self.max_depth = 160.0
        self.depth_head = nn.Sequential(
            nn.Conv2d(24, 24, 3, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, depth_bins, 1),
        )
        nn.init.zeros_(self.depth_head[-1].weight)
        nn.init.zeros_(self.depth_head[-1].bias)

    def _depth_gate(self, sampled_depth: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        coordinate = depth.clamp(1, self.max_depth).log()
        coordinate = coordinate * ((self.depth_bins - 1) / math.log(self.max_depth))
        coordinate = coordinate.clamp(0, self.depth_bins - 1)
        lower = coordinate.floor().long()
        upper = (lower + 1).clamp_max(self.depth_bins - 1)
        lower_score = sampled_depth.gather(2, lower)
        upper_score = sampled_depth.gather(2, upper)
        gate = torch.lerp(lower_score, upper_score, coordinate - lower).clamp(-2, 2).exp()
        return gate

    def forward_features(self, features: torch.Tensor, projection: torch.Tensor,
                         image_hw: torch.Tensor, *, return_gate: bool = False):
        batch, cameras, channels = features.shape[:3]
        rows, cols = self.lift_hw
        nz = self.height_count
        grid, mask, depth = self._sampling_grid(projection, image_hw)
        flat = features.flatten(0, 1)
        # A uniform distribution gives a gate of exactly one.
        depth_scores = self.depth_head(flat).log_softmax(dim=1) + math.log(self.depth_bins)
        lifted = F.grid_sample(torch.cat((flat, depth_scores), dim=1), grid, align_corners=False)
        lifted = lifted.reshape(batch, cameras, channels + self.depth_bins, -1)
        gate = self._depth_gate(lifted[:, :, channels:], depth)
        gate = gate.reshape(batch, cameras, 1, rows, cols, nz)

        lifted_features = lifted[:, :, :channels].reshape(batch, cameras, channels, rows, cols, nz)
        support = mask.to(lifted_features.dtype).sum(dim=1)
        # Keep depth evidence even when only one camera observes a cell.
        fused = (lifted_features * (gate * mask)).sum(dim=1) / support.clamp_min(1)
        logits = self._decode(fused, support, cameras)
        if return_gate:
            return logits, gate * mask
        return logits
