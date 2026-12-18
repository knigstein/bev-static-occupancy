import torch
from torch import nn
from torch.nn import functional as F

from bev_camera_fusion import CameraFusionBEV


class StereoBEV(CameraFusionBEV):
    """Add evidence from middle-to-side feature matches along calibrated rays."""

    def __init__(self, base: nn.Module, lift_hw: tuple[int, int], bev_hw: tuple[int, int],
                 use_similarity: bool = True):
        super().__init__(base, lift_hw, bev_hw)
        self.use_similarity = use_similarity
        self.correction = nn.Sequential(
            nn.Conv2d(1 + 6 * self.height_count, 24, 3, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 1, 1),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    @staticmethod
    def _camera_center(projection: torch.Tensor) -> torch.Tensor:
        first, second, third = projection[:, :, :3].unbind(dim=1)
        cross_products = torch.stack((
            torch.cross(second, third, dim=-1),
            torch.cross(third, first, dim=-1),
            torch.cross(first, second, dim=-1),
        ), dim=1)
        translation = projection[:, :, 3:4]
        determinant = (first * cross_products[:, 0]).sum(dim=-1, keepdim=True)
        return -(cross_products * translation).sum(dim=1) / determinant

    def _shifted_samples(self, side_features, xyz, center, image_hw, factor):
        batch, cameras, channels, fh, fw = side_features.shape
        rows, cols = self.lift_hw
        points = factor * xyz + (1 - factor) * center
        depth = points[:, :, 2]
        u, v = ((points[:, :, :2] / depth.unsqueeze(2).clamp_min(1e-4)) + 0.5).unbind(dim=2)
        height, width = image_hw.unbind(dim=-1)
        u = 2 * u / width[..., None] - 1
        v = 2 * v / height[..., None] - 1
        valid = (depth > 1e-4) & (u.abs() <= 1) & (v.abs() <= 1)
        grid = torch.stack((u, v), dim=-1)
        safe_grid = grid.masked_fill(~valid[..., None], 2)
        safe_grid = safe_grid.reshape(batch * cameras, rows, cols * self.height_count, 2)
        flat_features = side_features.reshape(batch * cameras, channels, fh, fw)
        lifted = F.grid_sample(flat_features, safe_grid, align_corners=False)
        return lifted.reshape(batch, cameras, channels, -1), valid, grid

    def prepare(self, features, projection, image_hw, *, measure_parallax=False):
        batch, cameras, channels = features.shape[:3]
        rows, cols = self.lift_hw
        levels = self.height_count
        grid, mask, _ = self._sampling_grid(projection, image_hw)
        lifted = F.grid_sample(features.flatten(0, 1), grid, align_corners=False)
        lifted = lifted.reshape(batch, cameras, channels, rows, cols, levels)
        support = mask.to(lifted.dtype).sum(dim=1)
        fused = (lifted * mask).sum(dim=1) / support.clamp_min(1)
        base_logits = self._decode(fused, support, cameras)

        middle = F.normalize(lifted[:, :1].flatten(3), dim=2, eps=1e-6)
        nominal = F.normalize(lifted[:, 2:4].flatten(3), dim=2, eps=1e-6)
        nominal_similarity = (middle * nominal).sum(dim=2)
        center = self._camera_center(projection[:, 0])
        center = torch.cat((center, torch.ones_like(center[:, :1])), dim=-1)
        side_projection = projection[:, 2:4]
        center = side_projection @ center[:, None, :, None]
        xyz = side_projection @ self.points.T

        near, near_visible, near_grid = self._shifted_samples(
            features[:, 2:4], xyz, center, image_hw[:, 2:4], 0.8
        )
        far, far_visible, far_grid = self._shifted_samples(
            features[:, 2:4], xyz, center, image_hw[:, 2:4], 1.25
        )
        near_similarity = (middle * F.normalize(near, dim=2, eps=1e-6)).sum(dim=2)
        far_similarity = (middle * F.normalize(far, dim=2, eps=1e-6)).sum(dim=2)

        visible = mask.flatten(3).squeeze(2)
        overlap = visible[:, :1] & visible[:, 2:4] & near_visible & far_visible
        contrast = nominal_similarity - torch.maximum(near_similarity, far_similarity)
        evidence = torch.cat((overlap.to(features.dtype), nominal_similarity * overlap,
                              contrast * overlap), dim=1)
        evidence = evidence.reshape(batch, 6, rows, cols, levels)
        if measure_parallax:
            nominal_grid = grid.reshape(batch, cameras, -1, 2)[:, 2:4]
            pixel_scale = features.new_tensor((features.shape[-1] / 2, features.shape[-2] / 2))
            shift = (torch.linalg.vector_norm((near_grid - nominal_grid) * pixel_scale, dim=-1)
                     + torch.linalg.vector_norm((far_grid - nominal_grid) * pixel_scale, dim=-1)) * 0.5
            return base_logits, evidence, shift.reshape(batch, 2, rows, cols, levels) * evidence[:, :2]
        return base_logits, evidence

    def refine(self, base_logits: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        batch, _, rows, cols, _ = evidence.shape
        overlap = evidence[:, :2].amax(dim=(1, 4)).unsqueeze(1)
        if not self.use_similarity:
            evidence = torch.cat((evidence[:, :2], torch.zeros_like(evidence[:, 2:])), dim=1)
        evidence = evidence.permute(0, 1, 4, 2, 3).reshape(batch, -1, rows, cols)
        local_logits = F.interpolate(base_logits.unsqueeze(1), size=self.lift_hw,
                                     mode="bilinear", align_corners=False)
        residual = self.correction(torch.cat((local_logits, evidence), dim=1)) * overlap
        residual = F.interpolate(residual, size=self.bev_hw, mode="bilinear", align_corners=False)
        residual = residual * F.interpolate(overlap, size=self.bev_hw, mode="nearest")
        return base_logits + residual.squeeze(1)

    def forward_features(self, features, projection, image_hw):
        return self.refine(*self.prepare(features, projection, image_hw))
