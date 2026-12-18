import torch
from torch import nn
from torch.nn import functional as F


class CameraFusionBEV(nn.Module):
    """Lift calibrated image features with optional learned camera weights."""

    def __init__(self, base: nn.Module, lift_hw: tuple[int, int], bev_hw: tuple[int, int],
                 learn_camera_weights: bool = False):
        super().__init__()
        self.encoder = base.encoder
        self.bev_decoder = base.bev_decoder
        self.register_buffer("points", base.points, persistent=False)
        self.lift_hw = lift_hw
        self.bev_hw = bev_hw
        self.height_count = len(self.points) // (lift_hw[0] * lift_hw[1])
        self.feature_score = None
        if learn_camera_weights:
            self.feature_score = nn.Conv2d(24, 1, 1, bias=False)
            nn.init.zeros_(self.feature_score.weight)
            self.camera_range_score = nn.Parameter(torch.zeros(4, 4))

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        batch_size, cameras = images.shape[:2]
        x = images.flatten(0, 1).float().div(255).sub(0.5).mul(2)
        return self.encoder(x).unflatten(0, (batch_size, cameras))

    def forward(self, images: torch.Tensor, projection: torch.Tensor,
                image_hw: torch.Tensor) -> torch.Tensor:
        return self.forward_features(self.encode(images), projection, image_hw)

    def _sampling_grid(self, projection: torch.Tensor, image_hw: torch.Tensor):
        batch_size, cameras = projection.shape[:2]
        rows, cols = self.lift_hw
        nz = self.height_count

        xyz = projection @ self.points.T
        depth = xyz[:, :, 2:3]
        u, v = ((xyz[:, :, :2] / depth.clamp_min(1e-4)) + 0.5).unbind(dim=2)
        height, width = image_hw.unbind(dim=-1)
        u = 2 * u / width[..., None] - 1
        v = 2 * v / height[..., None] - 1
        visible = (depth.squeeze(2) > 1e-4) & (u.abs() <= 1) & (v.abs() <= 1)
        grid = torch.stack((u, v), dim=-1).masked_fill(~visible[..., None], 2.0)
        grid = grid.reshape(batch_size * cameras, rows, cols * nz, 2)
        mask = visible.reshape(batch_size, cameras, 1, rows, cols, nz)
        return grid, mask, depth

    def _decode(self, fused: torch.Tensor, support: torch.Tensor, cameras: int):
        batch_size = fused.shape[0]
        rows, cols = self.lift_hw
        fused = torch.cat((fused, support / cameras), dim=1)
        fused = fused.permute(0, 1, 4, 2, 3).reshape(batch_size, -1, rows, cols)
        logits = self.bev_decoder(fused)
        logits = F.interpolate(logits, size=self.bev_hw, mode="bilinear", align_corners=False)
        return logits.squeeze(1)

    def forward_features(self, features: torch.Tensor, projection: torch.Tensor,
                         image_hw: torch.Tensor, *, return_weights: bool = False):
        batch_size, cameras, channels = features.shape[:3]
        rows, cols = self.lift_hw
        nz = self.height_count
        grid, mask, _ = self._sampling_grid(projection, image_hw)
        flat_features = features.flatten(0, 1)
        if self.feature_score is not None:
            flat_features = torch.cat((flat_features, self.feature_score(flat_features)), dim=1)
        lifted = F.grid_sample(flat_features, grid, align_corners=False)
        lifted = lifted.reshape(batch_size, cameras, -1, rows, cols, nz)
        support = mask.to(lifted.dtype).sum(dim=1)

        if self.feature_score is None:
            weights = mask
            normalizer = support.clamp_min(1)
        else:
            # Interpolate four learned range anchors for each camera.
            range_score = F.interpolate(
                self.camera_range_score[None], size=rows, mode="linear", align_corners=True
            ).reshape(1, cameras, 1, rows, 1, 1)
            scores = (lifted[:, :, channels:] + range_score).masked_fill(~mask, -1e4)
            weights = (scores - scores.amax(dim=1, keepdim=True)).exp() * mask
            normalizer = weights.sum(dim=1).clamp_min(1)

        fused = (lifted[:, :, :channels] * weights).sum(dim=1) / normalizer
        logits = self._decode(fused, support, cameras)
        if return_weights:
            return logits, weights / normalizer.unsqueeze(1)
        return logits
