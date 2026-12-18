import torch
from torch.nn import functional as F

from bev_camera_fusion import CameraFusionBEV


FAR_HW = (512, 1024)


class FarResolutionBEV(CameraFusionBEV):
    """Use a larger feature map for the far camera while sharing the encoder."""

    def encode_far(self, far_image: torch.Tensor) -> torch.Tensor:
        image = far_image.float().div(255).sub(0.5).mul(2)
        return self.encoder(image)

    def forward(self, images: torch.Tensor, projection: torch.Tensor,
                image_hw: torch.Tensor, far_image: torch.Tensor) -> torch.Tensor:
        return self.forward_features(
            self.encode(images), projection, image_hw, far_features=self.encode_far(far_image)
        )

    def forward_features(self, features: torch.Tensor, projection: torch.Tensor,
                         image_hw: torch.Tensor, *, far_features: torch.Tensor) -> torch.Tensor:
        batch, cameras, channels = features.shape[:3]
        rows, cols = self.lift_hw
        levels = self.height_count
        grid, mask, _ = self._sampling_grid(projection, image_hw)
        grid = grid.reshape(batch, cameras, rows, cols * levels, 2)

        # Grid coordinates describe the field of view, so the far grid can
        # sample the denser feature map directly with the original calibration.
        far = F.grid_sample(far_features, grid[:, 1], align_corners=False)
        other_features = torch.cat((features[:, :1], features[:, 2:]), dim=1)
        other_grid = torch.cat((grid[:, :1], grid[:, 2:]), dim=1)
        other = F.grid_sample(other_features.flatten(0, 1), other_grid.flatten(0, 1),
                              align_corners=False)
        other = other.reshape(batch, cameras - 1, channels, rows, cols, levels)
        far = far.reshape(batch, 1, channels, rows, cols, levels)
        lifted = torch.cat((other[:, :1], far, other[:, 1:]), dim=1)
        support = mask.to(lifted.dtype).sum(dim=1)
        fused = (lifted * mask).sum(dim=1) / support.clamp_min(1)
        return self._decode(fused, support, cameras)
