import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from bev_resnet18 import ResNet18Encoder


class MultiScaleResNet18Encoder(nn.Module):
    """Add stride-16 ResNet features to the existing stride-8 image lift."""

    def __init__(self, base: ResNet18Encoder, weights: ResNet18_Weights | None = None):
        super().__init__()
        self.base = base
        self.layer3 = resnet18(weights=weights).layer3
        self.deep_adapter = nn.Conv2d(256, 24, kernel_size=1, bias=False)
        nn.init.zeros_(self.deep_adapter.weight)

    def feature_levels(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        images = ((images + 1) * 0.5 - self.base.image_mean) / self.base.image_std
        mid = self.base.backbone(images)
        local = self.base.adapter(mid)
        offset = 3.5 / 8
        padded = F.pad(local, (0, 1, 0, 1), mode="replicate")
        horizontal = torch.lerp(padded[..., :-1], padded[..., 1:], offset)
        local = torch.lerp(horizontal[..., :-1, :], horizontal[..., 1:, :], offset)
        return local, self.layer3(mid).to(torch.float16)

    def fuse_levels(self, local: torch.Tensor, deep: torch.Tensor) -> torch.Tensor:
        residual = self.deep_adapter(deep.to(local.dtype))
        out_h, out_w = local.shape[-2:]
        in_h, in_w = residual.shape[-2:]

        # Sample the stride-16 map at the existing stride-8 lift centers.
        y = (torch.arange(out_h, device=local.device, dtype=local.dtype) * 8 + 3.5) / 16
        x = (torch.arange(out_w, device=local.device, dtype=local.dtype) * 8 + 3.5) / 16
        v, u = torch.meshgrid(2 * (y + 0.5) / in_h - 1, 2 * (x + 0.5) / in_w - 1, indexing="ij")
        grid = torch.stack((u, v), dim=-1).unsqueeze(0).expand(residual.shape[0], -1, -1, -1)
        aligned = F.grid_sample(residual, grid, padding_mode="border", align_corners=False)
        return local + aligned

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.fuse_levels(*self.feature_levels(images))
