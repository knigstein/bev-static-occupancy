import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18Encoder(nn.Module):
    """ResNet-18 through layer2 for the Simple-BEV image lift."""

    def __init__(self, weights: ResNet18_Weights | None = None):
        super().__init__()
        model = resnet18(weights=weights)
        self.backbone = nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
        )
        self.adapter = nn.Sequential(
            nn.Conv2d(128, 24, 1, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
        )
        self.register_buffer(
            "image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = (images + 1) * 0.5
        images = (images - self.image_mean) / self.image_std
        features = self.adapter(self.backbone(images))

        # ResNet's stride-8 centers start at pixel 0. Simple-BEV's
        # image-to-feature normalization expects centers at 3.5, 11.5, ...
        offset = 3.5 / 8
        padded = F.pad(features, (0, 1, 0, 1), mode="replicate")
        horizontal = torch.lerp(padded[..., :-1], padded[..., 1:], offset)
        return torch.lerp(horizontal[..., :-1, :], horizontal[..., 1:, :], offset)
