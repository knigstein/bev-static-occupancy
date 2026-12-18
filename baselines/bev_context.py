import torch
from torch import nn


class BEVContextDecoder(nn.Module):
    """Keep the local BEV logits and add a wider residual context branch."""

    def __init__(self, decoder: nn.Sequential):
        super().__init__()
        self.local = decoder[:-1]
        self.classifier = decoder[-1]
        channels = self.classifier.in_channels
        self.context = nn.Sequential(
            nn.Conv2d(channels, 24, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=4, dilation=4, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, self.classifier.out_channels, 1),
        )
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        local_features = self.local(features)
        return self.classifier(local_features) + self.context(local_features)
