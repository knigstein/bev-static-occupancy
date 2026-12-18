from torch import nn
from torchvision.models import ResNet34_Weights, resnet34

from bev_resnet18 import ResNet18Encoder


def make_resnet34_encoder(weights: ResNet34_Weights | None = None) -> ResNet18Encoder:
    """Use the deeper ResNet trunk with the existing lift adapter and pixel alignment."""
    encoder = ResNet18Encoder()
    model = resnet34(weights=weights)
    encoder.backbone = nn.Sequential(
        model.conv1,
        model.bn1,
        model.relu,
        model.maxpool,
        model.layer1,
        model.layer2,
    )
    return encoder
