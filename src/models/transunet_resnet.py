import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet34, ResNet34_Weights

from .transunet import ConvBlock, UpBlock


class TransUNetResNet34(nn.Module):
    def __init__(self, name='transunet_resnet34', pretrained=True, out_channels=1,
                 transformer_layers=6, transformer_heads=8, mlp_ratio=4.0, dropout=0.1,
                 input_size=224):
        super().__init__()
        del name
        encoder = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layer1, self.layer2, self.layer3 = encoder.layer1, encoder.layer2, encoder.layer3
        self.bottleneck = ConvBlock(256, 512)
        grid = input_size // 16
        self.position_embedding = nn.Parameter(torch.zeros(1, 512, grid, grid))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(512, transformer_heads, int(512 * mlp_ratio), dropout,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=transformer_layers)
        self.norm = nn.LayerNorm(512)
        self.up3 = UpBlock(512, 128, 128)
        self.up2 = UpBlock(128, 64, 64)
        self.up1 = UpBlock(64, 64, 32)
        self.up0 = nn.Sequential(nn.ConvTranspose2d(32, 32, 2, stride=2), ConvBlock(32, 32))
        self.head = nn.Conv2d(32, out_channels, 1)

    def forward(self, x):
        size = x.shape[-2:]
        s1 = self.stem(x)
        s2 = self.layer1(self.pool(s1))
        s3 = self.layer2(s2)
        features = self.bottleneck(self.layer3(s3))
        batch, channels, height, width = features.shape
        position = F.interpolate(self.position_embedding, size=(height, width), mode='bicubic', align_corners=False)
        tokens = (features + position).flatten(2).transpose(1, 2)
        features = self.norm(self.transformer(tokens)).transpose(1, 2).reshape(batch, channels, height, width)
        features = self.up3(features, s3)
        features = self.up2(features, s2)
        features = self.up1(features, s1)
        logits = self.head(self.up0(features))
        if logits.shape[-2:] != size:
            logits = F.interpolate(logits, size=size, mode='bilinear', align_corners=False)
        return logits
