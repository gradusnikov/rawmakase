"""The compact one-channel U-Net. Its input is the contract's scanner intensity (linear
transmission, 0 to 1); the fixed log transform that makes dust's attenuation look the
same at every density is the network's first step, inside the exported graph, so the
native side feeds scanner intensity unchanged. Its last step is a sigmoid: the output
is a confidence per pixel. Standard ONNX operators only (Conv, Relu, MaxPool, Resize,
Concat, Log, Sigmoid)."""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

# Intensities below this are clamped before the log: a fully exposed negative's
# densest area transmits about 1/1000 at the scanner's linear scale.
FLOOR = 1e-4
LOG_SCALE = 1.0 / math.log(1.0 / FLOOR)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class DustUNet(nn.Module):
    """`depth` levels of `base`·2^level channels; inputs are any multiple of 2^depth."""

    def __init__(self, base: int = 16, depth: int = 4):
        super().__init__()
        self.depth = depth
        chans = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([Block(1, chans[0])] + [Block(chans[i], chans[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([Block(chans[i + 1] + chans[i], chans[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chans[0], 1, 1)

    def transform(self, x):
        # log transmission, 0 at full transmission and -1 at FLOOR.
        return torch.log(torch.clamp(x, min=FLOOR)) * LOG_SCALE

    def logits(self, x):
        x = self.transform(x)
        skips = []
        for i, block in enumerate(self.down):
            x = block(x)
            if i < self.depth:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for block in self.up:
            skip = skips.pop()
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
            x = block(torch.cat([x, skip], dim=1))
        return self.head(x)

    def forward(self, x):
        return torch.sigmoid(self.logits(x))


def build(config: dict) -> DustUNet:
    return DustUNet(base=int(config.get("base", 16)), depth=int(config.get("depth", 4)))
