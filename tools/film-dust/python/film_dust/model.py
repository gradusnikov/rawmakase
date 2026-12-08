"""The compact U-Net (1-channel scanner intensity or 3-channel linear RGB transmission).

Its input is linear transmission in [0, 1]. Inside the exported ONNX graph, the first
step applies a fixed log transform so dust attenuation looks the same at every density:
- 1-channel (`in_channels=1`): `[log(I)]`.
- 3-channel (`in_channels=3`): `[L, log(R) - log(G), log(B) - log(G)]` where `L` is the
  mean of the three log channels. Monochrome inputs replicated to `[I, I, I]` map
  exactly to `[L, 0, 0]`, opaque dust shifts `L` while leaving local chroma unchanged,
  and a colour negative's orange mask becomes a constant offset in the chroma planes.

Its last step is a sigmoid: the output is a per-pixel confidence `[N, 1, H, W]`.
Standard ONNX operators only (Conv, Relu, MaxPool, Resize, Concat, Log, Sigmoid, ...)."""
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

    def __init__(self, base: int = 16, depth: int = 4, in_channels: int = 1):
        super().__init__()
        if in_channels not in (1, 3):
            raise ValueError(f"in_channels must be 1 or 3, not {in_channels}")
        self.depth = depth
        self.in_channels = in_channels
        chans = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([Block(in_channels, chans[0])] + [Block(chans[i], chans[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([Block(chans[i + 1] + chans[i], chans[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chans[0], 1, 1)

    def transform(self, x):
        # log transmission, 0 at full transmission and -1 at FLOOR.
        lg = torch.log(torch.clamp(x, min=FLOOR)) * LOG_SCALE
        if self.in_channels == 1:
            return lg
        r, g, b = lg[:, 0:1], lg[:, 1:2], lg[:, 2:3]
        luma = (r + g + b) * (1.0 / 3.0)
        return torch.cat([luma, r - g, b - g], dim=1)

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
    return DustUNet(
        base=int(config.get("base", 16)),
        depth=int(config.get("depth", 4)),
        in_channels=int(config.get("in_channels", 1)),
    )
