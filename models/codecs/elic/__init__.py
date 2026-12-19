"""ELIC reconstruction and quantized features for a frozen d1 checkpoint."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.models.base import CompressionModel
from compressai.models.utils import conv, deconv
from compressai.layers import AttentionBlock, conv3x3


def ste_round(x):
    return torch.round(x) - x.detach() + x


class CheckerboardMaskedConv2d(nn.Conv2d):
    """
    if kernel_size == (5, 5)
    then mask:
        [[0., 1., 0., 1., 0.],
        [1., 0., 1., 0., 1.],
        [0., 1., 0., 1., 0.],
        [1., 0., 1., 0., 1.],
        [0., 1., 0., 1., 0.]]
    0: non-anchor
    1: anchor
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.register_buffer("mask", torch.zeros_like(self.weight))

        self.mask[:, :, 0::2, 1::2] = 1
        self.mask[:, :, 1::2, 0::2] = 1

    def forward(self, x):
        return self._conv_forward(x, self.weight * self.mask, self.bias)


def conv1x1(in_ch: int, out_ch: int, stride: int = 1) -> nn.Module:
    """1x1 convolution."""
    return nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride)


class ResidualBottleneckBlock(nn.Module):
    """Residual bottleneck with a 3x3 convolution.

    Args:
        in_ch (int): number of input channels
    """

    def __init__(self, in_ch: int):
        super().__init__()
        self.conv1 = conv1x1(in_ch, in_ch // 2)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(in_ch // 2, in_ch // 2)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = conv1x1(in_ch // 2, in_ch)

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.relu2(out)
        out = self.conv3(out)

        out = out + identity
        return out


class ELIC(CompressionModel):
    def __init__(self):
        super().__init__()
        N, M, num_slices = 192, 320, 5
        self.entropy_bottleneck = EntropyBottleneck(N)
        self.groups = [0, 16, 16, 32, 64, 192]
        self.g_a = nn.Sequential(
            conv(3, N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            conv(N, N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            AttentionBlock(N),
            conv(N, N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            conv(N, M),
            AttentionBlock(M),
        )

        self.g_s = nn.Sequential(
            AttentionBlock(M),
            deconv(M, N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            deconv(N, N),
            AttentionBlock(N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            deconv(N, N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            ResidualBottleneckBlock(N),
            deconv(N, 3),
        )

        self.h_a = nn.Sequential(
            conv3x3(M, N),
            nn.ReLU(inplace=True),
            conv(N, N),
            nn.ReLU(inplace=True),
            conv(N, N),
        )

        self.h_s = nn.Sequential(
            deconv(N, N),
            nn.ReLU(inplace=True),
            deconv(N, N * 3 // 2),
            nn.ReLU(inplace=True),
            conv3x3(N * 3 // 2, 2 * M),
        )

        self.cc_transforms = nn.ModuleList(
            nn.Sequential(
                conv(self.groups[1] + self.groups[i if i > 1 else 0], 224, stride=1, kernel_size=5),
                nn.ReLU(inplace=True),
                conv(224, 128, stride=1, kernel_size=5),
                nn.ReLU(inplace=True),
                conv(128, self.groups[i + 1] * 2, stride=1, kernel_size=5),
            )
            for i in range(1, num_slices)
        )  # From https://github.com/tensorflow/compression/blob/master/models/ms2020.py

        self.context_prediction = nn.ModuleList(
            CheckerboardMaskedConv2d(
                self.groups[i + 1], 2 * self.groups[i + 1], kernel_size=5, padding=2, stride=1
            )
            for i in range(num_slices)
        )  # From https://github.com/JiangWeibeta/Checkerboard-Context-Model-for-Efficient-Learned-Image-Compression/blob/main/version2/layers/CheckerboardContext.py

        self.ParamAggregation = nn.ModuleList(
            nn.Sequential(
                conv1x1(640 + self.groups[i + 1 if i > 0 else 0] * 2 + self.groups[i + 1] * 2, 640),
                nn.ReLU(inplace=True),
                conv1x1(640, 512),
                nn.ReLU(inplace=True),
                conv1x1(512, self.groups[i + 1] * 2),
            )
            for i in range(num_slices)
        )  # Checkerboard Context Model for Efficient Learned Image Compression

        self.gaussian_conditional = GaussianConditional(None)

    def forward(self, x):
        y = self.g_a(x)
        h, w = y.shape[-2:]
        z = self.h_a(F.pad(y, (0, -w % 4, 0, -h % 4), mode="replicate"))
        _, z_mass = self.entropy_bottleneck(z)
        offset = self.entropy_bottleneck._get_medians()
        z_hat = ste_round(z - offset) + offset
        prior = self.h_s(z_hat)[:, :, :h, :w].contiguous()

        # Decode anchors before their neighbors in every channel group.
        rows = torch.arange(h, device=y.device)[:, None]
        cols = torch.arange(w, device=y.device)[None, :]
        anchors = ((rows + cols) % 2 == 0).view(1, 1, h, w)
        slices, masses = [], []
        for i, current in enumerate(y.split(self.groups[1:], dim=1)):
            support = prior
            if i:
                previous = slices[0] if i == 1 else torch.cat((slices[0], slices[-1]), 1)
                support = torch.cat((self.cc_transforms[i - 1](previous), prior), 1)

            aggregate = self.ParamAggregation[i]
            empty = current.new_zeros(current.size(0), 2 * current.size(1), h, w)
            means_a, scales_a = aggregate(torch.cat((empty, support), 1)).chunk(2, 1)
            decoded = torch.where(anchors, ste_round(current - means_a) + means_a, 0.0)
            context = self.context_prediction[i](decoded)
            means_b, scales_b = aggregate(torch.cat((context, support), 1)).chunk(2, 1)
            means = torch.where(anchors, means_a, means_b)
            scales = torch.where(anchors, scales_a, scales_b)
            _, mass = self.gaussian_conditional(current, scales, means=means)
            masses.append(mass)
            slices.append(torch.where(anchors, decoded, ste_round(current - means_b) + means_b))

        y_hat = torch.cat(slices, dim=1)
        return {
            "x_hat": self.g_s(y_hat),
            "y_hat": y_hat,
            "likelihoods": {"y": torch.cat(masses, dim=1), "z": z_mass},
        }
