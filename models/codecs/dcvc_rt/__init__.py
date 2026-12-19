# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

# Adapted for frozen RGB image coding with PyTorch.

import torch
from torch import nn
import torch.nn.functional as F

from .entropy import BitEstimator, GaussianEncoder, EntropyCoder
from .layers import DepthConvBlock, ResidualBlockUpsample, ResidualBlockWithStride2
from .ops import replicate_pad, restore_y_4x


def _ste(x):
    # Keep the exact arithmetic of the frozen model used for rate estimation.
    return torch.round(x) - x.detach() + x


def _pack(x):
    a, b, c, d = x.chunk(4, 1)
    return (a + b) + (c + d)


g_ch_src = 3 * 8 * 8
g_ch_enc_dec = 368


class IntraEncoder(nn.Module):
    def __init__(self, N):
        super().__init__()

        self.enc_1 = DepthConvBlock(g_ch_src, g_ch_enc_dec)
        self.enc_2 = nn.Sequential(
            *(DepthConvBlock(g_ch_enc_dec, g_ch_enc_dec) for _ in range(6)),
            nn.Conv2d(g_ch_enc_dec, N, 3, stride=2, padding=1),
        )

    def forward(self, x, quant_step):
        out = F.pixel_unshuffle(x, 8)
        out = self.enc_1(out)
        out = out * quant_step
        return self.enc_2(out)


class IntraDecoder(nn.Module):
    def __init__(self, N):
        super().__init__()

        self.dec_1 = nn.Sequential(
            ResidualBlockUpsample(N, g_ch_enc_dec),
            *(DepthConvBlock(g_ch_enc_dec, g_ch_enc_dec) for _ in range(12)),
        )
        self.dec_2 = DepthConvBlock(g_ch_enc_dec, g_ch_src)

    def forward(self, x, quant_step):
        out = self.dec_1(x)
        out = out * quant_step
        out = self.dec_2(out)
        out = F.pixel_shuffle(out, 8)
        return out


class DMCI(nn.Module):
    def __init__(self, N=256, z_channel=128, qp_num=5):
        super().__init__()
        self.bit_estimator_z = BitEstimator(qp_num, z_channel)
        self.gaussian_encoder = GaussianEncoder()
        self.entropy_coder = None
        # The trained checkpoint includes these bound buffers. Inference only
        # needs the minimum scale and likelihood for estimated bit rates.
        for name, value in [
            ("q_dec_bound", 0.5),
            ("likelihoods_bound", 1e-6),
            ("scale_bound", 0.11),
            ("value_lower_bound", -128.0),
            ("value_upper_bound", 127.0),
        ]:
            module = nn.Module()
            module.register_buffer("bound", torch.tensor([value]))
            self.add_module(name, module)

        self.enc = IntraEncoder(N)

        self.hyper_enc = nn.Sequential(
            DepthConvBlock(N, z_channel),
            ResidualBlockWithStride2(z_channel, z_channel),
            ResidualBlockWithStride2(z_channel, z_channel),
        )

        self.hyper_dec = nn.Sequential(
            ResidualBlockUpsample(z_channel, z_channel),
            ResidualBlockUpsample(z_channel, z_channel),
            DepthConvBlock(z_channel, N),
        )

        self.y_prior_fusion = nn.Sequential(
            DepthConvBlock(N, N * 2),
            DepthConvBlock(N * 2, N * 2),
            DepthConvBlock(N * 2, N * 2),
            nn.Conv2d(N * 2, N * 2 + 2, 1),
        )

        self.y_spatial_prior_reduction = nn.Conv2d(N * 2 + 2, N * 1, 1)
        self.y_spatial_prior_adaptor_1 = DepthConvBlock(N * 2, N * 2, force_adaptor=True)
        self.y_spatial_prior_adaptor_2 = DepthConvBlock(N * 2, N * 2, force_adaptor=True)
        self.y_spatial_prior_adaptor_3 = DepthConvBlock(N * 2, N * 2, force_adaptor=True)
        self.y_spatial_prior = nn.Sequential(
            DepthConvBlock(N * 2, N * 2),
            DepthConvBlock(N * 2, N * 2),
            DepthConvBlock(N * 2, N * 2),
            nn.Conv2d(N * 2, N * 2, 1),
        )

        self.dec = IntraDecoder(N)

        self.q_scale_enc = nn.Parameter(torch.ones((qp_num, g_ch_enc_dec, 1, 1)))
        self.q_scale_dec = nn.Parameter(torch.ones((qp_num, g_ch_enc_dec, 1, 1)))

    def _analyse(self, x, qp):
        y = self.enc(x, self.q_scale_enc.index_select(0, qp))
        h, w = y.shape[-2:]
        return y, self.hyper_enc(replicate_pad(y, -h % 4, -w % 4))

    def _prior(self, z_hat, height, width, *, mode, y=None):
        """Run the four spatial passes in the same order on both endpoints."""
        params = self.y_prior_fusion(self.hyper_dec(z_hat))
        params = params[:, :, :height, :width].contiguous()
        q_enc, q_dec = (torch.sigmoid(params[:, :2]) * 1.5 + 0.5).chunk(2, 1)
        scales, means = params[:, 2:].chunk(2, 1)
        support = self.y_spatial_prior_reduction(params)
        if y is not None:
            y = y * q_enc

        # Each pass codes a different checkerboard position per channel group.
        rows = torch.arange(height, device=params.device)[:, None] % 2
        cols = torch.arange(width, device=params.device)[None, :] % 2
        positions = 2 * rows + cols
        group = torch.arange(4, device=params.device).view(4, 1, 1)
        masks = (positions == group).to(scales.dtype)
        y_hat = None
        adaptors = (
            None,
            self.y_spatial_prior_adaptor_1,
            self.y_spatial_prior_adaptor_2,
            self.y_spatial_prior_adaptor_3,
        )
        for adaptor, permutation in zip(adaptors, (0, 3, 2, 1)):
            mask = masks.index_select(0, group.flatten() ^ permutation)
            mask = mask.repeat_interleave(scales.shape[1] // 4, dim=0).unsqueeze(0)
            if adaptor is not None:
                context = torch.cat((y_hat, support), dim=1)
                scales, means = self.y_spatial_prior(adaptor(context)).chunk(2, 1)
            if mode == "decode":
                symbols = self.gaussian_encoder.decode_and_get_y(
                    _pack(scales * mask), means.dtype, means.device
                )
                part = restore_y_4x(symbols, means, mask)
            elif mode == "encode":
                _, symbols, part, masked_scale = self.gaussian_encoder.process_with_mask(
                    y, scales, means, mask
                )
                self.gaussian_encoder.encode_y(_pack(symbols), _pack(masked_scale))
            else:
                offset = means * mask
                residual = (y - offset) * mask
                masked_scale = scales * mask
                part = _ste(residual) * mask * (masked_scale > 0.12) + offset
                if y_hat is None:
                    residuals, sigmas = residual, masked_scale
                else:
                    residuals = residuals + residual
                    sigmas = sigmas + masked_scale
            y_hat = part if y_hat is None else y_hat + part

        y_hat = y_hat * q_dec
        if mode != "estimate":
            return y_hat
        # Estimate the mass in the unit-width bin under the Gaussian prior.
        magnitude = _ste(residuals).float().abs()
        sigmas = torch.maximum(sigmas, self.scale_bound.bound)
        upper = 0.5 * torch.erfc(-(2**-0.5) * ((0.5 - magnitude) / sigmas))
        lower = 0.5 * torch.erfc(-(2**-0.5) * ((-0.5 - magnitude) / sigmas))
        return y_hat, torch.maximum(upper - lower, self.likelihoods_bound.bound)

    def forward(self, x, qp):
        """Estimate rate with the frozen model. The RGB range here is [-1, 1]."""
        qp = torch.as_tensor(qp, device=x.device, dtype=torch.long).reshape(-1)
        y, z = self._analyse(x, qp)
        z_hat = _ste(z)
        cdf = self.bit_estimator_z.get_cdf
        z_mass = cdf(z_hat + 0.5, qp) - cdf(z_hat - 0.5, qp)
        z_mass = torch.maximum(z_mass.float(), self.likelihoods_bound.bound)
        y_hat, y_mass = self._prior(z_hat, *y.shape[-2:], mode="estimate", y=y)
        return {
            "x_hat": self.dec(y_hat, self.q_scale_dec.index_select(0, qp)),
            "y_hat": y_hat,
            "likelihoods": {"y": y_mass, "z": z_mass},
        }

    def _prepare_entropy_coder(self):
        if self.entropy_coder is None:
            try:
                coder = EntropyCoder()
            except ModuleNotFoundError as exc:
                raise ImportError(
                    "Build the DCVC-RT rANS extension with "
                    "python -m pip install ./models/codecs/dcvc_rt/cpp"
                ) from exc
            self.gaussian_encoder.update(coder, force_zero_thres=0.12)
            self.bit_estimator_z.update(coder)
            coder.set_use_two_entropy_coders(False)
            self.entropy_coder = coder

    def encode(self, x, qp):
        self._prepare_entropy_coder()
        y, z = self._analyse(x, torch.tensor([qp], device=x.device))
        z_hat = torch.round(z).clamp(-128, 127)
        self.entropy_coder.reset()
        self.bit_estimator_z.encode_z(z_hat.to(torch.int8), qp)
        self._prior(z_hat, *y.shape[-2:], mode="encode", y=y)
        self.entropy_coder.flush()
        return self.entropy_coder.get_encoded_stream()

    def decode(self, stream, qp, height, width):
        """Recover both latent and RGB prior from a local, trusted stream."""
        self._prepare_entropy_coder()
        self.entropy_coder.set_stream(stream)
        size = ((height + 63) // 64, (width + 63) // 64)
        self.bit_estimator_z.decode_z(size, qp)
        z_hat = self.bit_estimator_z.get_z(size, self.q_scale_dec.device, self.q_scale_dec.dtype)
        y_hat = self._prior(z_hat, height // 16, width // 16, mode="decode")
        rgb = self.dec(y_hat, self.q_scale_dec[qp : qp + 1])
        return y_hat, ((rgb + 1) / 2).clamp(0, 1)
