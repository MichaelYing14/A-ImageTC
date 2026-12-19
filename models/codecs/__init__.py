"""Frozen codecs for A-ImageTC. Public image tensors are RGB, BCHW, float [0,1]."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present


def load_codec(codec, codec_path, device):
    """Load a single, explicitly selected checkpoint. Each ELIC QP has its own file."""
    if codec == "rt":
        from .dcvc_rt import DMCI

        model = DMCI()
    elif codec == "elic":
        from .elic import ELIC

        model = ELIC()
    else:
        raise ValueError("codec must be 'rt' or 'elic'")
    path = Path(codec_path)
    if path.suffix == ".safetensors":
        state = load_file(str(path))
    else:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        state = ckpt.get("state_dict", ckpt)
    consume_prefix_in_state_dict_if_present(state, "module.")
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


def _validate(images, codec, qp):
    if codec not in ("rt", "elic"):
        raise ValueError("codec must be 'rt' or 'elic'")
    if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point():
        raise ValueError("Expected BCHW floating point RGB images")
    b, _, h, w = images.shape
    if min(b, h, w) == 0 or h % 16 or w % 16:
        raise ValueError("Require a nonempty image batch with dimensions divisible by 16")
    indices = torch.as_tensor(qp, device=images.device)
    if indices.ndim != 0 and indices.shape != (b,):
        raise ValueError("Provide one QP or one QP per image")
    if indices.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        raise ValueError("QP must be integral")
    minimum = 1 if codec == "elic" else 0
    if ((indices < minimum) | (indices > 4)).any():
        raise ValueError(f"{codec} QP must be in [{minimum}, 4]")
    if codec == "elic" and indices.numel() > 1 and (indices != indices[0]).any():
        raise ValueError("ELIC requires a single QP-specific codec checkpoint per batch")
    return indices.long()


def _psnr(x, x_hat):
    mse = torch.mean((x - x_hat.clamp(0, 1)) ** 2)
    return 10 * torch.log10(1.0 / mse)


@torch.no_grad()
def codec_forward(model, codec, images, qp):
    """Return the unclipped RGB prior, latent, estimated BPP and PSNR."""
    indices = _validate(images, codec, qp)
    if codec == "rt":
        out = model(images * 2.0 - 1.0, indices)
        x_hat = (out["x_hat"] + 1.0) / 2.0
    else:
        out = model(images)
        x_hat = out["x_hat"]
    batch, _, height, width = images.shape
    bpp = sum(
        (-torch.log2(out["likelihoods"][key] + 1e-5)).sum() / batch / (height * width)
        for key in ("y", "z")
    )
    return dict(x_hat=x_hat, y_hat=out["y_hat"], bpp=bpp, psnr=_psnr(images, x_hat))


@torch.no_grad()
def rt_roundtrip(model, images, qp):
    """Encode and independently decode a single RGB image with DCVC-RT and rANS."""
    from .dcvc_rt import DMCI

    if not isinstance(model, DMCI):
        raise ValueError("Real bitstream mode requires a DCVC-RT model")
    if images.shape[0] != 1:
        raise ValueError("Real bitstream mode requires one image")
    index = int(_validate(images, "rt", qp).item())
    height, width = images.shape[-2:]
    stream = model.encode(images * 2.0 - 1.0, index)
    y_hat, x_hat = model.decode(stream, index, height, width)
    return dict(
        x_hat=x_hat,
        y_hat=y_hat,
        bit_stream=stream,
        bpp=images.new_tensor(8 * len(stream) / (height * width)),
        psnr=_psnr(images, x_hat),
    )
