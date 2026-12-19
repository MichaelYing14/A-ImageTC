"""Extract inference tensors from one trusted A-ImageTC training checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save


def _tensors(state):
    if not isinstance(state, dict) or not state:
        raise ValueError("Expected a nonempty model state dictionary")
    result = {}
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError("Model state must contain only named tensors")
        name = key.removeprefix("module.")
        if name in result:
            raise ValueError(f"Duplicate tensor after stripping module prefix: {name}")
        result[name] = value.contiguous()
    return result


def export_weights(
    source, output, *, codec, adapter_type=None, train_qp=None, backbone=None, codec_only=False
):
    """Write a standalone safetensors file without copying training metadata or state."""
    output = Path(output)
    if output.suffix != ".safetensors":
        raise ValueError("Output must end with .safetensors")
    if output.exists():
        raise FileExistsError(output)
    if codec_only:
        if codec != "rt" or any(v is not None for v in (backbone, train_qp, adapter_type)):
            raise ValueError("--codec-only exports the RGB RT codec without adapter arguments")
    else:
        if codec not in ("rt", "elic") or backbone not in ("8b", "32b"):
            raise ValueError("Choose a codec and a Qwen3-VL backbone")
        if adapter_type not in ("fixed", "adaptive", "bridge"):
            raise ValueError("Choose an adapter type")
        if codec == "elic" and adapter_type != "fixed":
            raise ValueError("ELIC uses a fixed adapter")
        if adapter_type == "adaptive":
            if train_qp is not None:
                raise ValueError("Omit --train-qp for an adaptive adapter")
        elif type(train_qp) is not int or train_qp not in range(1 if codec == "elic" else 0, 5):
            raise ValueError("Specify --train-qp in 0–4 for RT or 1–4 for ELIC")

    ckpt = torch.load(source, weights_only=True, map_location="cpu")
    if not isinstance(ckpt, dict) or type(ckpt.get("epoch")) is not int or ckpt["epoch"] < 0:
        raise ValueError("Expected an epoch checkpoint with a nonnegative integer epoch")
    fields = {"codec": codec, "epoch": ckpt["epoch"]}
    if not codec_only:
        fields.update(adapter_type=adapter_type, backbone=backbone, train_qp=train_qp)
        expected_width = {"8b": 4096, "32b": 5120}[backbone]
        if ckpt.get("vision_output_size", expected_width) != expected_width:
            raise ValueError("Checkpoint vision output size disagrees with --backbone")
    for key, value in fields.items():
        if key in ckpt and ckpt[key] != value:
            raise ValueError(f"Checkpoint {key} disagrees with requested export")

    component = "state_dict" if codec_only else "adapter_state_dict"
    if component not in ckpt:
        raise ValueError(f"Missing {component}")
    tensors = _tensors(ckpt[component])
    if codec_only:
        if any(k not in tensors or tensors[k].size(0) != 5 for k in ("q_scale_enc", "q_scale_dec")):
            raise ValueError("Expected the five-rate RGB DCVC-RT codec")
    else:
        width = 256 if codec == "rt" else 320
        if "proj.weight" not in tensors or tensors["proj.weight"].shape[-1] != width:
            raise ValueError("Projection shape disagrees with codec")
        if ("qp_embed.weight" in tensors) != (adapter_type == "adaptive"):
            raise ValueError("QP embedding disagrees with adapter type")

    metadata = {key: str(value) for key, value in fields.items() if value is not None}
    data = save(tensors, metadata=metadata)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        f.write(data)
    return {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--codec", choices=("rt", "elic"), required=True)
    parser.add_argument("--codec-only", action="store_true")
    parser.add_argument("--backbone", choices=("8b", "32b"))
    parser.add_argument("--adapter-type", choices=("fixed", "adaptive", "bridge"))
    parser.add_argument("--train-qp", type=int)
    args = parser.parse_args()
    try:
        digest = export_weights(
            args.input,
            args.output,
            codec=args.codec,
            codec_only=args.codec_only,
            backbone=args.backbone,
            adapter_type=args.adapter_type,
            train_qp=args.train_qp,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(digest))


if __name__ == "__main__":
    main()
