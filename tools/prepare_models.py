"""Extract the training modules from local, unquantized safetensors checkpoints."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
from transformers.models.siglip2.configuration_siglip2 import Siglip2VisionConfig
from transformers.models.siglip2.modeling_siglip2 import Siglip2MultiheadAttentionPoolingHead


def read_weights(source, prefixes, strip_prefix):
    """Read only selected tensors, even when language and vision share a shard."""
    index = source / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        shards = {name for key, name in mapping.items() if key.startswith(prefixes)}
    else:
        shards = {"model.safetensors"}

    weights = {}
    for name in sorted(shards):
        with safe_open(source / name, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith(prefixes):
                    weights[key.removeprefix(strip_prefix)] = f.get_tensor(key)
    if not weights:
        raise ValueError(f"No tensors starting with {prefixes} in {source}")
    return weights


def save(weights, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Choose a fresh output directory. File already exists at {path}")
    save_file(weights, path, metadata={"format": "pt"})
    print(f"Saved {len(weights)} tensors to {path}")


def export_vision(source, directory):
    data = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config = Qwen3VLVisionConfig(**data["vision_config"])
    weights = read_weights(source, "model.visual.", "model.visual.")
    config.architectures = ["Qwen3VLVisionModel"]
    config.dtype = weights["patch_embed.proj.weight"].dtype
    # Shape and key validation without allocating a second copy of the tower.
    with torch.device("meta"):
        model = Qwen3VLVisionModel(config)
    model.load_state_dict(weights, strict=True, assign=True)
    if (directory / "config.json").exists():
        raise FileExistsError(f"Existing config in {directory}. Choose a fresh vision directory")
    save(weights, directory / "model.safetensors")
    config.save_pretrained(directory)


def export_head(source, directory):
    config = Siglip2VisionConfig.from_pretrained(source, local_files_only=True)
    prefixes = ("vision_model.head.", "vision_model.post_layernorm.")
    weights = read_weights(source, prefixes, "vision_model.")
    with torch.device("meta"):
        modules = torch.nn.ModuleDict(
            {
                "head": Siglip2MultiheadAttentionPoolingHead(config),
                "post_layernorm": torch.nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps),
            }
        )
    modules.load_state_dict(weights, strict=True, assign=True)
    save(weights, directory / "siglip2_vision_map_head.safetensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-path", type=Path, help="Local Qwen3-VL model directory")
    parser.add_argument("--vision-dir", type=Path, help="New output directory for the vision tower")
    parser.add_argument("--siglip2-path", type=Path, help="Local SigLIP2 model directory")
    parser.add_argument("--assets-dir", type=Path, default=Path("assets/siglip2"))
    args = parser.parse_args()
    if bool(args.qwen_path) != bool(args.vision_dir):
        parser.error("Supply --qwen-path and --vision-dir together")
    if not args.qwen_path and not args.siglip2_path:
        parser.error("Specify a Qwen3-VL or SigLIP2 source")
    if args.qwen_path:
        export_vision(args.qwen_path, args.vision_dir)
    if args.siglip2_path:
        export_head(args.siglip2_path, args.assets_dir)


if __name__ == "__main__":
    main()
