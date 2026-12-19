"""Single-image inference with Qwen3-VL."""

from contextlib import nullcontext
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torchvision.transforms.functional import to_tensor
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from .adapter import Adapter
from .codecs import codec_forward, load_codec, rt_roundtrip
from .processor import prepare_qwen_inputs
from .vision import injection


def validate(cfg):
    mode = cfg["adapter_type"]
    if mode not in {"fixed", "adaptive", "bridge", "uncompressed", "recon"}:
        raise ValueError(f"Unknown adapter_type {mode!r}")
    if mode == "uncompressed":
        return
    codec, qp = cfg["codec"], cfg["qp"]
    if codec not in {"rt", "elic"}:
        raise ValueError("Expected rt or elic")
    minimum = 0 if codec == "rt" else 1
    if type(qp) is not int or not minimum <= qp <= 4:
        raise ValueError(f"{codec} requires qp in [{minimum}, 4]")
    if not cfg.get("codec_path"):
        raise ValueError("Provide the exact codec checkpoint")
    if codec == "elic":
        if mode in {"adaptive", "bridge"}:
            raise ValueError("The adaptive and Bridge adapters require DCVC-RT")
        name = Path(cfg["codec_path"]).name
        if name.startswith("d1_") and name != f"d1_{qp}.pth.tar":
            raise ValueError("ELIC needs the d1 checkpoint matching the codec QP")
    if mode != "recon" and not cfg.get("adapter_path"):
        raise ValueError("Provide the exact adapter checkpoint")
    if mode in {"fixed", "bridge"}:
        train_qp = cfg.get("train_qp")
        if type(train_qp) is not int or not minimum <= train_qp <= 4:
            raise ValueError("Specify the training QP of this checkpoint")
    elif cfg.get("train_qp") is not None:
        raise ValueError("Set train_qp to null for adaptive and reconstruction modes")


def load_adapter(cfg, vision_config, device):
    """Accept an exported tensor file or an explicit full training checkpoint."""
    path = Path(cfg["adapter_path"])
    if path.suffix == ".safetensors":
        with safe_open(str(path), framework="pt") as handle:
            meta = handle.metadata() or {}
        state = load_file(str(path))
    else:
        meta = torch.load(path, map_location="cpu", weights_only=True)
        state = meta["adapter_state_dict"]
    sizes = {4096: "8b", 5120: "32b"}
    expected = dict(
        codec=cfg["codec"],
        adapter_type=cfg["adapter_type"],
        train_qp=cfg.get("train_qp"),
        backbone=sizes.get(vision_config.out_hidden_size),
        vision_output_size=vision_config.out_hidden_size,
        start_layer_index=cfg.get("start_layer_index", 2),
    )
    for key, value in expected.items():
        if key in meta and str(meta[key]).lower() != str(value).lower():
            raise ValueError(f"Checkpoint {key}={meta[key]} does not match requested {value}")
    adapter = Adapter(vision_config, cfg["codec"], cfg["adapter_type"] == "adaptive")
    adapter.load_state_dict(state, strict=True)
    return adapter.eval().requires_grad_(False).to(device)


class Pipeline:
    """One Qwen model and one explicitly selected operating point."""

    def __init__(self, cfg, *, model=None, processor=None):
        self.cfg = dict(cfg)
        validate(cfg)
        self.device = torch.device(cfg["device"])
        self.codec = self.adapter = None
        if cfg["adapter_type"] != "uncompressed":
            self.codec = load_codec(cfg["codec"], cfg["codec_path"], self.device)
        if model is None:
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                cfg["qwen_path"],
                dtype="auto",
                device_map=self.device,
                attn_implementation=cfg.get("attn_implementation", "sdpa"),
            )
        self.model = model.eval()
        self.processor = processor or AutoProcessor.from_pretrained(cfg["qwen_path"])
        if cfg["adapter_type"] not in {"uncompressed", "recon"}:
            self.adapter = load_adapter(cfg, model.config.vision_config, self.device)

    @torch.inference_mode()
    def generate(self, image, prompt, gen_kwargs, *, bitstream=False):
        """Use an already cropped 256x256 PIL image. BPP is estimated unless bitstream=True."""
        if image.size != (256, 256):
            raise ValueError("Apply evaluation.common.prepare_image first")
        cfg = self.cfg
        if bitstream and (self.codec is None or cfg["codec"] != "rt"):
            raise ValueError("Bitstream mode requires DCVC-RT")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        context = nullcontext()
        result = dict(bpp=None, psnr=None)
        if self.codec is not None:
            rgb = to_tensor(image).unsqueeze(0).to(self.device)
            qp = cfg["qp"]
            if bitstream:
                out = rt_roundtrip(self.codec, rgb, qp)
                result["bytes"] = len(out["bit_stream"])
            else:
                out = codec_forward(self.codec, cfg["codec"], rgb, qp)
            result.update(bpp=float(out["bpp"]), psnr=float(out["psnr"]))
            recon = out["x_hat"]
            if self.adapter is None:
                recon = recon.clamp(0, 1)
            pixels, grid = prepare_qwen_inputs(self.processor, recon)
            if not torch.equal(grid.to(self.device), inputs["image_grid_thw"]):
                raise ValueError("Reconstructed token grid differs from the prompt")
            inputs["pixel_values"] = pixels.to(self.device)
            if self.adapter is not None:
                tokens, _, _ = self.adapter(out["y_hat"], grid, qp)
                # Transformers expands image inputs for beam search.
                beams = gen_kwargs.get("num_beams", 1)
                context = injection(
                    self.model.base_model.visual,
                    cfg.get("start_layer_index", 2),
                    tokens.repeat(beams, 1),
                    cfg.get("alpha", 0.1),
                )
        with context:
            generated = self.model.generate(**inputs, **gen_kwargs)
        answer = generated[:, inputs["input_ids"].shape[1] :]
        result["text"] = self.processor.batch_decode(
            answer, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()
        return result
