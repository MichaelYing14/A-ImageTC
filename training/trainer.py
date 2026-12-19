"""Train the fixed-QP, FiLM, ELIC and Qwen3-VL Bridge adapters."""

import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import Qwen3VLProcessor
from transformers.models.siglip2.configuration_siglip2 import Siglip2VisionConfig

from models.adapter import Adapter
from models.codecs import codec_forward, load_codec
from models.pooling import MAP_Head
from models.processor import prepare_qwen_inputs
from models.vision import TrainingVision
from training.dataset import imagenet_splits
from training.losses import SigLIPPairwiseSigmoidLoss, adapter_loss


def validate(config):
    codec, kind, qp = config["codec"], config["adapter_type"], config["train_qp"]
    if codec not in {"rt", "elic"} or kind not in {"fixed", "adaptive", "bridge"}:
        raise ValueError("Use an rt or elic codec and a fixed, adaptive or bridge adapter")
    if codec == "elic" and kind != "fixed":
        raise ValueError("ELIC supports fixed adapters only")
    if kind == "adaptive":
        if qp is not None:
            raise ValueError("Set train_qp to null for adaptive training")
        if not (config.get("init_checkpoint") or config.get("resume")):
            raise ValueError("Adaptive training needs a fixed initialization or an adaptive resume")
    elif type(qp) is not int or not (0 if codec == "rt" else 1) <= qp <= 4:
        raise ValueError("train_qp must be 0–4 for DCVC-RT or 1–4 for ELIC")
    if type(config["start_layer_index"]) is not int or config["start_layer_index"] < 0:
        raise ValueError("start_layer_index must be a nonnegative integer")
    if not math.isfinite(config["alpha"]) or config["alpha"] < 0:
        raise ValueError("alpha must be finite and nonnegative")
    for key in ("epochs", "num_subsets", "batch_size"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")


class Trainer:
    def __init__(self, config, codec, vision, processor, adapter, head, text_table):
        self.config = config
        self.device = torch.device(config["device"])
        self.codec = codec.eval().requires_grad_(False)
        self.vision = vision.eval().requires_grad_(False)
        self.processor = processor
        self.adapter = adapter
        self.head = head
        self.text_table = text_table.detach()
        self.siglip = SigLIPPairwiseSigmoidLoss().to(self.device)
        self.adaptive = config["adapter_type"] == "adaptive"
        self.best = float("inf")
        self.optimizer = torch.optim.AdamW(
            [
                {"params": adapter.parameters()},
                {"params": self.siglip.parameters(), "weight_decay": 0.0},
                {"params": head.parameters()},
            ],
            lr=config["lr"],
            weight_decay=config["weight_decay"],
        )

    @classmethod
    def from_config(cls, config):
        device = torch.device(config["device"])
        codec = load_codec(config["codec"], config["codec_path"], device)
        vision = TrainingVision.from_pretrained(config["qwen_vision_path"], dtype="auto").to(device)
        if config["start_layer_index"] >= vision.config.depth:
            raise ValueError("start_layer_index exceeds the number of vision blocks")
        processor = Qwen3VLProcessor.from_pretrained(config["qwen_path"])
        adapter = Adapter(
            vision.config, codec=config["codec"], adaptive=config["adapter_type"] == "adaptive"
        ).to(device)
        assets = Path(config["assets_dir"])
        head = MAP_Head(Siglip2VisionConfig.from_pretrained(config["siglip2_path"]))
        head.load_state_dict(load_file(assets / "siglip2_vision_map_head.safetensors"))
        table = load_file(assets / "ImageNet_SigLIP2_textEmb.safetensors")["zeroshot_weights"]
        if table.ndim != 2 or table.size(0) != vision.config.hidden_size:
            raise ValueError("Expected a [vision hidden size, number of classes] text table")
        return cls(config, codec, vision, processor, adapter, head.to(device), table.to(device))

    def step(self, images, labels, epoch, qp):
        """Compute one batch. Gradients flow through frozen blocks to the adapter."""
        layer = self.config["start_layer_index"]
        codec = self.config["codec"]
        with torch.no_grad():
            pixels, grid = prepare_qwen_inputs(self.processor, images)
            target, teacher_pre = self.vision.features(pixels, grid, layer)
            decoded = codec_forward(self.codec, codec, images, qp)
            recon, recon_grid = prepare_qwen_inputs(self.processor, decoded["x_hat"])
            if not torch.equal(recon_grid, grid):
                raise ValueError("Teacher and reconstructed image grids differ")

        # FiLM and DCVC-RT must receive the same per-image QP.
        condition = torch.as_tensor(qp, device=images.device) if self.adaptive else None
        tokens, _, _ = self.adapter(decoded["y_hat"], grid, qp=condition)
        boundary, pre = self.vision.features(recon, grid, layer, tokens, self.config["alpha"])
        pooled = self.head(pre.reshape(len(images), -1, pre.shape[-1]))
        metrics = adapter_loss(
            boundary,
            target,
            pooled,
            self.text_table,
            labels,
            self.siglip,
            epoch,
            bridge=self.config["adapter_type"] == "bridge",
            before_merger=pre if codec == "elic" else None,
            teacher_before_merger=teacher_pre,
        )
        return {**metrics, "bpp": decoded["bpp"], "psnr": decoded["psnr"]}

    def run_epoch(self, loader, epoch, *, training):
        for module in (self.adapter, self.head, self.siglip):
            module.train(training)

        totals = defaultdict(float)
        steps = 0
        phase = "train" if training else "val"
        with torch.set_grad_enabled(training):
            for images, labels in tqdm(loader, desc=f"{phase} {epoch}", leave=False, disable=None):
                images = images.to(self.device)
                labels = labels.to(self.device)
                if self.adaptive:
                    qps = (
                        [torch.randint(5, (len(images),), device=self.device)]
                        if training
                        else range(5)
                    )
                else:
                    qps = [self.config["train_qp"]]

                for qp in qps:
                    if training:
                        self.optimizer.zero_grad(set_to_none=True)
                    metrics = self.step(images, labels, epoch, qp)
                    loss = metrics["loss"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss during {phase} at epoch {epoch}")
                    if training:
                        loss.backward()
                        self.optimizer.step()
                    for key, value in metrics.items():
                        totals[key] += float(value.detach() if torch.is_tensor(value) else value)
                    steps += 1
        if steps == 0:
            raise ValueError("No complete training batches. Reduce batch_size or num_subsets")
        return {key: total / steps for key, total in totals.items()}

    def save(self, path, epoch):
        state = {
            "epoch": epoch,
            "codec": self.config["codec"],
            "adapter_type": self.config["adapter_type"],
            "train_qp": self.config["train_qp"],
            "start_layer_index": self.config["start_layer_index"],
            "alpha_value": self.config["alpha"],
            "seed": self.config["seed"],
            "num_subsets": self.config["num_subsets"],
            "vision_output_size": self.vision.config.out_hidden_size,
            "batch_size": self.config["batch_size"],
            "lr": self.config["lr"],
            "weight_decay": self.config["weight_decay"],
            "adapter_state_dict": self.adapter.state_dict(),
            "map_head_state_dict": self.head.state_dict(),
            "siglip_loss_state_dict": self.siglip.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best,
            "rng": torch.get_rng_state(),
        }
        if self.device.type == "cuda":
            state["cuda_rng"] = torch.cuda.get_rng_state(self.device)
        tmp = path.with_suffix(".pt.tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    def restore(self, path, *, resume):
        """Continue an experiment, or initialize a new run from a trained adapter."""
        if str(path).endswith(".safetensors"):
            raise ValueError("Training requires a full .pt checkpoint with the pooling head")
        state = torch.load(path, weights_only=True, map_location="cpu")
        transfer = (
            self.adaptive and not resume and "qp_embed.weight" not in state["adapter_state_dict"]
        )
        for key in ("codec", "adapter_type", "train_qp", "start_layer_index"):
            if transfer and key == "train_qp":
                continue
            expected = "fixed" if transfer and key == "adapter_type" else self.config[key]
            if (resume or key in state) and state.get(key) != expected:
                raise ValueError(f"Incompatible checkpoint {key}, expected {expected}")
        if resume:
            if state["vision_output_size"] != self.vision.config.out_hidden_size:
                raise ValueError("Resume requires the original Qwen3-VL backbone")
            for key in ("seed", "num_subsets", "batch_size", "lr", "weight_decay"):
                if state[key] != self.config[key]:
                    raise ValueError(f"Incompatible checkpoint {key}")
            if state["alpha_value"] != self.config["alpha"]:
                raise ValueError("Incompatible checkpoint alpha")

        if transfer:
            # Leave the new FiLM branch at its identity initialization.
            missing, unexpected = self.adapter.load_state_dict(
                state["adapter_state_dict"], strict=False
            )
            film_keys = {
                k for k in self.adapter.state_dict() if k.startswith(("qp_embed.", "qp_film."))
            }
            if unexpected or set(missing) != film_keys:
                raise ValueError("Fixed checkpoint is incompatible with the adaptive adapter")
        else:
            self.adapter.load_state_dict(state["adapter_state_dict"])
            self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.head.load_state_dict(state["map_head_state_dict"])
        self.siglip.load_state_dict(state["siglip_loss_state_dict"])
        if resume:
            self.best = state["best_val_loss"]
            torch.set_rng_state(state["rng"])
            if self.device.type == "cuda" and "cuda_rng" in state:
                torch.cuda.set_rng_state(state["cuda_rng"], self.device)
        return state["epoch"] + 1


def train(config):
    validate(config)
    config = dict(config)
    for key in ("codec_path", "output_dir"):
        config[key] = config[key].format(train_qp=config["train_qp"])
    output = Path(config["output_dir"])
    resume = config.get("resume")
    if (output / "last_adapter.pt").exists() and not resume:
        raise FileExistsError(
            f"Run exists in {output}. Use --resume or specify another --output-dir"
        )
    torch.manual_seed(config["seed"])
    subsets, val = imagenet_splits(config["data_dir"], config["num_subsets"])
    if len(subsets[-1]) < config["batch_size"]:
        raise ValueError("Reduce batch_size or num_subsets to get a complete training batch")

    trainer = Trainer.from_config(config)
    if len(val.classes) != trainer.text_table.shape[1]:
        raise ValueError("Class count must match the columns of the text table")
    checkpoint = resume or config.get("init_checkpoint")
    start = trainer.restore(checkpoint, resume=bool(resume)) if checkpoint else 0
    if start >= config["epochs"]:
        raise ValueError(f"Set --epochs above {start} to continue from this checkpoint")

    output.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        shuffle=True,
        pin_memory=trainer.device.type == "cuda",
    )
    val_loader = DataLoader(val, **kwargs)
    for epoch in range(start, config["epochs"]):
        loader = DataLoader(subsets[epoch % len(subsets)], drop_last=True, **kwargs)
        metrics = {"epoch": epoch, "train": trainer.run_epoch(loader, epoch, training=True)}
        if not trainer.adaptive or epoch % 5 == 0:
            metrics["val"] = trainer.run_epoch(val_loader, epoch, training=False)
            if epoch >= 40 and metrics["val"]["loss"] < trainer.best:
                trainer.best = metrics["val"]["loss"]
                trainer.save(output / "best_adapter.pt", epoch)

        trainer.save(output / "last_adapter.pt", epoch)
        if epoch % (5 if trainer.adaptive else 10) == 0:
            trainer.save(output / f"checkpoint_epoch_{epoch}.pt", epoch)
        line = json.dumps(metrics)
        print(line, flush=True)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
            print(line, file=log)
