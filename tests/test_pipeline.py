"""Checkpoint identity, FiLM initialization and hook lifetime."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from safetensors.torch import save_file
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

from models.adapter import Adapter
from models.pipeline import load_adapter, validate
from models.vision import TrainingVision, injection


def vision_config():
    return Qwen3VLVisionConfig(
        depth=3,
        hidden_size=16,
        num_heads=2,
        intermediate_size=32,
        num_position_embeddings=16,
        deepstack_visual_indexes=[1],
        out_hidden_size=16,
    )


class TestPipeline(unittest.TestCase):
    def test_train_qp_is_independent(self):
        cfg = dict(codec="rt", adapter_type="fixed", qp=0, train_qp=2, codec_path="rt")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.safetensors"
            cfg.update(adapter_path=str(path))
            validate(cfg)
            config = vision_config()
            source = Adapter(config)
            save_file(
                source.state_dict(),
                path,
                metadata={"codec": "rt", "adapter_type": "fixed", "train_qp": "2"},
            )
            model = load_adapter(cfg, config, "cpu")
            torch.testing.assert_close(source.proj.weight, model.proj.weight)
            for key, mismatch in [("train_qp", 0), ("adapter_type", "bridge"), ("codec", "elic")]:
                with self.assertRaisesRegex(ValueError, key):
                    load_adapter({**cfg, key: mismatch}, config, "cpu")

    def test_film_identity(self):
        config = vision_config()
        fixed, adaptive = Adapter(config), Adapter(config, adaptive=True)
        adaptive.load_state_dict(fixed.state_dict(), strict=False)
        grid = torch.tensor([[1, 2, 2], [1, 2, 2]])
        latent = torch.randn(2, 256, 2, 2)
        torch.testing.assert_close(fixed(latent, grid)[0], adaptive(latent, grid, [0, 4])[0])
        with self.assertRaises(ValueError):
            adaptive(latent, grid, 5)

    def test_hook_cleanup(self):
        model = TrainingVision(vision_config())
        hidden = torch.ones(4, 16)
        context = {
            "cu_seqlens": torch.tensor([0, 4], dtype=torch.int32),
            "position_embeddings": (torch.ones(4, 8), torch.zeros(4, 8)),
        }
        original = model.blocks[2](hidden, **context)
        tokens = torch.ones_like(hidden).bfloat16()
        with injection(model, 2, tokens, 0.1) as boundary:
            model.blocks[2](hidden, **context)
            torch.testing.assert_close(boundary[0], hidden + 0.1 * tokens, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "shapes"):
            with injection(model, 2, tokens[:3]):
                model.blocks[2](hidden, **context)
        torch.testing.assert_close(model.blocks[2](hidden, **context), original)

    def test_configuration_guards(self):
        validate({"adapter_type": "uncompressed"})
        cfg = dict(
            codec="elic",
            adapter_type="fixed",
            qp=2,
            train_qp=1,
            codec_path="d1_2.pth.tar",
            adapter_path="fixed",
        )
        validate(cfg)
        for key, value in [("qp", 0), ("qp", 3), ("train_qp", 0), ("adapter_type", "adaptive")]:
            with self.assertRaises(ValueError):
                validate({**cfg, key: value})
