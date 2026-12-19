"""CPU training tests with small, randomly initialized Qwen and SigLIP2 blocks."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
import yaml
from transformers import Qwen2VLImageProcessorFast
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.siglip2.configuration_siglip2 import Siglip2VisionConfig

from models.adapter import Adapter
from models.pooling import MAP_Head
from models.vision import TrainingVision
from training.dataset import imagenet_splits
from training.losses import SigLIPPairwiseSigmoidLoss, adapter_loss
from training.trainer import Trainer, train, validate


class TinyCodec(nn.Module):
    """Match the two latent channel counts without loading pretrained assets."""

    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv2d(3, channels, 16, stride=16)
        self.qps = []

    def forward(self, images, qp=None):
        self.qps.append(qp)
        y = self.proj(images)
        likelihood = y.new_full((len(images), 1), 0.5)
        return {
            "x_hat": images * 0.9,
            "y_hat": y,
            "likelihoods": {"y": likelihood, "z": likelihood},
        }


def make_trainer(name):
    file = Path(__file__).resolve().parents[1] / "configs" / "train" / f"{name}.yaml"
    config = yaml.safe_load(file.read_text())
    config["device"] = "cpu"
    validate(config)
    vc = Qwen3VLVisionConfig(
        depth=3,
        hidden_size=16,
        num_heads=2,
        intermediate_size=32,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
        out_hidden_size=16,
    )
    vision = TrainingVision(vc)
    codec = TinyCodec(320 if config["codec"] == "elic" else 256)
    adapter = Adapter(vc, codec=config["codec"], adaptive=config["adapter_type"] == "adaptive")
    head = MAP_Head(
        Siglip2VisionConfig(hidden_size=16, num_attention_heads=2, intermediate_size=32)
    )
    processor = SimpleNamespace(
        image_processor=Qwen2VLImageProcessorFast(
            patch_size=16,
            temporal_patch_size=2,
            do_resize=False,
        )
    )
    return Trainer(
        config, codec, vision, processor, adapter, head, F.normalize(torch.randn(16, 3), dim=0)
    )


class TestTraining(unittest.TestCase):
    def test_four_modes(self):
        for mode in ("dcvc_rt_fixed", "elic_fixed", "bridge", "dcvc_rt_adaptive"):
            with self.subTest(mode=mode), TemporaryDirectory() as d:
                torch.manual_seed(7)
                trainer = make_trainer(mode)
                loader = [(torch.rand(2, 3, 32, 32), torch.tensor([1, 2]))]
                old = trainer.adapter.proj.weight.detach().clone()
                metrics = trainer.run_epoch(loader, 50, training=True)
                self.assertGreater(metrics["alignment"], 0.0)
                self.assertEqual("pre_merger" in metrics, mode == "elic_fixed")
                self.assertFalse(torch.equal(old, trainer.adapter.proj.weight))
                for frozen in (trainer.codec, trainer.vision):
                    self.assertTrue(all(p.grad is None for p in frozen.parameters()))
                self.assertTrue(any(p.grad is not None for p in trainer.head.parameters()))
                self.assertEqual(trainer.siglip.t_prime.grad is None, mode == "bridge")
                if trainer.adaptive:
                    self.assertEqual(trainer.codec.qps[0].shape, (2,))
                    trainer.run_epoch(loader, 50, training=False)
                    self.assertEqual([int(qp) for qp in trainer.codec.qps[1:]], list(range(5)))

                path = Path(d) / "train.pt"
                trainer.save(path, 50)
                expected_rng = torch.rand(3)
                resumed = make_trainer(mode)
                self.assertEqual(resumed.restore(path, resume=True), 51)
                torch.testing.assert_close(expected_rng, torch.rand(3))
                torch.testing.assert_close(
                    trainer.adapter.state_dict(), resumed.adapter.state_dict()
                )
                torch.testing.assert_close(trainer.head.state_dict(), resumed.head.state_dict())
                torch.testing.assert_close(
                    trainer.optimizer.state_dict(), resumed.optimizer.state_dict()
                )
                resumed.run_epoch(loader, 51, training=True)

    def test_transfer_to_adaptive(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "fixed.pt"
            fixed, adaptive = make_trainer("dcvc_rt_fixed"), make_trainer("dcvc_rt_adaptive")
            fixed.save(path, 40)
            with self.assertRaisesRegex(ValueError, "adapter_type"):
                adaptive.restore(path, resume=True)
            self.assertEqual(adaptive.restore(path, resume=False), 41)
            y = torch.randn(2, 256, 2, 2)
            grid = torch.tensor([[1, 2, 2]] * 2)
            original = fixed.adapter(y, grid)[0]
            film_output = adaptive.adapter(y, grid, qp=torch.tensor([0, 4]))[0]
            torch.testing.assert_close(original, film_output)

    def test_siglip_and_ramps(self):
        labels = torch.tensor([1, 1, 0])
        embeddings = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        loss = SigLIPPairwiseSigmoidLoss()
        actual = loss(embeddings, embeddings, labels)
        # Five same-class pairs have logit zero. Four negatives have logit -10.
        expected = 5 * F.softplus(torch.tensor(0.0)) + 4 * F.softplus(torch.tensor(-10.0))
        torch.testing.assert_close(expected, actual)
        for epoch, scale in [(0, 0), (3, 0), (6, 3 / 7), (10, 1), (45, 1)]:
            result = adapter_loss(
                embeddings,
                embeddings,
                embeddings,
                embeddings[:2].T,
                labels,
                loss,
                epoch,
                before_merger=embeddings,
                teacher_before_merger=embeddings + 1,
            )
            expected = scale * 1e-3 * result["alignment"] + (5e-5 if epoch == 45 else 0)
            torch.testing.assert_close(expected, result["loss"])

    def test_local_training_and_continuation(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for split in ("train", "val"):
                for i in range(3):
                    folder = root / split / f"class{i}"
                    folder.mkdir(parents=True)
                    Image.new("RGB", (256, 256), color=(80 * i, 35, 120)).save(folder / "x.png")

            def small_model(config):
                model = make_trainer("dcvc_rt_fixed")
                model.config = config
                return model

            cfg = make_trainer("dcvc_rt_fixed").config
            cfg.update(
                data_dir=d,
                output_dir=str(root / "output_{train_qp}"),
                batch_size=2,
                num_subsets=1,
                epochs=1,
                num_workers=0,
            )
            output = root / "output_2"
            with patch.object(Trainer, "from_config", side_effect=small_model):
                train(cfg)
                with self.assertRaises(FileExistsError):
                    train(cfg)
                train({**cfg, "epochs": 2, "resume": output / "last_adapter.pt"})
            self.assertEqual(len((output / "metrics.jsonl").read_text().splitlines()), 2)
            checkpoint = torch.load(output / "last_adapter.pt", weights_only=True)
            self.assertEqual(checkpoint["epoch"], 1)

    def test_splits(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for split in ("train", "val"):
                folder = root / split / "n0001"
                folder.mkdir(parents=True)
                for i in range(5):
                    Image.new("RGB", (350, 280)).save(folder / f"{i}.png")
            subsets, val = imagenet_splits(root, 2)
            self.assertEqual([len(subset) for subset in subsets], [3, 2])
            self.assertEqual(val[0][0].shape, (3, 256, 256))
            self.assertEqual(sorted(subsets[0].indices + subsets[1].indices), list(range(5)))
