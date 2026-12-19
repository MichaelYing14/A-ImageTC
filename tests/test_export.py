"""Check the public artifact boundary with small synthetic state dictionaries."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from safetensors import safe_open
import torch

from tools.export_weights import export_weights


class TestExport(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.checkpoint = Path(scratch.name) / "train.pt"
        self.output = Path(scratch.name) / "weights" / "model.safetensors"
        self.fixture = {
            "epoch": 12,
            "adapter_state_dict": {"module.proj.weight": torch.randn(256, 4).t()},
            "optimizer_state_dict": {"private": torch.rand(2)},
            "map_head_state_dict": {"private": torch.rand(3)},
            "siglip_loss_state_dict": {"private": torch.rand(4)},
            "work_dir": "private",
        }
        self.options = dict(codec="rt", backbone="8b", adapter_type="fixed", train_qp=0)

    def _export(self):
        torch.save(self.fixture, self.checkpoint)
        return export_weights(self.checkpoint, self.output, **self.options)

    def test_fixed_and_bridge(self):
        for kind in ("fixed", "bridge"):
            with self.subTest(kind=kind):
                self.options["adapter_type"] = kind
                self.output = self.output.with_name(f"{kind}.safetensors")
                digest = self._export()
                with safe_open(self.output, framework="pt") as weights:
                    self.assertEqual(weights.keys(), ["proj.weight"])
                    self.assertEqual(
                        weights.metadata(),
                        dict(
                            codec="rt", backbone="8b", epoch="12", adapter_type=kind, train_qp="0"
                        ),
                    )
                    torch.testing.assert_close(
                        weights.get_tensor("proj.weight"),
                        self.fixture["adapter_state_dict"]["module.proj.weight"],
                        rtol=0,
                        atol=0,
                    )
                self.assertEqual(digest["size_bytes"], self.output.stat().st_size)
                self.assertEqual(
                    digest["sha256"], hashlib.sha256(self.output.read_bytes()).hexdigest()
                )
                before = self.output.read_bytes()
                with self.assertRaises(FileExistsError):
                    self._export()
                self.assertEqual(before, self.output.read_bytes())

    def test_adaptive(self):
        self.options.update(adapter_type="adaptive", train_qp=None)
        self.fixture["adapter_state_dict"]["qp_embed.weight"] = torch.randn(5, 4)
        self._export()
        with safe_open(self.output, framework="pt") as weights:
            self.assertNotIn("train_qp", weights.metadata())
            self.assertIn("qp_embed.weight", weights.keys())

    def test_elic(self):
        self.options.update(codec="elic", train_qp=1)
        self.fixture["adapter_state_dict"]["module.proj.weight"] = torch.randn(4, 320)
        self._export()
        with safe_open(self.output, framework="pt") as weights:
            self.assertEqual(weights.metadata()["codec"], "elic")

    def test_codec_only(self):
        self.options = dict(codec="rt", codec_only=True)
        self.fixture["state_dict"] = {
            "module.q_scale_enc": torch.rand(5),
            "q_scale_dec": torch.rand(5),
        }
        self._export()
        with safe_open(self.output, framework="pt") as weights:
            self.assertEqual(weights.metadata(), {"codec": "rt", "epoch": "12"})
            self.assertEqual(set(weights.keys()), {"q_scale_enc", "q_scale_dec"})

    def test_reject_mislabeled_source(self):
        for key, value in (
            ("train_qp", 2),
            ("codec", "elic"),
            ("adapter_type", "bridge"),
            ("backbone", "32b"),
            ("vision_output_size", 5120),
        ):
            with self.subTest(field=key):
                self.fixture[key] = value
                with self.assertRaises(ValueError):
                    self._export()
                self.assertFalse(self.output.exists())
                del self.fixture[key]

    def test_invalid_combinations(self):
        original = self.options.copy()
        for params in (
            dict(adapter_type="adaptive"),
            dict(codec="elic"),
            dict(train_qp=5),
            dict(codec_only=True),
            dict(adapter_type="adaptive", train_qp=None),
        ):
            with self.subTest(params=params):
                self.options = {**original, **params}
                with self.assertRaises(ValueError):
                    self._export()
                self.assertFalse(self.output.exists())

    def test_duplicate_prefix(self):
        self.fixture["adapter_state_dict"]["proj.weight"] = torch.randn(4, 256)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self._export()
        self.assertFalse(self.output.exists())
