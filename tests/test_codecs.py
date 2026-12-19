"""Codec checks. Optional integration tests take explicit local checkpoints."""

import importlib.util
import os
import unittest

import torch

from models.codecs import codec_forward, load_codec, rt_roundtrip
from models.codecs.dcvc_rt import DMCI


class TestCodecs(unittest.TestCase):
    def test_estimate_and_rgb_ranges(self):
        class KnownRate:
            def __call__(self, images, qp=None):
                self.input = images
                # 16 bits for y and 32 bits for z in each 16 x 16 image.
                probs = images.new_full((2, 16), 0.5 - 1e-5)
                return {
                    "x_hat": torch.zeros_like(images),
                    "y_hat": images,
                    "likelihoods": {"y": probs, "z": probs - 0.25},
                }

        codec = KnownRate()
        images = torch.rand(2, 3, 16, 16)
        rt = codec_forward(codec, "rt", images, torch.tensor([0, 4]))
        torch.testing.assert_close(codec.input, 2 * images - 1)
        torch.testing.assert_close(rt["x_hat"], torch.full_like(images, 0.5))
        self.assertAlmostEqual(rt["bpp"].item(), 48 / 256)
        elic = codec_forward(codec, "elic", images, 1)
        torch.testing.assert_close(codec.input, images)
        torch.testing.assert_close(elic["x_hat"], torch.zeros_like(images))
        self.assertAlmostEqual(elic["bpp"].item(), 48 / 256)

    def test_invalid_qp(self):
        for codec, qp in [
            ("rt", -1),
            ("rt", 5),
            ("rt", 2.5),
            ("rt", [0, 2, 3]),
            ("elic", 0),
            ("elic", [1, 2]),
        ]:
            with self.subTest(qp=qp), self.assertRaises(ValueError):
                codec_forward(None, codec, torch.zeros(2, 3, 32, 32), qp)

    @unittest.skipUnless(
        importlib.util.find_spec("aimage_rans"),
        "Build the optional rANS extension to exercise real bitstreams",
    )
    def test_rans_roundtrip(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(41)
            model = DMCI().eval()
            images = torch.rand(1, 3, 64, 64)
        for qp in (0, 4):
            with self.subTest(qp=qp):
                actual = rt_roundtrip(model, images, qp)
                stream = actual["bit_stream"]
                self.assertIsInstance(stream, bytes)
                self.assertGreater(len(stream), 0)
                self.assertAlmostEqual(actual["bpp"].item(), 8 * len(stream) / (64 * 64))
                # With these small activations, no int8 residuals saturate.
                expected = codec_forward(model, "rt", images, qp)
                torch.testing.assert_close(actual["y_hat"], expected["y_hat"], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(actual["x_hat"], expected["x_hat"].clamp(0, 1))
                self.assertEqual(stream, rt_roundtrip(model, images, qp)["bit_stream"])

    def _check_asset(self, codec, checkpoint, qp, channels):
        model = load_codec(codec, checkpoint, "cpu")
        self.assertFalse(model.training)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        images = torch.rand(2, 3, 256, 256)
        out = codec_forward(model, codec, images, qp)
        self.assertEqual(out["x_hat"].shape, images.shape)
        self.assertEqual(out["y_hat"].shape, (len(images), channels, 16, 16))
        for key in ("bpp", "psnr"):
            self.assertTrue(torch.isfinite(out[key]).item())
            self.assertGreater(out[key].item(), 0)

    @unittest.skipUnless(os.environ.get("AIMAGETC_RT"), "Provide AIMAGETC_RT to load RGB DCVC-RT")
    def test_rt_checkpoint(self):
        self._check_asset("rt", os.environ["AIMAGETC_RT"], torch.tensor([0, 4]), 256)

    @unittest.skipUnless(os.environ.get("AIMAGETC_ELIC"), "Provide AIMAGETC_ELIC to load d1_1")
    def test_elic_checkpoint(self):
        self._check_asset("elic", os.environ["AIMAGETC_ELIC"], 1, 320)
