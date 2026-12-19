"""CPU tests for scoring, result isolation and model selection."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

import evaluate as cli
from evaluation import coco, mme, pope, seedbench
from evaluation.common import Sample
from evaluation.runner import evaluate


class FakePipeline:
    def generate(self, image, prompt, gen_kwargs):
        assert image.size == (256, 256) and image.mode == "RGB"
        assert "yes or no" in prompt
        return {"text": "yes", "bpp": 0.2, "psnr": 30}


class EvaluationTests(unittest.TestCase):
    def test_parsers(self):
        self.assertEqual(mme.parse("Yes."), "yes")
        self.assertEqual(mme.parse("Answer: no"), "other")
        self.assertEqual(pope.parse("Answer: no"), "no")
        self.assertIsNone(pope.parse("nobody"))
        self.assertEqual(seedbench.parse("The answer is (D)."), "D")
        self.assertIsNone(seedbench.parse("AB"))

    def test_mme_pairs(self):
        items = [
            Sample(f"count::{i // 2}::{i % 2}", Path(f"{i // 2}.jpg"), "", answer)
            for i, answer in enumerate(["yes", "no", "yes", "no"])
        ]
        result = mme.score(items, ["yes", "No.", "yes", "other"])
        self.assertEqual(result["total_score"], 125.0)
        with self.assertRaises(ValueError):
            mme.score(items[:1], ["yes"])

    def test_seed_duplicate_question(self):
        row = {
            "question_id": 10,
            "data_type": "image",
            "data_id": "foo.jpg",
            "question": "Color?",
            "answer": "A",
            "choice_a": "red",
            "choice_b": "blue",
            "choice_c": "black",
            "choice_d": "white",
        }
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "SeedBench"
            folder.mkdir()
            (folder / "SEED-Bench.json").write_text(
                json.dumps({"questions": [dict(row, question_type_id=i) for i in (3, 9)]})
            )
            items = list(seedbench.samples(Path(directory)))
            self.assertEqual(len(items), 1)
            self.assertEqual(seedbench.score(items, ["A"])["accuracy"], 1.0)

    def test_coco_split(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "COCO"
            (folder / "annotations").mkdir(parents=True)
            (folder / "annotations/captions_val2014.json").write_text(
                json.dumps(
                    {
                        "images": [{"id": 17, "file_name": "image.jpg"}],
                        "annotations": [{"image_id": 17, "caption": "A cat."}],
                    }
                )
            )
            (folder / "dataset_coco.json").write_text(
                json.dumps(
                    {
                        "images": [{"cocoid": 17, "split": "test"}, {"cocoid": 18, "split": "val"}],
                    }
                )
            )
            items = list(coco.samples(Path(directory)))
            self.assertEqual([i.target for i in items], [("A cat.",)])

    def test_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "POPE").mkdir()
            (root / "COCO/val2014").mkdir(parents=True)
            Image.new("L", (200, 300)).save(root / "COCO/val2014/test.jpg")
            (root / "POPE/coco_pope_popular.json").write_text(
                json.dumps(
                    {
                        "image": "test.jpg",
                        "text": "A question?",
                        "label": "yes",
                        "question_id": 1,
                    }
                )
            )
            cfg = dict(benchmark="pope", data_root=str(root), adapter_type="fixed", qp=2, gen_kwargs={})
            result = evaluate(cfg, root / "out", pipeline=FakePipeline(), limit=1)
            self.assertEqual(result["accuracy"], 1.0)
            self.assertEqual(result["bpp"], 0.2)
            self.assertEqual(evaluate(cfg, root / "out", limit=1, resume=True), result)
            with self.assertRaises(FileExistsError):
                evaluate(dict(cfg, qp=3), root / "out", limit=1, resume=True)

    def test_cli_qp_override_keeps_selected_adapter(self):
        config = Path(__file__).resolve().parents[1] / "configs/eval/mme.yaml"
        argv = ["evaluate.py", "--config", str(config), "--qp", "4"]
        with patch("sys.argv", argv), patch.object(cli, "evaluate", return_value={}) as run:
            cli.main()
        cfg = run.call_args.args[0]
        self.assertEqual((cfg["qp"], cfg["train_qp"]), (4, 2))
        self.assertEqual(cfg["adapter_path"], "checkpoints/8b/rt_fixed_qp2.safetensors")
        with patch("sys.argv", argv + ["--train-qp", "3"]), self.assertRaises(ValueError):
            cli.main()

    def test_baselines_clear_adapter_settings(self):
        config = Path(__file__).resolve().parents[1] / "configs/eval/coco.yaml"
        for method in ("recon", "uncompressed"):
            argv = ["evaluate.py", "--config", str(config), "--adapter-type", method]
            with patch("sys.argv", argv), patch.object(cli, "evaluate", return_value={}) as run:
                cli.main()
            cfg = run.call_args.args[0]
            self.assertIsNone(cfg["adapter_path"])
            self.assertIsNone(cfg["train_qp"])
            self.assertEqual(cfg["codec"], "rt" if method == "recon" else None)
            self.assertEqual(cfg["qp"], 2 if method == "recon" else None)

    def test_elic_cross_qp(self):
        config = Path(__file__).resolve().parents[1] / "configs/eval/pope.yaml"
        argv = [
            "evaluate.py", "--config", str(config),
            "--codec", "elic", "--qp", "4", "--train-qp", "1",
            "--adapter-path", "checkpoints/8b/elic_fixed_qp1.safetensors",
        ]
        with patch("sys.argv", argv), self.assertRaisesRegex(ValueError, "codec-path"):
            cli.main()
        argv.extend(["--codec-path", "checkpoints/elic/d1_4.pth.tar"])
        with patch("sys.argv", argv), patch.object(cli, "evaluate", return_value={}) as run:
            cli.main()
        cfg = run.call_args.args[0]
        self.assertEqual((cfg["qp"], cfg["train_qp"]), (4, 1))
        self.assertEqual(cfg["codec_path"], "checkpoints/elic/d1_4.pth.tar")
        self.assertEqual(cfg["adapter_path"], "checkpoints/8b/elic_fixed_qp1.safetensors")
