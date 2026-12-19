"""Run one benchmark and save predictions and metrics."""

import json
import math
from itertools import islice
from pathlib import Path
from statistics import fmean

from PIL import Image
from tqdm import tqdm

from . import coco, mme, pope, seedbench
from .common import prepare_image

TASKS = {"mme": mme, "pope": pope, "seedbench": seedbench, "coco": coco}
# Expected number of unique samples per benchmark split.
COUNTS = {"mme": 2374, "pope": 3000, "seedbench": 14232, "coco": 5000}


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def get_samples(task, root, limit=None):
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        if task == "mme":
            limit += limit % 2  # preserve both questions
    items = list(islice(TASKS[task].samples(Path(root)), limit))
    if not items or len({s.key for s in items}) != len(items):
        raise ValueError(f"Empty dataset or duplicate IDs in {task}")
    if limit is None and len(items) != COUNTS[task]:
        raise ValueError(
            f"Expected {COUNTS[task]} {task} items, got {len(items)}. Use --limit to run a subset."
        )
    return items


def _row(result, key, compressed):
    row = {"id": key, "text": result["text"]}
    if not isinstance(row["text"], str):
        raise ValueError(f"Invalid output for {key}")
    if compressed:
        for field in ("bpp", "psnr"):
            row[field] = float(result[field])
            if not math.isfinite(row[field]):
                raise ValueError(f"Non-finite {field} for {key}")
    return row


def load_pipeline(cfg):
    import torch
    from models.pipeline import Pipeline

    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return Pipeline(cfg)


def evaluate(cfg, output, *, pipeline=None, limit=None, resume=False):
    """Save ordered predictions periodically and score them in annotation order."""
    task = cfg["benchmark"]
    items = get_samples(task, cfg["data_root"], limit)
    compressed = cfg["adapter_type"] != "uncompressed"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    settings = output / "settings.json"
    path = output / "predictions.json"
    run = {"config": cfg, "limit": limit}
    rows = []
    if settings.exists():
        if not resume or json.loads(settings.read_text(encoding="utf-8")) != run:
            raise FileExistsError(
                f"Use a new output directory or --resume with identical settings: {output}"
            )
        if path.exists():
            rows = json.loads(path.read_text(encoding="utf-8"))
            if [r["id"] for r in rows] != [s.key for s in items[: len(rows)]]:
                raise ValueError("Saved predictions differ from the selected sample order")
            rows = [_row(row, row["id"], compressed) for row in rows]
    else:
        if path.exists() or (output / "metrics.json").exists():
            raise FileExistsError(f"Results present without settings in {output}")
    if len(rows) < len(items) and pipeline is None:
        pipeline = load_pipeline(cfg)
    if not settings.exists():
        write_json(settings, run)
    for sample in tqdm(items[len(rows) :], initial=len(rows), total=len(items), desc=task):
        with Image.open(sample.image) as source:
            image = prepare_image(source)
        result = pipeline.generate(image, sample.prompt, cfg["gen_kwargs"])
        rows.append(_row(result, sample.key, compressed))
        if len(rows) % 200 == 0:
            write_json(path, rows)
    write_json(path, rows)
    metrics = TASKS[task].score(items, [r["text"] for r in rows])
    metrics.update(total=len(rows), limited=limit is not None)
    if compressed:
        for field in ("bpp", "psnr"):
            metrics[field] = fmean(r[field] for r in rows)
    write_json(output / "metrics.json", metrics)
    return metrics
