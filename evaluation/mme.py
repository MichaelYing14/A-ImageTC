"""MME paired question evaluation."""

from collections import defaultdict
from itertools import batched

from .common import Sample, yes_no

GROUPS = {
    "Perception": (
        "existence",
        "count",
        "position",
        "color",
        "posters",
        "celebrity",
        "scene",
        "landmark",
        "artwork",
        "OCR",
    ),
    "Cognition": (
        "commonsense_reasoning",
        "numerical_calculation",
        "text_translation",
        "code_reasoning",
    ),
}


def samples(root):
    for tasks in GROUPS.values():
        for task in tasks:
            folder = root / "MME_Benchmark" / task
            annotations = folder / "questions_answers_YN"
            if annotations.is_dir():
                images = folder / "images"
            else:
                annotations = images = folder
            files = sorted(p for p in annotations.iterdir() if p.suffix.lower() == ".txt")
            if not files:
                raise ValueError(f"No questions in {annotations}")
            by_stem = {
                p.stem: p for p in images.iterdir() if p.suffix.lower() in {".jpeg", ".jpg", ".png"}
            }
            for path in files:
                try:
                    text = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    text = path.read_text(encoding="latin-1")
                lines = [line.strip() for line in text.splitlines() if line.strip()]
                if len(lines) != 2:
                    raise ValueError(f"Expected two questions per image in {path}")
                if path.stem not in by_stem:
                    raise FileNotFoundError(f"No image for {path}")
                for index, line in enumerate(lines):
                    question, answer = line.split("\t")
                    target = answer.strip().lower()
                    if not question.strip() or target not in {"yes", "no"}:
                        raise ValueError(f"Invalid annotation in {path}")
                    yield Sample(
                        f"{task}::{path.stem}::{index}",
                        by_stem[path.stem],
                        yes_no(question.strip()),
                        target,
                    )


def parse(text):
    prefix = text.strip().lower()[:4]
    return next((v for v in ("yes", "no") if v in prefix), "other")


def score(items, predictions):
    pairs = defaultdict(list)
    for pair in batched(zip(items, predictions, strict=True), 2):
        if len(pair) != 2 or pair[0][0].image != pair[1][0].image:
            raise ValueError("MME requires two adjacent questions per image")
        task = pair[0][0].key.split("::")[0]
        pairs[task].append(sum(sample.target == parse(text) for sample, text in pair))

    details = {}
    for task, hits in pairs.items():
        acc = sum(hits) / (2 * len(hits))
        acc_plus = hits.count(2) / len(hits)
        details[task] = dict(acc=acc, acc_plus=acc_plus, task_score=(acc + acc_plus) * 100)
    groups = {
        group: sum(details[t]["task_score"] for t in tasks if t in details)
        for group, tasks in GROUPS.items()
    }
    return dict(total_score=sum(groups.values()), eval_type_scores=groups, per_task=details)
