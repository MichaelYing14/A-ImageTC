"""COCO-POPE popular split."""

import json
import re

from .common import Sample, yes_no


def samples(root):
    with (root / "POPE/coco_pope_popular.json").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["label"] not in {"yes", "no"}:
                raise ValueError(f"Invalid POPE label for {row['question_id']}")
            yield Sample(
                str(row["question_id"]),
                root / "COCO/val2014" / row["image"],
                yes_no(row["text"]),
                row["label"],
            )


def parse(text):
    answer = text.strip().upper()
    if answer in {"Y", "TRUE"}:
        return "yes"
    if answer in {"N", "FALSE"}:
        return "no"
    match = re.search(r"\b(YES|NO)\b", answer)
    return match.group().lower() if match else None


def score(items, predictions):
    correct = sum(s.target == parse(t) for s, t in zip(items, predictions, strict=True))
    return dict(correct=correct, accuracy=correct / len(items))
