"""SEED-Bench image questions with duplicate IDs resolved before scoring."""

import json
import re

from .common import Sample


def samples(root):
    folder = root / "SeedBench"
    data = json.loads((folder / "SEED-Bench.json").read_text(encoding="utf-8"))
    questions = data["questions"] if isinstance(data, dict) else data
    seen = {}
    for row in questions:
        if row["data_type"] != "image" or not 1 <= int(row["question_type_id"]) <= 9:
            continue
        prompt = (
            "You are given an image and a multiple-choice question.\n"
            "Select the best answer.\n"
            "Reply with ONLY one letter: A, B, C, or D.\n\n"
            f"Question: {row['question']}\n"
            + "".join(f"{k}. {row['choice_' + k.lower()]}\n" for k in "ABCD")
        )
        item = Sample(
            str(row["question_id"]), folder / "SEED-Bench-image" / row["data_id"], prompt, row["answer"]
        )
        # The same question appears twice under two categories in this split.
        if item.key in seen:
            if item != seen[item.key]:
                raise ValueError(f"Conflicting SEED-Bench question {item.key}")
            continue
        seen[item.key] = item
        yield item


def parse(text):
    match = re.search(r"\b[ABCD]\b", text.upper())
    return match.group() if match else None


def score(items, predictions):
    correct = sum(s.target == parse(t) for s, t in zip(items, predictions, strict=True))
    return dict(correct=correct, accuracy=correct / len(items))
