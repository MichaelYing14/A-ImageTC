"""Evaluate a single model, benchmark and operating point."""

import argparse
import json
from pathlib import Path

from evaluation.options import add_model_options, model_config
from evaluation.runner import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, help="Maximum questions, rounded up to pairs for MME")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--data-root")
    add_model_options(parser)
    args = parser.parse_args()
    cfg = model_config(args)
    output = args.output or Path("outputs/eval") / cfg["benchmark"]
    metrics = evaluate(cfg, output, limit=args.limit, resume=args.resume)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
