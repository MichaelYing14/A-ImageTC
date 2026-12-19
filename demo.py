"""Ask Qwen3-VL a question about one image with optional token communication."""

import argparse
import json
from pathlib import Path

from PIL import Image

from evaluation.options import add_model_options, model_config
from evaluation.common import prepare_image
from models.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/eval/mme.yaml"))
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", default="Describe this image in one sentence.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--bitstream", action="store_true", help="Measure a real DCVC-RT payload")
    add_model_options(parser)
    args = parser.parse_args()
    cfg = model_config(args)
    with Image.open(args.image) as image:
        rgb = prepare_image(image)
    answer = Pipeline(cfg).generate(
        rgb,
        args.prompt,
        dict(do_sample=False, num_beams=1, max_new_tokens=args.max_new_tokens),
        bitstream=args.bitstream,
    )
    print(json.dumps(answer, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
