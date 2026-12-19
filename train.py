"""Train a Qwen3-VL adapter from a YAML experiment configuration."""

import argparse

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--train-qp", type=int)
    parser.add_argument("--device")
    for flag in ("output-dir", "qwen-path", "qwen-vision-path", "codec-path", "data-dir"):
        parser.add_argument("--" + flag)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int, help="Exclusive upper epoch bound")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--init-checkpoint", help="Full adapter checkpoint for transfer")
    checkpoint.add_argument("--resume", help="Full checkpoint of the same run")
    args = vars(parser.parse_args())
    with open(args.pop("config"), encoding="utf-8") as source:
        config = yaml.safe_load(source)
    config.update({k: v for k, v in args.items() if v is not None})
    if args["resume"]:
        config["init_checkpoint"] = None

    from training.trainer import train

    train(config)


if __name__ == "__main__":
    main()
