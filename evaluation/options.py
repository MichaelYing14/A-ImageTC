"""Shared CLI choices for one demo or benchmark run."""

import yaml


def add_model_options(parser):
    parser.add_argument(
        "--adapter-type", choices=("fixed", "adaptive", "bridge", "recon", "uncompressed")
    )
    parser.add_argument("--codec", choices=("rt", "elic"))
    parser.add_argument("--qp", type=int, help="Codec operating point at inference")
    parser.add_argument("--train-qp", type=int, help="Training QP of the selected adapter")
    for flag in ("adapter-path", "codec-path", "qwen-path", "device"):
        parser.add_argument("--" + flag)


def model_config(args):
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    changes = set()
    for key in (
        "qp",
        "train_qp",
        "codec",
        "codec_path",
        "adapter_type",
        "adapter_path",
        "qwen_path",
        "device",
        "data_root",
    ):
        value = getattr(args, key, None)
        if value is not None and value != cfg.get(key):
            cfg[key] = value
            changes.add(key)

    method = cfg["adapter_type"]
    if method in {"uncompressed", "recon", "adaptive"}:
        cfg["train_qp"] = None
    if method in {"uncompressed", "recon"}:
        cfg["adapter_path"] = None
    elif changes.intersection({"adapter_type", "codec", "train_qp"}) and not args.adapter_path:
        raise ValueError(
            "Set --adapter-path explicitly when switching adapter, codec or training QP"
        )
    if method == "uncompressed":
        cfg.update(codec=None, codec_path=None, qp=None)
    elif not args.codec_path and (
        "codec" in changes or (cfg["codec"] == "elic" and "qp" in changes)
    ):
        raise ValueError("Set --codec-path when switching codec or ELIC quality level")
    return cfg
