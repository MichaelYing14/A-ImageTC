"""Shared image and prompt processing for evaluation."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class Sample:
    key: str
    image: Path
    prompt: str
    target: str | tuple[str, ...]


def prepare_image(image: Image.Image) -> Image.Image:
    """Resize the shorter edge to 256 and take the center square."""
    from torchvision.transforms import functional as TF

    return TF.center_crop(TF.resize(image.convert("RGB"), 256), 256)


def yes_no(question: str) -> str:
    return (
        "You are given an image and a yes/no question.\n"
        "Answer the question based only on the image.\n"
        "Reply with ONLY one word: yes or no.\n\n"
        f"Question: {question}\n"
    )
