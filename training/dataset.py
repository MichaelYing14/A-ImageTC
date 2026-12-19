"""ImageNet data for adapter training."""

from pathlib import Path

import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder


def imagenet_splits(data_dir, num_subsets):
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(256),
            transforms.ToTensor(),
        ]
    )
    train = ImageFolder(Path(data_dir) / "train", transform=transform)
    val = ImageFolder(Path(data_dir) / "val", transform=transform)
    if train.class_to_idx != val.class_to_idx:
        raise ValueError("ImageNet train and val folders must have the same class names")
    if not 1 <= num_subsets <= len(train):
        raise ValueError("num_subsets must be between 1 and the training set size")

    # Recreate the partition before restoring the RNG saved at an epoch boundary.
    size, extra = divmod(len(train), num_subsets)
    sizes = [size + int(i < extra) for i in range(num_subsets)]
    subsets = torch.utils.data.random_split(train, sizes)
    return subsets, val
