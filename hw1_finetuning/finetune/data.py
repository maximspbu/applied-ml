"""EuroSAT loading, semi-supervised splits and augmentation policies."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import v2

CACHE_NAME = "eurosat_uint8.pt"


@dataclass(frozen=True)
class ImageData:
    images: torch.Tensor  # (N, 3, H, W), uint8
    targets: torch.Tensor  # (N,), int64
    class_names: tuple[str, ...]


@dataclass(frozen=True)
class Splits:
    """Indices of the semi-supervised setting.

    ``unlabeled`` images keep their labels in ``ImageData`` only to measure the
    quality of pseudo-labels; training never reads them.
    """

    labeled: np.ndarray
    unlabeled: np.ndarray
    val: np.ndarray
    test: np.ndarray


def load_eurosat(root: Path) -> ImageData:
    """Download EuroSAT RGB (27 000 images 64x64, 10 classes) to ``root/eurosat``, cache as one tensor."""
    cache = root / "eurosat" / CACHE_NAME
    if cache.exists():
        payload = torch.load(cache)
        return ImageData(payload["images"], payload["targets"], tuple(payload["class_names"]))

    dataset = datasets.EuroSAT(root=str(root), download=True)
    to_tensor = v2.PILToTensor()
    images = torch.stack([to_tensor(image) for image, _ in dataset])
    targets = torch.tensor(dataset.targets, dtype=torch.int64)
    torch.save({"images": images, "targets": targets, "class_names": dataset.classes}, cache)
    return ImageData(images, targets, tuple(dataset.classes))


def make_splits(
    targets: torch.Tensor,
    labeled_per_class: int,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> Splits:
    """Stratified test / val split, then ``labeled_per_class`` labeled images per class."""
    y = targets.numpy()
    indices = np.arange(len(y))
    train_val, test = train_test_split(indices, test_size=test_fraction, stratify=y, random_state=seed)
    val_size = val_fraction / (1.0 - test_fraction)
    train, val = train_test_split(train_val, test_size=val_size, stratify=y[train_val], random_state=seed)

    rng = np.random.default_rng(seed)
    labeled = np.concatenate(
        [rng.choice(train[y[train] == c], size=labeled_per_class, replace=False) for c in np.unique(y)]
    )
    unlabeled = np.setdiff1d(train, labeled)
    return Splits(labeled=np.sort(labeled), unlabeled=unlabeled, val=np.sort(val), test=np.sort(test))


class RandomRotate90(torch.nn.Module):
    """Rotation by a random multiple of 90 degrees: satellite images have no "up"."""

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        k = int(torch.randint(0, 4, (1,)))
        return torch.rot90(image, k, dims=(-2, -1))


# Augmentations applied to uint8 images at the native resolution, before resizing.
PIXEL_AUGMENTATIONS: dict[str, Callable[[int], torch.nn.Module]] = {
    "flip": lambda size: v2.Compose([v2.RandomHorizontalFlip(), v2.RandomVerticalFlip()]),
    "rotate90": lambda size: RandomRotate90(),
    "crop": lambda size: v2.RandomResizedCrop(size, scale=(0.6, 1.0), antialias=True),
    "color": lambda size: v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
    "trivial": lambda size: v2.TrivialAugmentWide(),
}
# Augmentations applied to the normalized float tensor.
TENSOR_AUGMENTATIONS: dict[str, Callable[[], torch.nn.Module]] = {
    "erasing": lambda: v2.RandomErasing(p=0.25, scale=(0.02, 0.15)),
}
AUGMENTATIONS: tuple[str, ...] = tuple(PIXEL_AUGMENTATIONS) + tuple(TENSOR_AUGMENTATIONS)


def build_transform(
    augmentations: Sequence[str],
    native_size: int,
    image_size: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> v2.Compose:
    """Augmentations (in the canonical order) + resize to the model input + normalization."""
    unknown = set(augmentations) - set(AUGMENTATIONS)
    if unknown:
        raise ValueError(f"unknown augmentations {sorted(unknown)}, expected some of {AUGMENTATIONS}")

    pixel = [PIXEL_AUGMENTATIONS[name](native_size) for name in PIXEL_AUGMENTATIONS if name in augmentations]
    tensor = [TENSOR_AUGMENTATIONS[name]() for name in TENSOR_AUGMENTATIONS if name in augmentations]
    return v2.Compose(
        [
            *pixel,
            v2.Resize(image_size, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=list(mean), std=list(std)),
            *tensor,
        ]
    )


class IndexedImageDataset(Dataset):
    """Images selected by ``indices`` with optional replacement targets (pseudo-labels)."""

    def __init__(
        self,
        data: ImageData,
        indices: np.ndarray,
        transform: Callable[[torch.Tensor], torch.Tensor],
        targets: np.ndarray | None = None,
    ) -> None:
        if targets is not None and len(targets) != len(indices):
            raise ValueError("targets must have the same length as indices")
        self.images = data.images
        self.indices = np.asarray(indices)
        self.targets = data.targets.numpy()[self.indices] if targets is None else np.asarray(targets)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
        image = self.images[self.indices[item]]
        return self.transform(image), int(self.targets[item])
