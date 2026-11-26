import numpy as np
import pytest
import torch

from finetune.data import ImageData, IndexedImageDataset, RandomRotate90, build_transform, make_splits


def test_splits_are_disjoint_stratified_and_cover_everything() -> None:
    targets = torch.arange(10).repeat_interleave(100)

    splits = make_splits(targets, labeled_per_class=5, val_fraction=0.1, test_fraction=0.2, seed=0)

    parts = [splits.labeled, splits.unlabeled, splits.val, splits.test]
    assert sum(len(p) for p in parts) == len(targets)
    assert len(np.unique(np.concatenate(parts))) == len(targets)
    assert np.bincount(targets[splits.labeled].numpy()).tolist() == [5] * 10
    assert len(splits.test) == 200 and len(splits.val) == 100


def test_splits_are_reproducible() -> None:
    targets = torch.arange(5).repeat_interleave(50)

    first = make_splits(targets, 3, 0.1, 0.2, seed=1)
    second = make_splits(targets, 3, 0.1, 0.2, seed=1)

    np.testing.assert_array_equal(first.labeled, second.labeled)


def test_transform_resizes_and_normalizes() -> None:
    image = torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8)
    transform = build_transform(("flip", "crop", "trivial", "erasing"), 64, 96, (0.5,) * 3, (0.5,) * 3)

    output = transform(image)

    assert output.shape == (3, 96, 96) and output.dtype == torch.float32
    assert -1.01 <= output.min() and output.max() <= 1.01


def test_unknown_augmentation_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown augmentations"):
        build_transform(("mixup",), 64, 64, (0.5,) * 3, (0.5,) * 3)


def test_rotate90_keeps_pixels() -> None:
    image = torch.arange(3 * 4 * 4).reshape(3, 4, 4)

    rotated = RandomRotate90()(image)

    assert sorted(rotated.flatten().tolist()) == sorted(image.flatten().tolist())


def test_dataset_can_override_targets() -> None:
    data = ImageData(torch.zeros(6, 3, 8, 8, dtype=torch.uint8), torch.arange(6), tuple("abcdef"))
    dataset = IndexedImageDataset(
        data, np.array([4, 5]), transform=lambda x: x.float(), targets=np.array([0, 0])
    )

    _, target = dataset[1]

    assert len(dataset) == 2 and target == 0
