import numpy as np
import torch

from finetune.data import ImageData, IndexedImageDataset, build_transform
from finetune.models import create_model, layer_groups, normalization
from finetune.training import LoaderConfig, OptimConfig, Stage, train_stages


def test_staged_training_freezes_lower_groups_and_keeps_best_checkpoint() -> None:
    torch.manual_seed(0)
    data = ImageData(
        torch.randint(0, 256, (24, 3, 32, 32), dtype=torch.uint8), torch.arange(24) % 3, ("a", "b", "c")
    )
    model = create_model("convnextv2_atto.fcmae_ft_in1k", num_classes=3, image_size=32, pretrained=False)
    mean, std = normalization(model)

    def dataset(augs: tuple[str, ...]) -> IndexedImageDataset:
        return IndexedImageDataset(data, np.arange(24), build_transform(augs, 32, 32, mean, std))

    stem_before = [p.detach().clone() for p in layer_groups(model)[-1]]
    stages = [Stage(1, (), 2), Stage(2, ("flip",), 1)]

    result = train_stages(
        model,
        stages,
        dataset,
        dataset(()),
        OptimConfig(),
        LoaderConfig(batch_size=8, num_workers=0),
        torch.device("cpu"),
    )

    stem_after = layer_groups(model)[-1]
    assert all(torch.equal(a, b) for a, b in zip(stem_before, stem_after, strict=True))  # never unfrozen
    assert result.history["stage"].tolist() == [0, 0, 1]
    assert result.stage_starts == [0, 2]
    assert result.best_val_accuracy == result.history["val accuracy"].max()
    assert all(p.requires_grad for p in model.parameters())  # unfrozen after training
