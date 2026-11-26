from itertools import pairwise

import numpy as np
import pytest

from finetune.experiments import constant_schedule, gradual_unfreezing, progressive_schedule
from finetune.models import ARCHITECTURES, create_model, layer_groups
from finetune.pseudo_labeling import select_pseudo_labels


@pytest.mark.parametrize("timm_name", list(ARCHITECTURES.values()))
def test_layer_groups_cover_the_model_head_first(timm_name: str) -> None:
    model = create_model(timm_name, num_classes=10, image_size=64, pretrained=False)

    groups = layer_groups(model)

    head_ids = {id(p) for p in model.get_classifier().parameters()}
    assert len(groups) == 5
    assert head_ids <= {id(p) for p in groups[0]}


def test_select_pseudo_labels_respects_quota_and_confidence() -> None:
    pool = np.arange(100, 108)
    probs = np.array(
        [[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.2, 0.8], [0.45, 0.55], [0.1, 0.9], [0.3, 0.7]]
    )

    pseudo = select_pseudo_labels(pool, probs, fraction=0.5)  # 2 per class

    assert sorted(pseudo.indices.tolist()) == [100, 101, 104, 106]
    assert pseudo.labels.tolist() == [0, 0, 1, 1]
    assert pseudo.accuracy(np.array([0, 1, 1, 1])) == pytest.approx(0.75)


def test_select_pseudo_labels_min_confidence_and_validation() -> None:
    probs = np.array([[0.9, 0.1], [0.55, 0.45]])

    assert len(select_pseudo_labels(np.arange(2), probs, fraction=1.0, min_confidence=0.6)) == 1
    with pytest.raises(ValueError, match="fraction"):
        select_pseudo_labels(np.arange(2), probs, fraction=0.0)


def test_progressive_schedule_grows_to_the_full_policy() -> None:
    schedule = progressive_schedule(["flip", "rotate90", "crop"], n_stages=5)

    assert schedule[0] == () and schedule[-1] == ("flip", "rotate90", "crop")
    assert all(len(a) <= len(b) for a, b in pairwise(schedule))
    assert constant_schedule(["flip"], 3) == [("flip",)] * 3


def test_gradual_unfreezing_needs_one_entry_per_group() -> None:
    stages = gradual_unfreezing(3, [(), ("flip",), ("flip",)], [1, 2, 3])

    assert [s.trainable_groups for s in stages] == [1, 2, 3]
    with pytest.raises(ValueError, match="one augmentation set"):
        gradual_unfreezing(3, [()], [1])
