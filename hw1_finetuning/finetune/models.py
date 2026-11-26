"""Pretrained backbones and their split into layer groups for gradual unfreezing."""

import timm
import torch
from timm.models.convnext import ConvNeXt
from timm.models.vision_transformer import VisionTransformer
from torch import nn

ARCHITECTURES: dict[str, str] = {
    "ConvNeXt-V2 Atto": "convnextv2_atto.fcmae_ft_in1k",
    "ViT-Tiny/16": "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
}


def create_model(timm_name: str, num_classes: int, image_size: int, pretrained: bool = True) -> nn.Module:
    """ImageNet-pretrained model with a new classification head."""
    kwargs = {"img_size": image_size} if timm_name.startswith("vit") else {}
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes, **kwargs)


def normalization(model: nn.Module) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Mean and std the pretrained weights expect."""
    config = model.pretrained_cfg
    return tuple(config["mean"]), tuple(config["std"])


def _parameters(*modules: nn.Module | nn.Parameter) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for module in modules:
        params += [module] if isinstance(module, nn.Parameter) else list(module.parameters())
    return params


def _convnext_groups(model: ConvNeXt) -> list[list[nn.Parameter]]:
    stages = list(model.stages)
    return [
        _parameters(model.head),
        _parameters(stages[3]),
        _parameters(stages[2]),
        _parameters(stages[1]),
        _parameters(stages[0], model.stem, model.norm_pre),
    ]


def _vit_groups(model: VisionTransformer, n_block_groups: int = 3) -> list[list[nn.Parameter]]:
    blocks = list(model.blocks)
    size = len(blocks) // n_block_groups
    # Deepest blocks first: they are the most task-specific.
    block_groups = [_parameters(*blocks[start : start + size]) for start in range(0, len(blocks), size)][::-1]
    return [
        _parameters(model.head, model.norm, model.fc_norm),
        *block_groups,
        _parameters(model.patch_embed, model.cls_token, model.pos_embed, model.norm_pre),
    ]


def layer_groups(model: nn.Module) -> list[list[nn.Parameter]]:
    """Parameters split from the head (index 0) down to the stem (last index)."""
    if isinstance(model, ConvNeXt):
        groups = _convnext_groups(model)
    elif isinstance(model, VisionTransformer):
        groups = _vit_groups(model)
    else:
        raise TypeError(f"layer groups are not defined for {type(model).__name__}")

    grouped = [id(p) for group in groups for p in group]
    if len(grouped) != len(set(grouped)) or set(grouped) != {id(p) for p in model.parameters()}:
        raise RuntimeError("layer groups must cover every parameter exactly once")
    return groups


def count_parameters(params: list[nn.Parameter]) -> int:
    return sum(p.numel() for p in params)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
