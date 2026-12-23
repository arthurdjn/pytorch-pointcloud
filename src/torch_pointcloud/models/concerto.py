"""Concerto pretrained encoders and linear-probing segmentation model.

{{ paper("2510.23607") }}
"""

from typing import Any, Sequence

import torch_pointcloud.transforms as T
from torch_pointcloud.datasets.scannet import SCANNET20_CLASSES
from torch_pointcloud.models._registry import WeightsDict, register_model
from torch_pointcloud.models.point_transformer_v3 import (
    PointTransformerV3Encoder,
    encoder_checkpoint_filter_fn,
    pretrained_encoder_hparams,
)
from torch_pointcloud.models.sonata import SonataSegmentation
from torch_pointcloud.utils.data import DataKeys


class ConcertoSegmentation(SonataSegmentation):
    r"""Concerto linear-probing segmentation model.

    Linear-probe variant from
    :arxiv: [Concerto: Joint 2D-3D Self-Supervised Learning](https://arxiv.org/abs/2510.23607)
    (Zhang et al., NeurIPS 2025): the model of `SonataSegmentation` with a wider encoder by default.

    Args:
        in_channels: Number of input feature channels.
        num_classes: Number of output classes.
        encoder_channels: Channels of every encoder stage.
        encoder_num_heads: Number of attention heads of every encoder stage.
        **kwargs: Other arguments of `SonataSegmentation`.

    Note:
        The default (and registered) configuration enables flash attention (`use_flash_attn=True`),
        which requires the `flash-attn` package and a CUDA device; pass `use_flash_attn=False` to
        run without it. The xCPE sparse convolution still needs a `spconv` build matching the
        device; the standard CUDA wheel cannot run the forward on CPU.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        *,
        encoder_channels: Sequence[int] = (64, 128, 256, 512, 768),
        encoder_num_heads: Sequence[int] = (4, 8, 16, 32, 48),
        **kwargs: Any,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            num_classes=num_classes,
            encoder_channels=encoder_channels,
            encoder_num_heads=encoder_num_heads,
            **kwargs,
        )


_CONCERTO_TRANSFORMS = T.Compose(
    [
        T.Shift(keys=DataKeys.POS, method="bbox", axes=[0, 1]),  # XY: bbox midrange
        T.Shift(keys=DataKeys.POS, method="min", axes=[2]),  # Z: min
        T.Divide(keys=DataKeys.COLOR, divisor=255),
        T.Cat(keys=[DataKeys.POS, DataKeys.COLOR, DataKeys.NORMAL], dst_key=DataKeys.X, dim=1),
        T.CopyItems(
            keys=[DataKeys.POS, DataKeys.SEGMENT],
            dst_keys=[DataKeys.ORIGIN_POS, DataKeys.ORIGIN_SEGMENT],
            allow_missing_keys=True,
        ),
        T.Voxelize(
            pos_key=DataKeys.POS,
            pos_reduce="first",
            dst_pos_grid_key=DataKeys.POS_GRID,
            keys=[DataKeys.X, DataKeys.SEGMENT, DataKeys.COLOR, DataKeys.NORMAL, DataKeys.INSTANCE],
            reduce="first",
            size=0.02,
            method="fnv",
            allow_missing_keys=True,
            dst_inverse_key=DataKeys.INVERSE,
        ),
    ]
)

_CONCERTO_SEG_TRANSFORMS = T.Compose(
    [
        T.Shift(keys=DataKeys.POS, method="bbox", axes=[0, 1]),  # XY: bbox midrange
        T.Shift(keys=DataKeys.POS, method="min", axes=[2]),  # Z: min
        T.Divide(keys=DataKeys.COLOR, divisor=255),
        T.Cat(keys=[DataKeys.POS, DataKeys.COLOR, DataKeys.NORMAL], dst_key=DataKeys.X, dim=1),
        T.Relabel(keys=DataKeys.SEGMENT, labels=range(1, 21), default=-1, allow_missing_keys=True),
        T.CopyItems(
            keys=[DataKeys.POS, DataKeys.SEGMENT],
            dst_keys=[DataKeys.ORIGIN_POS, DataKeys.ORIGIN_SEGMENT],
            allow_missing_keys=True,
        ),
        T.Voxelize(
            pos_key=DataKeys.POS,
            pos_reduce="first",
            dst_pos_grid_key=DataKeys.POS_GRID,
            keys=[DataKeys.X, DataKeys.SEGMENT, DataKeys.COLOR, DataKeys.NORMAL, DataKeys.INSTANCE],
            reduce="first",
            size=0.02,
            method="fnv",
            allow_missing_keys=True,
            dst_inverse_key=DataKeys.INVERSE,
        ),
    ]
)


@register_model(
    "concerto-tiny.pretrain.pointcept",
    task="pretraining",
    input_keys=("x", "pos_grid", "batch"),
    weights=WeightsDict(
        url="hf://Pointcept/Concerto/resolve/efc130718a564eba0ce4899318f3c20b19d9c752/concerto_tiny.pth",
        pretrained_filter_fn=encoder_checkpoint_filter_fn,
        author="pointcept",
        license="CC-BY-NC-4.0",
    ),
    transform=_CONCERTO_TRANSFORMS,
    hparams=pretrained_encoder_hparams(
        encoder_depths=(1, 1, 1, 3, 1),
        encoder_channels=(16, 32, 64, 128, 256),
        encoder_num_heads=(1, 2, 4, 8, 16),
    ),
)
def concerto_tiny(**hparams: Any) -> PointTransformerV3Encoder:
    return PointTransformerV3Encoder(**hparams)


@register_model(
    "concerto-small.pretrain.pointcept",
    task="pretraining",
    input_keys=("x", "pos_grid", "batch"),
    weights=WeightsDict(
        url="hf://Pointcept/Concerto/resolve/efc130718a564eba0ce4899318f3c20b19d9c752/concerto_small.pth",
        pretrained_filter_fn=encoder_checkpoint_filter_fn,
        author="pointcept",
        license="CC-BY-NC-4.0",
    ),
    transform=_CONCERTO_TRANSFORMS,
    hparams=pretrained_encoder_hparams(
        encoder_depths=(2, 2, 2, 6, 2),
        encoder_channels=(32, 64, 128, 256, 512),
        encoder_num_heads=(2, 4, 8, 16, 32),
    ),
)
def concerto_small(**hparams: Any) -> PointTransformerV3Encoder:
    return PointTransformerV3Encoder(**hparams)


@register_model(
    "concerto-base.pretrain.pointcept",
    task="pretraining",
    input_keys=("x", "pos_grid", "batch"),
    weights=WeightsDict(
        url="hf://Pointcept/Concerto/resolve/efc130718a564eba0ce4899318f3c20b19d9c752/concerto_base.pth",
        pretrained_filter_fn=encoder_checkpoint_filter_fn,
        author="pointcept",
        license="CC-BY-NC-4.0",
    ),
    transform=_CONCERTO_TRANSFORMS,
    hparams=pretrained_encoder_hparams(
        encoder_depths=(3, 3, 3, 12, 3),
        encoder_channels=(48, 96, 192, 384, 512),
        encoder_num_heads=(3, 6, 12, 24, 32),
    ),
)
def concerto_base(**hparams: Any) -> PointTransformerV3Encoder:
    return PointTransformerV3Encoder(**hparams)


@register_model(
    "concerto-large.pretrain.pointcept",
    task="pretraining",
    input_keys=("x", "pos_grid", "batch"),
    weights=WeightsDict(
        url="hf://Pointcept/Concerto/resolve/efc130718a564eba0ce4899318f3c20b19d9c752/concerto_large.pth",
        pretrained_filter_fn=encoder_checkpoint_filter_fn,
        author="pointcept",
        license="CC-BY-NC-4.0",
    ),
    transform=_CONCERTO_TRANSFORMS,
    hparams=pretrained_encoder_hparams(
        encoder_depths=(3, 3, 3, 12, 3),
        encoder_channels=(64, 128, 256, 512, 768),
        encoder_num_heads=(4, 8, 16, 32, 48),
    ),
)
def concerto_large(**hparams: Any) -> PointTransformerV3Encoder:
    return PointTransformerV3Encoder(**hparams)


@register_model(
    "concerto-base-origin.pretrain.pointcept",
    task="pretraining",
    input_keys=("x", "pos_grid", "batch"),
    weights=WeightsDict(
        url="hf://Pointcept/Concerto/resolve/efc130718a564eba0ce4899318f3c20b19d9c752/concerto_base_origin.pth",
        pretrained_filter_fn=encoder_checkpoint_filter_fn,
        author="pointcept",
        license="CC-BY-NC-4.0",
    ),
    transform=_CONCERTO_TRANSFORMS,
    hparams=pretrained_encoder_hparams(
        encoder_depths=(3, 3, 3, 12, 3),
        encoder_channels=(48, 96, 192, 384, 512),
        encoder_num_heads=(3, 6, 12, 24, 32),
    ),
)
def concerto_base_origin(**hparams: Any) -> PointTransformerV3Encoder:
    return PointTransformerV3Encoder(**hparams)


@register_model(
    "concerto-large-origin.pretrain.pointcept",
    task="pretraining",
    input_keys=("x", "pos_grid", "batch"),
    weights=WeightsDict(
        url="hf://Pointcept/Concerto/resolve/efc130718a564eba0ce4899318f3c20b19d9c752/concerto_large_origin.pth",
        pretrained_filter_fn=encoder_checkpoint_filter_fn,
        author="pointcept",
        license="CC-BY-NC-4.0",
    ),
    transform=_CONCERTO_TRANSFORMS,
    hparams=pretrained_encoder_hparams(
        encoder_depths=(3, 3, 3, 12, 3),
        encoder_channels=(64, 128, 256, 512, 768),
        encoder_num_heads=(4, 8, 16, 32, 48),
    ),
)
def concerto_large_origin(**hparams: Any) -> PointTransformerV3Encoder:
    return PointTransformerV3Encoder(**hparams)


@register_model(
    "concerto-base-siglip.pretrain.pointcept",
    task="pretraining",
    input_keys=("x", "pos_grid", "batch"),
    weights=WeightsDict(
        url="hf://Pointcept/Concerto/resolve/efc130718a564eba0ce4899318f3c20b19d9c752/concerto_base_siglip.pth",
        pretrained_filter_fn=encoder_checkpoint_filter_fn,
        author="pointcept",
        license="CC-BY-NC-4.0",
    ),
    transform=_CONCERTO_TRANSFORMS,
    hparams=pretrained_encoder_hparams(
        encoder_depths=(3, 3, 3, 12, 3),
        encoder_channels=(48, 96, 192, 384, 512),
        encoder_num_heads=(3, 6, 12, 24, 32),
    ),
)
def concerto_base_siglip(**hparams: Any) -> PointTransformerV3Encoder:
    return PointTransformerV3Encoder(**hparams)


@register_model(
    "concerto-large-lp.scannet20.pointcept",
    task="semantic-segmentation",
    input_keys=("x", "pos_grid", "batch"),
    weights=WeightsDict(
        url=(
            "hf://Pointcept/Concerto/resolve/efc130718a564eba0ce4899318f3c20b19d9c752/concerto_large.pth",
            "hf://Pointcept/Concerto/resolve/efc130718a564eba0ce4899318f3c20b19d9c752/concerto_large_linear_prob_head_sc.pth",
        ),
        pretrained_filter_fn=encoder_checkpoint_filter_fn,
        dataset="scannet20",
        metrics={"mIoU": 78.59, "OA": 92.29},
        classes=SCANNET20_CLASSES,
        author="pointcept",
        license="CC-BY-NC-4.0",
    ),
    transform=_CONCERTO_SEG_TRANSFORMS,
    hparams=dict(
        num_classes=20,
        **pretrained_encoder_hparams(
            encoder_depths=(3, 3, 3, 12, 3),
            encoder_channels=(64, 128, 256, 512, 768),
            encoder_num_heads=(4, 8, 16, 32, 48),
        ),
    ),
)
def concerto_large_lp_scannet20(**hparams: Any) -> ConcertoSegmentation:
    return ConcertoSegmentation(**hparams)
