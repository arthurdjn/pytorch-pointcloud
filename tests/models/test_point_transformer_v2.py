from typing import Dict, List, Tuple

import pytest
import torch
from torch import Tensor

from torch_pointcloud.layers.dropouts import DropPath
from torch_pointcloud.models import create_model
from torch_pointcloud.models.point_transformer_v2 import (
    PointTransformerV2Classification,
    PointTransformerV2Decoder,
    PointTransformerV2DecoderBlock,
    PointTransformerV2Segmentation,
)
from torch_pointcloud.utils.imports import _PYG_LIB_AVAILABLE

# See: https://docs.pytest.org/en/stable/how-to/skipping.html#summary
pytestmark = pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)


@pytest.fixture
def data() -> Dict[str, Tensor]:
    torch.manual_seed(42)
    lengths = torch.tensor([256, 512])
    pos = torch.randn(int(lengths.sum()), 3)
    x = torch.randn(int(lengths.sum()), 6)
    batch = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
    return dict(x=x, pos=pos, batch=batch)


@pytest.fixture
def model_clf() -> PointTransformerV2Classification:
    return PointTransformerV2Classification(
        in_channels=6,
        num_classes=10,
        grid_sizes=(0.1, 0.2),
        encoder_depths=(1, 1, 1),
        encoder_channels=(32, 64, 128),
        encoder_attention_groups=(2, 4, 8),
        encoder_num_neighbors=(8, 8, 8),
        norm="batch_norm",
        act="relu",
        qkv_bias=True,
        attn_drop=0.0,
        pe_multiplier=False,
        pe_bias=True,
        drop_path=0.0,
        dropout=0.0,
        global_pool="max",
    )


@pytest.fixture
def model_seg() -> PointTransformerV2Segmentation:
    return PointTransformerV2Segmentation(
        in_channels=6,
        num_classes=10,
        grid_sizes=(0.1, 0.2),
        encoder_depths=(1, 1, 1),
        encoder_channels=(32, 64, 128),
        encoder_attention_groups=(2, 4, 8),
        encoder_num_neighbors=(8, 8, 8),
        decoder_depths=(1, 1),
        decoder_channels=(64, 32),
        decoder_attention_groups=(4, 2),
        decoder_num_neighbors=(8, 8),
        norm="batch_norm",
        act="relu",
        qkv_bias=True,
        attn_drop=0.0,
        pe_multiplier=False,
        pe_bias=True,
        drop_path=0.0,
        dropout=0.0,
    )


def test_pt_v2_classification_forward(model_clf: PointTransformerV2Classification, data: Dict[str, Tensor]) -> None:
    logits = model_clf(data["x"], data["pos"], data["batch"])
    assert logits.shape == (int(data["batch"].max()) + 1, model_clf.num_classes)
    assert logits.dtype == data["x"].dtype


def test_pt_v2_classification_reset_classifier(
    model_clf: PointTransformerV2Classification,
    data: Dict[str, Tensor],
) -> None:
    model_clf.reset_classifier(num_classes=42)
    logits = model_clf(data["x"], data["pos"], data["batch"])
    assert logits.shape == (int(data["batch"].max()) + 1, 42)


def test_pt_v2_classification_reset_classifier_keeps_current_pooling(
    model_clf: PointTransformerV2Classification,
) -> None:
    model_clf.reset_classifier(10, global_pool="mean")
    pool = model_clf.global_pool
    model_clf.reset_classifier(7)
    assert model_clf.global_pool is pool
    assert type(pool).__name__ == "MeanPool"


def test_pt_v2_segmentation_forward(model_seg: PointTransformerV2Segmentation, data: Dict[str, Tensor]) -> None:
    logits = model_seg(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], model_seg.num_classes)
    assert logits.dtype == data["x"].dtype


def test_pt_v2_segmentation_unsorted_batch_raises(
    model_seg: PointTransformerV2Segmentation, data: Dict[str, Tensor]
) -> None:
    perm = torch.randperm(data["pos"].size(0))
    with pytest.raises(ValueError, match="must be sorted"):
        model_seg(data["x"][perm], data["pos"][perm], data["batch"][perm])


def test_pt_v2_segmentation_reset_classifier(
    model_seg: PointTransformerV2Segmentation,
    data: Dict[str, Tensor],
) -> None:
    model_seg.reset_classifier(num_classes=5)
    logits = model_seg(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], 5)


def test_pt_v2_classification_forward_features_and_head(
    model_clf: PointTransformerV2Classification,
    data: Dict[str, Tensor],
) -> None:
    x, _, batch = model_clf.forward_features(data["x"], data["pos"], data["batch"])
    assert x.shape[0] == batch.shape[0]
    logits = model_clf.forward_head(x, batch)
    assert logits.shape == (int(data["batch"].max()) + 1, model_clf.num_classes)


def test_pt_v2_segmentation_forward_features_decoder_head(
    model_seg: PointTransformerV2Segmentation,
    data: Dict[str, Tensor],
) -> None:
    x, _, _, intermediates = model_seg.forward_features(
        data["x"], data["pos"], data["batch"], return_intermediates=True
    )
    assert len(intermediates) > 0
    x, _, _ = model_seg.forward_decoder(x, intermediates)
    assert x.shape[0] == data["pos"].shape[0]
    logits = model_seg.forward_head(x)
    assert logits.shape == (data["pos"].shape[0], model_seg.num_classes)


@pytest.mark.parametrize("name", ["ptv2-base.scannet20", "ptv2-base.scannet200"])
def test_pt_v2_registered_forward(name: str) -> None:
    model = create_model(name, task="semantic-segmentation", in_channels=3, num_classes=10)
    torch.manual_seed(0)
    lengths = torch.tensor([256, 384])
    pos = torch.randn(int(lengths.sum()), 3)
    x = torch.randn(int(lengths.sum()), 3)
    batch = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
    logits = model(x, pos, batch)
    assert logits.shape == (int(lengths.sum()), 10)


@pytest.mark.parametrize(
    "decoder_depths,expected",
    [
        pytest.param((2, 1, 1), [[0.3, 0.2], [0.1], [0.0]], id="coarse-heavy"),
        pytest.param((1, 1, 2), [[0.3], [0.2], [0.1, 0.0]], id="fine-heavy"),
        pytest.param(
            (4, 3, 2),
            [[0.3, 0.2625, 0.225, 0.1875], [0.15, 0.1125, 0.075], [0.0375, 0.0]],
            id="all-different",
        ),
    ],
)
def test_pt_v2_decoder_drop_path_decreases_across_uneven_stages(
    decoder_depths: Tuple[int, ...],
    expected: List[List[float]],
) -> None:
    decoder = PointTransformerV2Decoder(
        encoder_channels=(12, 12, 12, 12),
        decoder_depths=decoder_depths,
        decoder_channels=(12, 12, 12),
        decoder_attention_groups=(2, 2, 2),
        decoder_num_neighbors=(8, 8, 8),
        drop_path=0.3,
    )
    rates = []
    for stage in decoder.blocks:
        assert isinstance(stage, PointTransformerV2DecoderBlock)
        rates.append([b.drop_path.drop_prob if isinstance(b.drop_path, DropPath) else 0.0 for b in stage.blocks])
    assert rates == [pytest.approx(r) for r in expected]
