from typing import Dict

import pytest
import torch
from torch import Tensor

from torch_pointcloud.models import model_info
from torch_pointcloud.models.pointmlp import (
    PointMLPClassification,
    PointMLPDecoder,
    PointMLPEncoder,
    PointMLPSegmentation,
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
    x = torch.randn(int(lengths.sum()), 6)
    pos = torch.randn(int(lengths.sum()), 3)
    batch = torch.repeat_interleave(torch.arange(len(lengths)), lengths)

    return dict(
        x=x,
        pos=pos,
        batch=batch,
    )


@pytest.fixture
def model_clf() -> PointMLPClassification:
    return PointMLPClassification(
        in_channels=6,
        num_classes=10,
        encoder_channels=[32, 64, 128, 256],
        num_neighbors=[16, 16, 16],
        ratios=[0.5, 0.5, 0.5],
        num_pre_blocks=2,
        num_pos_blocks=2,
    )


@pytest.fixture
def model_seg() -> PointMLPSegmentation:
    return PointMLPSegmentation(
        in_channels=6,
        num_classes=10,
        encoder_channels=[32, 64, 128, 256],
        num_neighbors=[16, 16, 16],
        ratios=[0.5, 0.5, 0.5],
        decoder_channels=[256, 128, 64],
        decoder_blocks=[2, 2, 2],  # type: ignore # depths for decoder blocks (type annotation in source is incorrect)
        num_pre_blocks=2,
        num_pos_blocks=2,
    )


def test_pointmlp_encoder_with_intermediates(data: Dict[str, Tensor]) -> None:
    """Test PointMLPEncoder with intermediate outputs."""
    encoder = PointMLPEncoder(
        channels=[6, 32, 64, 128],
        num_neighbors=[16, 16, 16],
        ratios=[0.5, 0.5, 0.5],
        num_pre_blocks=2,
        num_pos_blocks=2,
    )

    _, _, _, intermediates = encoder(
        data["x"],
        data["pos"],
        data["batch"],
        return_intermediates=True,
    )

    assert len(intermediates) == 3  # Number of blocks
    for intermediate in intermediates:
        assert intermediate["x"].shape[0] == intermediate["pos"].shape[0] == intermediate["batch"].shape[0]


def test_pointmlp_encoder_decoder_basic(data: Dict[str, Tensor]) -> None:
    """Test basic PointMLPDecoder functionality."""
    encoder = PointMLPEncoder(
        channels=[6, 32, 64, 128],
        num_neighbors=[16, 16, 16],
        ratios=[0.5, 0.5, 0.5],
        num_pre_blocks=2,
        num_pos_blocks=2,
    )

    decoder = PointMLPDecoder(
        channels=[128, 64, 32],
        skip_channels=[64, 32, 6],
        depths=[2, 2],
    )

    x, pos, batch, intermediates = encoder(data["x"], data["pos"], data["batch"], return_intermediates=True)
    x, pos, batch = decoder(x, pos, batch, intermediates)

    assert x.shape[0] == pos.shape[0] == batch.shape[0]
    assert x.shape[1] == 32  # Final channel
    assert pos.shape[1] == 3


def test_pointmlp_classification_forward(model_clf: PointMLPClassification, data: Dict[str, Tensor]) -> None:
    """Test PointMLPClassification forward pass."""
    logits = model_clf(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["batch"].max() + 1, model_clf.num_classes)
    assert logits.dtype == data["x"].dtype


def test_pointmlp_classification_reset_classifier(
    model_clf: PointMLPClassification,
    data: Dict[str, Tensor],
) -> None:
    """Test PointMLPClassification reset_classifier."""
    new_num_classes = 20
    model_clf.reset_classifier(new_num_classes)

    assert model_clf.num_classes == new_num_classes
    assert model_clf.head.out_features == new_num_classes
    logits = model_clf(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["batch"].max() + 1, new_num_classes)


def test_pointmlp_classification_forward_features(
    model_clf: PointMLPClassification,
    data: Dict[str, Tensor],
) -> None:
    """Test PointMLPClassification forward_features."""
    x, pos, batch = model_clf.forward_features(data["x"], data["pos"], data["batch"])
    assert x.dim() == 2
    assert pos.dim() == 2
    assert batch.dim() == 1

    x, pos, batch, intermediates = model_clf.forward_features(
        data["x"],
        data["pos"],
        data["batch"],
        return_intermediates=True,
    )
    assert len(intermediates) == len(model_clf.encoder.blocks)
    for intermediate in intermediates:
        assert intermediate["x"].shape[0] == intermediate["pos"].shape[0] == intermediate["batch"].shape[0]


def test_pointmlp_classification_forward_features_and_head(
    model_clf: PointMLPClassification,
    data: Dict[str, Tensor],
) -> None:
    """Test PointMLPClassification forward_features and forward_head."""
    x, _, batch = model_clf.forward_features(data["x"], data["pos"], data["batch"])
    logits = model_clf.forward_head(x, batch)
    assert logits.shape == (data["batch"].max() + 1, model_clf.num_classes)


def test_pointmlp_segmentation_forward(model_seg: PointMLPSegmentation, data: Dict[str, Tensor]) -> None:
    """Test PointMLPSegmentation forward pass."""
    logits = model_seg(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], model_seg.num_classes)
    assert logits.dtype == data["x"].dtype


def test_pointmlp_segmentation_reset_classifier(
    model_seg: PointMLPSegmentation,
    data: Dict[str, Tensor],
) -> None:
    """Test PointMLPSegmentation reset_classifier."""
    new_num_classes = 20
    model_seg.reset_classifier(new_num_classes)

    assert model_seg.num_classes == new_num_classes
    assert model_seg.head.out_features == new_num_classes
    logits = model_seg(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], new_num_classes)


def test_pointmlp_segmentation_forward_features(
    model_seg: PointMLPSegmentation,
    data: Dict[str, Tensor],
) -> None:
    """Test PointMLPSegmentation forward_features."""
    x, pos, batch = model_seg.forward_features(data["x"], data["pos"], data["batch"])
    assert x.shape[0] == pos.shape[0] == batch.shape[0]
    assert x.dim() == 2
    assert pos.dim() == 2
    assert batch.dim() == 1


def test_pointmlp_segmentation_forward_features_and_head(
    model_seg: PointMLPSegmentation,
    data: Dict[str, Tensor],
) -> None:
    """Test PointMLPSegmentation forward_features, forward_decoder, and forward_head."""
    x, pos, batch, intermediates = model_seg.forward_features(
        data["x"],
        data["pos"],
        data["batch"],
        return_intermediates=True,
    )

    x, _, _ = model_seg.forward_decoder(x, pos, batch, intermediates)
    logits = model_seg.forward_head(x)
    assert logits.shape == (data["pos"].shape[0], model_seg.num_classes)


def test_pointmlp_classification_num_classes_zero_returns_features(data: Dict[str, Tensor]) -> None:
    model = PointMLPClassification(
        in_channels=6,
        num_classes=0,
        encoder_channels=[32, 64, 128, 256],
        num_neighbors=[16, 16, 16],
        ratios=[0.5, 0.5, 0.5],
        num_pre_blocks=2,
        num_pos_blocks=2,
        head_channels=[32],
    )
    assert isinstance(model.head, torch.nn.Identity)
    out = model(data["x"], data["pos"], data["batch"])
    assert out.shape == (int(data["batch"].max()) + 1, model.num_features)


def test_pointmlp_segmentation_interpolates_every_level_from_three_neighbors(model_seg: PointMLPSegmentation) -> None:
    assert [block.k for block in model_seg.decoder.blocks] == [3] * len(model_seg.decoder.blocks)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("pointmlp-base.modelnet40.xu-ma", id="base-modelnet40"),
        pytest.param("pointmlp-elite.modelnet40.xu-ma", id="elite-modelnet40"),
        pytest.param("pointmlp-base.scanobjectnn-hardest.xu-ma", id="base-scanobjectnn"),
        pytest.param("pointmlp-elite.scanobjectnn-hardest.xu-ma", id="elite-scanobjectnn"),
    ],
)
def test_pointmlp_released_checkpoints_normalize_with_one_std_over_the_batch(name: str) -> None:
    assert model_info(name, task="classification")["hparams"]["std_mode"] == "batch"
