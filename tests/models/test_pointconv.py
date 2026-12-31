from typing import Dict

import pytest
import torch
from torch import Tensor

from torch_pointcloud.models import create_model, model_info
from torch_pointcloud.models.pointconv import (
    PointConvDensityClassification,
    PointConvDensityEncoder,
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
    features = torch.randn(int(lengths.sum()), 64)  # Matches default in_channels for test
    batch = torch.repeat_interleave(torch.arange(len(lengths)), lengths)

    return dict(
        features=features,
        pos=pos,
        batch=batch,
    )


@pytest.fixture
def model_clf() -> PointConvDensityClassification:
    return PointConvDensityClassification(
        in_channels=64,
        num_classes=10,
        channels=[[64, 64], [64, 128]],
        num_neighbors=[16, 16],
        bandwidths=[0.1, 0.2],
        ratios=[0.5, 0.5],
        density_channels=[16, 8],
        weight_channels=[8, 8],
    )


def test_pointconv_encoder_basic(data: Dict[str, Tensor]) -> None:
    """Test basic PointConvDensityEncoder functionality."""
    encoder = PointConvDensityEncoder(
        in_channels=64,
        channels=[[64, 64], [64, 128]],
        num_neighbors=[16, 16],
        bandwidths=[0.1, 0.2],
        ratios=[0.5, 0.5],
        density_channels=[16, 8],
        weight_channels=[8, 8],
        spatial_dim=3,
    )

    out_features, out_pos, out_batch = encoder(data["features"], data["pos"], data["batch"])

    assert out_features.shape[0] == out_pos.shape[0] == out_batch.shape[0]
    assert out_features.shape[1] == 128  # Last channel of last layer
    assert out_pos.shape[1] == 3
    assert out_batch.shape[0] < data["batch"].shape[0]  # Should be downsampled


def test_pointconv_encoder_with_intermediates(data: Dict[str, Tensor]) -> None:
    """Test PointConvDensityEncoder with intermediate outputs."""
    encoder = PointConvDensityEncoder(
        in_channels=64,
        channels=[[64, 64], [64, 128]],
        num_neighbors=[16, 16],
        bandwidths=[0.1, 0.2],
        ratios=[0.5, 0.5],
        density_channels=[16, 8],
        weight_channels=[8, 8],
        spatial_dim=3,
    )

    _, _, _, intermediates = encoder(
        data["features"],
        data["pos"],
        data["batch"],
        return_intermediates=True,
    )

    assert len(intermediates) == 1  # Every layer but the deepest
    for intermediate in intermediates:
        assert intermediate["x"].shape[0] == intermediate["pos"].shape[0] == intermediate["batch"].shape[0]


def test_pointconv_classification_forward(model_clf: PointConvDensityClassification, data: Dict[str, Tensor]) -> None:
    """Test PointConvDensityClassification forward pass."""
    logits = model_clf(data["features"], data["pos"], data["batch"])
    assert logits.shape == (data["batch"].max() + 1, model_clf.num_classes)
    assert logits.dtype == data["features"].dtype


def test_pointconv_classification_reset_classifier(
    model_clf: PointConvDensityClassification,
    data: Dict[str, Tensor],
) -> None:
    """Test PointConvDensityClassification reset_classifier."""
    new_num_classes = 5
    model_clf.reset_classifier(num_classes=new_num_classes)
    assert model_clf.num_classes == new_num_classes

    logits = model_clf(data["features"], data["pos"], data["batch"])
    assert logits.shape == (data["batch"].max() + 1, new_num_classes)


def test_pointconv_classification_forward_features(
    model_clf: PointConvDensityClassification,
    data: Dict[str, Tensor],
) -> None:
    """Test PointConvDensityClassification forward_features."""
    out_features, out_pos, out_batch = model_clf.forward_features(data["features"], data["pos"], data["batch"])

    assert out_features.dim() == 2
    assert out_pos.dim() == 2
    assert out_batch.dim() == 1

    out_features, out_pos, out_batch, intermediates = model_clf.forward_features(
        data["features"], data["pos"], data["batch"], return_intermediates=True
    )
    assert len(intermediates) == len(model_clf.channels) - 1


def test_pointconv_classification_num_classes_zero_returns_features(data: Dict[str, Tensor]) -> None:
    model = PointConvDensityClassification(
        in_channels=64,
        num_classes=0,
        channels=[[64, 64], [64, 128]],
        num_neighbors=[16, 16],
        bandwidths=[0.1, 0.2],
        ratios=[0.5, 0.5],
        density_channels=[16, 8],
        weight_channels=[8, 8],
    )
    assert isinstance(model.head, torch.nn.Identity)
    out = model(data["features"], data["pos"], data["batch"])
    assert out.shape == (int(data["batch"].max()) + 1, model.num_features)


def test_pointconv_density_base_hparams_rebuild_the_registered_model() -> None:
    name = "pointconv-density-base"
    model = create_model(name, task="classification", in_channels=3, num_classes=10)
    rebuilt = PointConvDensityClassification(**model_info(name)["hparams"], in_channels=3, num_classes=10)
    assert isinstance(model, PointConvDensityClassification)
    assert rebuilt.dropout == model.dropout == 0.7
    assert rebuilt.ratios == model.ratios == [0.5, 0.25, 0.125]
    assert rebuilt.num_neighbors == model.num_neighbors == [32, 64, 128]
