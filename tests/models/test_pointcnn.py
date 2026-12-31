from typing import Any, Dict

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from torch_pointcloud.models import create_model
from torch_pointcloud.models.pointcnn import PointCNNClassification, PointCNNSegmentation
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
def model_clf() -> PointCNNClassification:
    return PointCNNClassification(
        in_channels=6,
        num_classes=10,
        spatial_dim=3,
        channels=[32, 64, 128],
        kernel_sizes=[8, 8, 8],
        ratios=[0.0, 0.5, 0.5],
        hidden_channels=[16, 32, 64],
        dilations=[1, 1, 1],
        bias=True,
        act="relu",
        act_kwargs=None,
        act_first=False,
        norm="batch_norm",
        norm_kwargs=None,
        dropout=0.0,
        head_channels=[64, 32],
        global_pool="max",
    )


@pytest.fixture
def model_seg() -> PointCNNSegmentation:
    return PointCNNSegmentation(
        in_channels=6,
        num_classes=10,
        spatial_dim=3,
        channels=[32, 64, 128],
        hidden_channels=[16, 32, 64],
        kernel_sizes=[8, 8, 8],
        dilations=[1, 1, 1],
        ratios=[0.0, 0.5, 0.5],
        act="relu",
        act_kwargs=None,
        act_first=False,
        norm="batch_norm",
        norm_kwargs=None,
        bias=True,
        dropout=0.0,
        head_channels=[64, 32],
    )


def test_pointcnn_classification_forward(model_clf: PointCNNClassification, data: Dict[str, Tensor]) -> None:
    logits = model_clf(data["x"], data["pos"], data["batch"])
    assert logits.shape == (int(data["batch"].max()) + 1, model_clf.num_classes)
    assert logits.dtype == data["x"].dtype


def test_pointcnn_classification_reset_classifier(model_clf: PointCNNClassification, data: Dict[str, Tensor]) -> None:
    model_clf.reset_classifier(num_classes=42)
    logits = model_clf(data["x"], data["pos"], data["batch"])
    assert logits.shape == (int(data["batch"].max()) + 1, 42)


def test_pointcnn_classification_forward_without_features(data: Dict[str, Tensor]) -> None:
    model = PointCNNClassification(
        in_channels=0,
        num_classes=10,
        channels=[32, 64],
        kernel_sizes=[8, 8],
        ratios=[0.0, 0.5],
        hidden_channels=[16, 32],
        dilations=[1, 1],
    )
    logits = model(None, data["pos"], data["batch"])
    assert logits.shape == (int(data["batch"].max()) + 1, 10)


def test_pointcnn_segmentation_forward_without_features(data: Dict[str, Tensor]) -> None:
    model = PointCNNSegmentation(
        in_channels=0,
        num_classes=10,
        channels=[32, 64],
        kernel_sizes=[8, 8],
        ratios=[0.0, 0.5],
        hidden_channels=[16, 32],
        dilations=[1, 1],
    )
    logits = model(None, data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], 10)


def test_pointcnn_segmentation_forward(model_seg: PointCNNSegmentation, data: Dict[str, Tensor]) -> None:
    logits = model_seg(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], model_seg.num_classes)
    assert logits.dtype == data["x"].dtype


def test_pointcnn_segmentation_reset_classifier(model_seg: PointCNNSegmentation, data: Dict[str, Tensor]) -> None:
    model_seg.reset_classifier(num_classes=42)
    logits = model_seg(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], 42)


def test_pointcnn_segmentation_first_stage_downsample(data: Dict[str, Tensor]) -> None:
    model = PointCNNSegmentation(
        in_channels=6,
        num_classes=10,
        spatial_dim=3,
        channels=[32, 64],
        hidden_channels=[16, 32],
        kernel_sizes=[8, 8],
        dilations=[1, 1],
        ratios=[0.5, 0.5],
        act="relu",
        norm="batch_norm",
        bias=True,
        dropout=0.0,
        head_channels=[16],
    )
    assert model.decoder.skip_channels[-1] == model.in_channels
    logits = model(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], model.num_classes)


def test_pointcnn_classification_forward_features_and_head(
    model_clf: PointCNNClassification,
    data: Dict[str, Tensor],
) -> None:
    x, _, batch = model_clf.forward_features(data["x"], data["pos"], data["batch"])
    assert x.shape[0] == batch.shape[0]
    logits = model_clf.forward_head(x, batch)
    assert logits.shape == (int(data["batch"].max()) + 1, model_clf.num_classes)


def test_pointcnn_segmentation_forward_features_decoder_head(
    model_seg: PointCNNSegmentation,
    data: Dict[str, Tensor],
) -> None:
    x, pos, batch, intermediates = model_seg.forward_features(
        data["x"], data["pos"], data["batch"], return_intermediates=True
    )
    assert len(intermediates) > 0
    x, _, _ = model_seg.forward_decoder(x, pos, batch, intermediates)
    assert x.shape[0] == data["pos"].shape[0]
    logits = model_seg.forward_head(x)
    assert logits.shape == (data["pos"].shape[0], model_seg.num_classes)


def test_pointcnn_classification_num_classes_zero_head_is_identity() -> None:
    model = PointCNNClassification(
        in_channels=6,
        num_classes=0,
        spatial_dim=3,
        channels=[32, 64, 128],
        kernel_sizes=[8, 8, 8],
        ratios=[0.0, 0.5, 0.5],
        hidden_channels=[16, 32, 64],
        dilations=[1, 1, 1],
    )
    assert isinstance(model.head, torch.nn.Identity)


def test_pointcnn_segmentation_num_classes_zero_head_is_identity() -> None:
    model = PointCNNSegmentation(
        in_channels=6,
        num_classes=0,
        spatial_dim=3,
        channels=[32, 64, 128],
        kernel_sizes=[8, 8, 8],
        ratios=[0.0, 0.5, 0.5],
        hidden_channels=[16, 32, 64],
        dilations=[1, 1, 1],
    )
    assert isinstance(model.head, torch.nn.Identity)


@pytest.mark.parametrize(
    "task",
    [
        pytest.param("classification", id="classification"),
        pytest.param("semantic-segmentation", id="segmentation"),
    ],
)
def test_pointcnn_norm_reaches_every_layer(task: Any) -> None:
    norm_kwargs = {"eps": 1e-3}
    model = create_model("pointcnn-base", task=task, in_channels=6, num_classes=10, norm_kwargs=norm_kwargs)
    norms = [module for module in model.modules() if isinstance(module, nn.BatchNorm1d)]
    assert norms
    assert all(norm.eps == 1e-3 for norm in norms)

    model = create_model("pointcnn-base", task=task, in_channels=6, num_classes=10, norm="instance_norm")
    assert not any(isinstance(module, nn.BatchNorm1d) for module in model.modules())
