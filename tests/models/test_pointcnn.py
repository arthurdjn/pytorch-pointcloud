from typing import Dict

import pytest
import torch
from torch import Tensor
from torch_geometric.nn import BatchNorm, GraphNorm, InstanceNorm, LayerNorm

from torch_pointcloud.models.pointcnn import PointCNNClassification, PointCNNDecoderBlock, PointCNNSegmentation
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


@pytest.mark.parametrize("norm", ["batch_norm", "layer_norm", "instance_norm", "graph_norm"])
def test_pointcnn_classification_forward_with_norm(norm: str, data: Dict[str, Tensor]) -> None:
    model = PointCNNClassification(
        in_channels=6,
        num_classes=10,
        channels=[32, 64, 128],
        kernel_sizes=[8, 8, 8],
        ratios=[0.0, 0.5, 0.5],
        hidden_channels=[16, 32, 64],
        dilations=[1, 1, 1],
        norm=norm,
    )
    logits = model(data["x"], data["pos"], data["batch"])
    assert logits.shape == (2, 10)


@pytest.mark.parametrize(
    "norm, norm_cls",
    [
        pytest.param("batch_norm", BatchNorm, id="batch-norm"),
        pytest.param("layer_norm", LayerNorm, id="layer-norm"),
        pytest.param("instance_norm", InstanceNorm, id="instance-norm"),
        pytest.param("graph_norm", GraphNorm, id="graph-norm"),
    ],
)
def test_pointcnn_segmentation_forward_with_norm(norm: str, norm_cls: type, data: Dict[str, Tensor]) -> None:
    model = PointCNNSegmentation(
        in_channels=6,
        num_classes=10,
        channels=[32, 64, 128],
        kernel_sizes=[8, 8, 8],
        ratios=[0.0, 0.5, 0.5],
        hidden_channels=[16, 32, 64],
        dilations=[1, 1, 1],
        norm=norm,
    )
    logits = model(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], 10)
    for block in model.decoder.blocks:
        assert isinstance(block, PointCNNDecoderBlock)
        assert isinstance(block.fuse.norms[0], norm_cls)
