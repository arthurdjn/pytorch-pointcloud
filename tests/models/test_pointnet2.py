from typing import Dict

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from torch_pointcloud.models import create_model, model_info
from torch_pointcloud.models.pointnet2 import (
    PointNet2Classification,
    PointNet2Encoder,
    PointNet2PartSegmentation,
    PointNet2Segmentation,
)
from torch_pointcloud.utils.data import DataKeys, collate, select_inputs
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
def model_clf() -> PointNet2Classification:
    return PointNet2Classification(
        in_channels=6,
        num_classes=10,
        stem_channels=None,
        sa_channels=[[32, 64], [64, 128]],
        aggr_channels=None,
        ratios=[0.5, 0.5],
        radii=[0.2, 0.4],
        num_neighbors=[16, 16],
        spatial_dim=3,
        act="relu",
        act_kwargs=None,
        act_first=False,
        norm="batch_norm",
        norm_kwargs=None,
        bias=False,
        use_pos=True,
        sa_aggr="max",
        dropout=0.0,
        global_pool="max",
    )


@pytest.fixture
def model_seg() -> PointNet2Segmentation:
    return PointNet2Segmentation(
        in_channels=6,
        num_classes=10,
        stem_channels=None,
        sa_channels=[[32, 64], [64, 128]],
        aggr_channels=None,
        fp_channels=[[64, 64], [64, 32]],
        ratios=[0.5, 0.5],
        radii=[0.2, 0.4],
        num_neighbors=[16, 16],
        spatial_dim=3,
        act="relu",
        act_kwargs=None,
        act_first=False,
        norm="batch_norm",
        norm_kwargs=None,
        bias=False,
        use_pos=True,
        sa_aggr="max",
        dropout=0.0,
    )


def test_pointnet2_classification_head_per_layer_dropout() -> None:
    model = PointNet2Classification(
        in_channels=6,
        num_classes=10,
        sa_channels=[[32, 64], [64, 128]],
        ratios=[0.5, 0.5],
        radii=[0.2, 0.4],
        num_neighbors=[16, 16],
        head_channels=[64, 32],
        dropout=[0.4, 0.5],
    )
    assert model.head.dropout == [0.4, 0.5, 0.0]
    with pytest.raises(ValueError, match="one rate per head layer"):
        PointNet2Classification(
            in_channels=6,
            num_classes=10,
            sa_channels=[[32, 64], [64, 128]],
            ratios=[0.5, 0.5],
            radii=[0.2, 0.4],
            num_neighbors=[16, 16],
            head_channels=[64, 32],
            dropout=[0.4],
        )


def test_pointnet2_classification_forward(model_clf: PointNet2Classification, data: Dict[str, Tensor]) -> None:
    logits = model_clf(data["x"], data["pos"], data["batch"])
    assert logits.shape == (int(data["batch"].max()) + 1, model_clf.num_classes)
    assert logits.dtype == data["x"].dtype


def test_pointnet2_classification_reset_classifier(model_clf: PointNet2Classification, data: Dict[str, Tensor]) -> None:
    model_clf.reset_classifier(num_classes=42)
    logits = model_clf(data["x"], data["pos"], data["batch"])
    assert logits.shape == (int(data["batch"].max()) + 1, 42)


def test_pointnet2_segmentation_forward(model_seg: PointNet2Segmentation, data: Dict[str, Tensor]) -> None:
    logits = model_seg(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], model_seg.num_classes)
    assert logits.dtype == data["x"].dtype


def test_pointnet2_segmentation_reset_classifier(model_seg: PointNet2Segmentation, data: Dict[str, Tensor]) -> None:
    model_seg.reset_classifier(num_classes=42)
    logits = model_seg(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], 42)


def test_pointnet2_classification_forward_features_and_head(
    model_clf: PointNet2Classification,
    data: Dict[str, Tensor],
) -> None:
    x, _, batch = model_clf.forward_features(data["x"], data["pos"], data["batch"])
    assert x.shape[0] == batch.shape[0]
    logits = model_clf.forward_head(x, batch)
    assert logits.shape == (int(data["batch"].max()) + 1, model_clf.num_classes)


def test_pointnet2_segmentation_forward_features_decoder_head(
    model_seg: PointNet2Segmentation,
    data: Dict[str, Tensor],
) -> None:
    x, pos, batch, intermediates = model_seg.forward_features(
        data["x"], data["pos"], data["batch"], return_intermediates=True
    )
    assert len(intermediates) > 0
    x = model_seg.forward_decoder(x, pos, batch, intermediates)
    assert x.shape[0] == data["pos"].shape[0]
    logits = model_seg.forward_head(x)
    assert logits.shape == (data["pos"].shape[0], model_seg.num_classes)


def test_pointnet2_encoder_num_points_and_pos_first(data: Dict[str, Tensor]) -> None:
    encoder = PointNet2Encoder(
        in_channels=6,
        sa_channels=[[32, 64], [64, 128]],
        num_points=[128, 32],
        radii=[0.2, 0.4],
        num_neighbors=[16, 16],
        normalize_pos=False,
        pos_first=True,
    )
    x, pos, batch = encoder(data["x"], data["pos"], data["batch"])
    # `num_points` samples a fixed number of centroids per scene, regardless of the scene sizes
    assert x.shape == (2 * 32, 128)
    assert pos.shape == (2 * 32, 3)
    assert batch.shape == (2 * 32,)


def test_pointnet2_encoder_needs_ratios_or_num_points() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        PointNet2Encoder(in_channels=6, sa_channels=[[32, 64]], radii=[0.2], num_neighbors=[16])
    with pytest.raises(ValueError, match="exactly one"):
        PointNet2Encoder(
            in_channels=6, sa_channels=[[32, 64]], ratios=[0.5], num_points=[128], radii=[0.2], num_neighbors=[16]
        )


def test_pointnet2_classification_num_classes_zero_returns_features(data: Dict[str, Tensor]) -> None:
    model = PointNet2Classification(
        in_channels=6,
        num_classes=0,
        sa_channels=[[32, 64], [64, 128]],
        ratios=[0.5, 0.5],
        radii=[0.2, 0.4],
        num_neighbors=[16, 16],
        head_channels=[32],
    )
    assert isinstance(model.head, torch.nn.Identity)
    out = model(data["x"], data["pos"], data["batch"])
    assert out.shape == (int(data["batch"].max()) + 1, model.num_features)


def test_pointnet2_reset_classifier_keeps_current_pooling(model_clf: PointNet2Classification) -> None:
    model_clf.reset_classifier(10, global_pool="mean")
    pool = model_clf.global_pool
    model_clf.reset_classifier(5)
    assert model_clf.global_pool is pool
    assert type(pool).__name__ == "MeanPool"


@pytest.fixture
def model_part() -> PointNet2PartSegmentation:
    return PointNet2PartSegmentation(
        in_channels=6,
        num_classes=10,
        num_categories=4,
        sa_channels=[[32, 64], [64, 128]],
        global_channels=[128, 256],
        fp_channels=[[64, 64], [64, 32], [32, 32]],
        head_channels=[32],
        num_points=[64, 16],
        radii=[0.2, 0.4],
        num_neighbors=[16, 16],
        bias=True,
        dropout=0.5,
    )


@pytest.fixture
def category() -> Tensor:
    return torch.nn.functional.one_hot(torch.tensor([1, 3]), num_classes=4).float()


def test_pointnet2_part_segmentation_forward(
    model_part: PointNet2PartSegmentation, data: Dict[str, Tensor], category: Tensor
) -> None:
    logits = model_part(data["x"], data["pos"], data["batch"], category)
    assert logits.shape == (data["pos"].shape[0], model_part.num_classes)
    assert logits.dtype == data["x"].dtype


def test_pointnet2_part_segmentation_rejects_category_indices(
    model_part: PointNet2PartSegmentation, data: Dict[str, Tensor], category: Tensor
) -> None:
    with pytest.raises(ValueError, match="must be one-hot"):
        model_part(data["x"], data["pos"], data["batch"], category.argmax(dim=1))


def test_pointnet2_part_segmentation_forward_features_decoder_head(
    model_part: PointNet2PartSegmentation, data: Dict[str, Tensor], category: Tensor
) -> None:
    x, pos, batch, intermediates = model_part.forward_features(
        data["x"], data["pos"], data["batch"], return_intermediates=True
    )
    assert x.shape == (2, 256)
    assert pos.shape == (2, 3)
    assert torch.equal(batch, torch.arange(2))
    assert [skip["x"].shape[1] for skip in intermediates] == [6, 64, 128]
    assert [skip["pos"].shape[0] for skip in intermediates] == [data["pos"].shape[0], 128, 32]
    x = model_part.forward_decoder(x, pos, batch, category, intermediates)
    assert x.shape == (data["pos"].shape[0], model_part.num_features)
    assert torch.equal(model_part.forward_head(x, pre_logits=True), x)
    logits = model_part.forward_head(x)
    assert logits.shape == (data["pos"].shape[0], model_part.num_classes)


def test_pointnet2_part_segmentation_finest_skip_concatenates_pos_and_category(
    model_part: PointNet2PartSegmentation,
) -> None:
    assert model_part.decoder.skip_channels == [128, 64, 6 + 3 + 4]
    model = PointNet2PartSegmentation(
        in_channels=6,
        num_classes=10,
        num_categories=4,
        sa_channels=[[32, 64], [64, 128]],
        global_channels=[128, 256],
        fp_channels=[[64, 64], [64, 32], [32, 32]],
        num_points=[64, 16],
        radii=[0.2, 0.4],
        num_neighbors=[16, 16],
        use_category=False,
    )
    assert model.decoder.skip_channels == [128, 64, 6 + 3]


def test_pointnet2_part_segmentation_ignores_the_category_when_disabled(data: Dict[str, Tensor]) -> None:
    model = PointNet2PartSegmentation(
        in_channels=6,
        num_classes=10,
        num_categories=4,
        sa_channels=[[32, 64], [64, 128]],
        global_channels=[128, 256],
        fp_channels=[[64, 64], [64, 32], [32, 32]],
        num_points=[64, 16],
        radii=[0.2, 0.4],
        num_neighbors=[16, 16],
        use_category=False,
    ).eval()
    one_hot = torch.nn.functional.one_hot(torch.tensor([1, 3]), num_classes=4).float()
    other = torch.nn.functional.one_hot(torch.tensor([0, 2]), num_classes=4).float()
    with torch.no_grad():
        assert torch.equal(
            model(data["x"], data["pos"], data["batch"], one_hot), model(data["x"], data["pos"], data["batch"], other)
        )


def test_pointnet2_part_segmentation_reset_classifier(
    model_part: PointNet2PartSegmentation, data: Dict[str, Tensor], category: Tensor
) -> None:
    model_part.reset_classifier(num_classes=42)
    logits = model_part(data["x"], data["pos"], data["batch"], category)
    assert logits.shape == (data["pos"].shape[0], 42)

    model_part.reset_classifier(num_classes=0)
    assert isinstance(model_part.head, nn.Identity)
    features = model_part(data["x"], data["pos"], data["batch"], category)
    assert features.shape == (data["pos"].shape[0], model_part.num_features)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("pointnet2-ssg.shapenetpart.mit-han-lab", id="ssg"),
        pytest.param("pointnet2-msg.shapenetpart.mit-han-lab", id="msg"),
    ],
)
def test_pointnet2_shapenetpart_hparams_set_the_reference_neighbor_ops(name: str) -> None:
    model = PointNet2PartSegmentation(**model_info(name)["hparams"])
    assert all(sa.sort_neighbors for sa in model.encoder.sa_blocks)
    assert all(fp.eps == 1e-10 for fp in model.decoder.fp_blocks)


@pytest.mark.parametrize("name", ["pointnet2-ssg.modelnet40.xu-yan", "pointnet2-msg.modelnet40.xu-yan"])
def test_pointnet2_modelnet40_hparams_sort_the_neighbors(name: str) -> None:
    model = PointNet2Classification(**model_info(name)["hparams"])
    assert all(sa.sort_neighbors for sa in model.encoder.sa_blocks)


def test_pointnet2_s3dis_hparams_set_the_reference_neighbor_ops() -> None:
    model = PointNet2Segmentation(**model_info("pointnet2.s3dis-area5.xu-yan")["hparams"])
    assert all(sa.sort_neighbors for sa in model.encoder.sa_blocks)
    assert all(fp.eps == 1e-8 for fp in model.decoder.fp_blocks)


def test_pointnet2_msg_modelnet40_transform_feeds_the_normals() -> None:
    torch.manual_seed(0)
    info = model_info("pointnet2-msg.modelnet40.xu-yan")
    sample = {DataKeys.POS: torch.rand(2048, 3), DataKeys.NORMAL: torch.randn(2048, 3)}
    transform = info["transform"]
    assert transform is not None
    batch = collate([transform(sample)])
    x, _, _ = select_inputs(batch, info["input_keys"])
    assert x is not None and x.shape == (1024, info["hparams"]["in_channels"])
    assert torch.equal(x, batch[DataKeys.NORMAL])


def test_pointnet2_segmentation_interpolates_every_level_from_three_neighbors(model_seg: PointNet2Segmentation) -> None:
    assert model_seg.fp_k is None
    assert [fp.k for fp in model_seg.decoder.fp_blocks] == [3, 3]


def test_pointnet2_part_segmentation_copies_the_global_feature(model_part: PointNet2PartSegmentation) -> None:
    ks = [fp.k for fp in model_part.decoder.fp_blocks]
    assert ks[0] == 1 and all(k == 3 for k in ks[1:])


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("pointnet2-ssg.shapenetpart.mit-han-lab", id="pointnet2"),
        pytest.param("dgcnn.shapenetpart.an-tao", id="dgcnn"),
        pytest.param("pointnext-sm.shapenetpart.openpoints", id="pointnext"),
        pytest.param("curvenet.shapenetpart.tiange-xiang", id="curvenet"),
        pytest.param("point-mae-base.shapenetpart.yatian-pang", id="point-mae"),
        pytest.param("point-m2ae-base.shapenetpart.renrui-zhang", id="point-m2ae"),
        pytest.param("pointgpt-s.shapenetpart.guangyan-chen", id="pointgpt"),
        pytest.param("recon.shapenetpart.zekun-qi", id="recon"),
        pytest.param("point2vec.shapenetpart.karim-knaebel", id="point2vec"),
    ],
)
def test_part_segmentation_rejects_category_indices(name: str) -> None:
    model = create_model(name, task="part-segmentation", pretrained=False).eval()
    pos = torch.rand(256, 3)
    batch = torch.arange(2).repeat_interleave(128)
    x = torch.rand(256, model.in_channels) if model.in_channels > 0 else None
    with pytest.raises(ValueError, match="one-hot"):
        model(x, pos, batch, torch.tensor([0, 3]))
