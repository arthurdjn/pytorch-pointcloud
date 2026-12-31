from typing import Any, Dict

import pytest
import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import MLP
from torch_geometric.nn.dense.linear import Linear as PyGLinear

from torch_pointcloud.layers.pvcnn_blocks import PVConv
from torch_pointcloud.models import create_model, model_info
from torch_pointcloud.models.pvcnn import PVCNNClassification, PVCNNPartSegmentation, PVCNNSegmentation


@pytest.fixture
def data() -> Dict[str, Tensor]:
    torch.manual_seed(42)
    lengths = torch.tensor([256, 512])
    pos = torch.randn(int(lengths.sum()), 3)
    x = torch.randn(int(lengths.sum()), 6)
    batch = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
    return dict(x=x, pos=pos, batch=batch)


@pytest.fixture
def model_clf() -> PVCNNClassification:
    return PVCNNClassification(
        in_channels=6,
        num_classes=10,
        channels=[32, 64, 128],
        global_channels=[64, 32],
        depths=[1, 1, 1],
        kernel_sizes=[3, 3, 3],
        resolutions=[8, 8, 8],
        use_se=False,
        normalize=True,
        dropout=0.0,
        global_pool="max",
        act="relu",
        act_kwargs=None,
        act_first=False,
        norm="batch_norm",
        norm_kwargs=None,
    )


@pytest.fixture
def model_seg() -> PVCNNSegmentation:
    return PVCNNSegmentation(
        in_channels=6,
        num_classes=10,
        channels=[32, 64, 128],
        global_channels=[64, 32],
        depths=[1, 1, 1],
        kernel_sizes=[3, 3, 3],
        resolutions=[8, 8, 8],
        spatial_dim=3,
        use_se=False,
        normalize=True,
        dropout=0.0,
        global_pool="max",
        act="relu",
        act_kwargs=None,
        act_first=False,
        norm="batch_norm",
        norm_kwargs=None,
    )


def test_pvcnn_classification_forward(model_clf: PVCNNClassification, data: Dict[str, Tensor]) -> None:
    logits = model_clf(data["x"], data["pos"], data["batch"])
    assert logits.shape == (int(data["batch"].max()) + 1, model_clf.num_classes)
    assert logits.dtype == data["x"].dtype


def test_pvcnn_segmentation_forward(model_seg: PVCNNSegmentation, data: Dict[str, Tensor]) -> None:
    logits = model_seg(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], model_seg.num_classes)
    assert logits.dtype == data["x"].dtype


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize("in_channels", [pytest.param(0, id="pos"), 1, 2, 3, 4])
@pytest.mark.parametrize(
    "model_cls, model_kwargs",
    [
        pytest.param(PVCNNSegmentation, {}, id="semantic"),
        pytest.param(PVCNNPartSegmentation, {"num_categories": 4}, id="part"),
    ],
)
def test_pvcnn_segmentation_takes_any_number_of_channels(
    model_cls: type, model_kwargs: Dict[str, Any], in_channels: int, data: Dict[str, Tensor]
) -> None:
    model = model_cls(
        in_channels=in_channels,
        num_classes=10,
        channels=[16, 32],
        global_channels=[16],
        depths=[1, 1],
        kernel_sizes=[3, 3],
        resolutions=[4, 4],
        **model_kwargs,
    )
    x = data["x"][:, :in_channels] if in_channels > 0 else None
    category = [torch.eye(4)[:2]] if model_kwargs else []
    logits = model(x, data["pos"], data["batch"], *category)
    assert model.in_channels == in_channels
    assert logits.shape == (data["pos"].shape[0], 10)


def test_pvcnn_classification_forward_features_and_head(
    model_clf: PVCNNClassification,
    data: Dict[str, Tensor],
) -> None:
    x = model_clf.forward_features(data["x"], data["pos"], data["batch"])
    assert x.dim() == 2
    logits = model_clf.forward_head(x, data["batch"])
    assert logits.shape == (int(data["batch"].max()) + 1, model_clf.num_classes)


def test_pvcnn_segmentation_forward_features_decoder_head(
    model_seg: PVCNNSegmentation,
    data: Dict[str, Tensor],
) -> None:
    x, intermediates = model_seg.forward_features(data["x"], data["pos"], data["batch"], return_intermediates=True)
    assert len(intermediates) > 0
    x = model_seg.forward_decoder(x, data["batch"], intermediates)
    assert x.shape[0] == data["pos"].shape[0]
    logits = model_seg.forward_head(x)
    assert logits.shape == (data["pos"].shape[0], model_seg.num_classes)


def test_pvcnn_classification_reset_classifier(model_clf: PVCNNClassification, data: Dict[str, Tensor]) -> None:
    model_clf.reset_classifier(num_classes=42)
    logits = model_clf(data["x"], data["pos"], data["batch"])
    assert logits.shape == (int(data["batch"].max()) + 1, 42)


def test_pvcnn_classification_reset_classifier_zero(model_clf: PVCNNClassification) -> None:
    model_clf.reset_classifier(num_classes=0)
    assert isinstance(model_clf.head, nn.Identity)


def test_pvcnn_segmentation_reset_classifier(model_seg: PVCNNSegmentation, data: Dict[str, Tensor]) -> None:
    model_seg.reset_classifier(num_classes=42)
    logits = model_seg(data["x"], data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], 42)


def test_pvcnn_segmentation_reset_classifier_zero(model_seg: PVCNNSegmentation) -> None:
    model_seg.reset_classifier(num_classes=0)
    assert isinstance(model_seg.head, nn.Identity)


def test_pvcnn_segmentation_num_classes_zero_head_is_identity_with_head_channels() -> None:
    model = PVCNNSegmentation(
        in_channels=6,
        num_classes=0,
        channels=[32, 64],
        global_channels=[64, 32],
        depths=[1, 1],
        kernel_sizes=[3, 3],
        resolutions=[8, 8],
        head_channels=[64, 32],
    )
    assert isinstance(model.head, nn.Identity)


def test_pvconv_voxel_branch_uses_generic_act_and_norm() -> None:
    """Default PVConv builds its voxel branch from the generic `act` / `norm` kwargs.

    No paper-specific defaults are baked into the block: `act="relu"` yields
    `nn.ReLU` and `norm="batch_norm"` (with `dim=3` inside Conv3dBlock) yields
    `nn.BatchNorm3d` with PyTorch's default eps.
    """
    from torch_pointcloud.layers.conv3d_blocks import Conv3dBlock

    pv = PVConv(in_channels=4, out_channels=8, kernel_size=3, resolution=4, act="relu")
    first = pv.voxel_layers[0]
    assert isinstance(first, Conv3dBlock)
    assert isinstance(first.norm, nn.BatchNorm3d)
    assert first.norm.eps == 1e-5
    assert isinstance(first.act, nn.ReLU)


def test_pvconv_voxel_kwargs_set_the_voxel_branch_apart() -> None:
    """`voxel_act`, `voxel_act_kwargs` and `voxel_norm_kwargs` reach the voxel convolutions only: the point MLP and
    the squeeze-and-excitation gate keep `act` / `norm_kwargs`."""
    from torch_pointcloud.layers.conv3d_blocks import Conv3dBlock

    pv = PVConv(
        in_channels=4,
        out_channels=8,
        kernel_size=3,
        resolution=4,
        use_se=True,
        act="relu",
        voxel_act="leaky_relu",
        voxel_act_kwargs={"negative_slope": 0.1},
        voxel_norm_kwargs={"eps": 1e-4},
    )
    blocks = [block for block in pv.voxel_layers if isinstance(block, Conv3dBlock)]
    assert len(blocks) == 2
    for block in blocks:
        assert isinstance(block.act, nn.LeakyReLU)
        assert block.act.negative_slope == 0.1
        assert isinstance(block.norm, nn.BatchNorm3d)
        assert block.norm.eps == 1e-4
    assert isinstance(pv.voxel_layers[-1].act, nn.ReLU)
    assert isinstance(pv.mlp.act, nn.ReLU)
    assert pv.mlp.norms[0].module.eps == 1e-5


@pytest.mark.parametrize(
    "name, model_cls",
    [
        pytest.param("pvcnn.s3dis-area5.mit-han-lab", PVCNNSegmentation, id="s3dis"),
        pytest.param("pvcnn-c0p25.shapenetpart.mit-han-lab", PVCNNPartSegmentation, id="shapenetpart"),
    ],
)
def test_pvcnn_mit_han_lab_hparams_rebuild_the_registered_model(name: str, model_cls: type) -> None:
    """The registered hparams alone build upstream's voxel branch (`LeakyReLU(0.1)`, `BatchNorm3d` with eps
    1e-4), so the class called on them is the registered model."""
    from torch_pointcloud.layers.conv3d_blocks import Conv3dBlock

    model = create_model(name)
    rebuilt = model_cls(**model_info(name)["hparams"])
    assert repr(rebuilt) == repr(model)
    blocks = [block for block in rebuilt.modules() if isinstance(block, Conv3dBlock)]
    assert blocks
    for block in blocks:
        assert isinstance(block.act, nn.LeakyReLU)
        assert isinstance(block.norm, nn.BatchNorm3d)
        assert block.norm.eps == 1e-4


def test_pvcnn_segmentation_with_head_channels_creates_mlp_head() -> None:
    """`head_channels` should swap the default Linear head for a multi-layer MLP that
    matches our paper-faithful registered model."""
    model = PVCNNSegmentation(
        in_channels=9,
        num_classes=13,
        channels=[32, 64],
        depths=[1, 1],
        kernel_sizes=[3, 3],
        resolutions=[8, 0],
        global_channels=[32, 16],
        head_channels=[24, 16],
        head_dropout=0.3,
    )
    head = model.head
    assert isinstance(head, MLP)
    # PyG MLP: 3 lins, 2 norms (last lin is plain).
    assert len(head.lins) == 3
    for lin, expected_out in zip(head.lins, (24, 16, 13)):
        assert isinstance(lin, PyGLinear)
        assert lin.out_channels == expected_out


@pytest.fixture
def model_part() -> PVCNNPartSegmentation:
    return PVCNNPartSegmentation(
        in_channels=6,
        num_classes=10,
        num_categories=4,
        channels=[32, 64, 128],
        depths=[1, 1, 1],
        kernel_sizes=[3, 3, 3],
        resolutions=[8, 8, 0],
        use_se=True,
        normalize=False,
        head_channels=[64, 32],
        head_dropout=0.2,
    )


@pytest.fixture
def category() -> Tensor:
    return torch.nn.functional.one_hot(torch.tensor([1, 3]), num_classes=4).float()


def test_pvcnn_part_segmentation_forward(
    model_part: PVCNNPartSegmentation, data: Dict[str, Tensor], category: Tensor
) -> None:
    logits = model_part(data["x"], data["pos"], data["batch"], category)
    assert logits.shape == (data["pos"].shape[0], model_part.num_classes)
    assert logits.dtype == data["x"].dtype


def test_pvcnn_part_segmentation_rejects_category_indices(
    model_part: PVCNNPartSegmentation, data: Dict[str, Tensor], category: Tensor
) -> None:
    with pytest.raises(ValueError, match="must be one-hot"):
        model_part(data["x"], data["pos"], data["batch"], category.argmax(dim=1))


def test_pvcnn_part_segmentation_forward_features_decoder_head(
    model_part: PVCNNPartSegmentation, data: Dict[str, Tensor], category: Tensor
) -> None:
    x, intermediates = model_part.forward_features(data["x"], data["pos"], data["batch"], return_intermediates=True)
    assert len(intermediates) == 3
    x = model_part.forward_decoder(x, data["batch"], category, intermediates)
    assert x.shape == (data["pos"].shape[0], model_part.num_features)
    assert model_part.num_features == 32 + 64 + 128 + 128 + 4
    assert torch.equal(x[:, -4:], category[data["batch"]])
    assert torch.equal(model_part.forward_head(x, pre_logits=True), x)
    logits = model_part.forward_head(x)
    assert logits.shape == (data["pos"].shape[0], model_part.num_classes)


@pytest.mark.parametrize(
    "model_cls",
    [
        pytest.param(PVCNNSegmentation, id="segmentation"),
        pytest.param(PVCNNPartSegmentation, id="part_segmentation"),
    ],
)
def test_pvcnn_head_dropout_per_hidden_layer(model_cls: type) -> None:
    hparams: Dict[str, Any] = dict(
        in_channels=6,
        num_classes=10,
        channels=[32, 64],
        depths=[1, 1],
        kernel_sizes=[3, 3],
        resolutions=[8, 0],
        head_channels=[64, 32],
    )
    if model_cls is PVCNNPartSegmentation:
        hparams["num_categories"] = 4

    assert model_cls(**hparams, head_dropout=0.2).head.dropout == [0.2, 0.2, 0.0]
    assert model_cls(**hparams, head_dropout=[0.2, 0.0]).head.dropout == [0.2, 0.0, 0.0]
    with pytest.raises(ValueError, match="`head_dropout` takes one value per `head_channels` entry"):
        model_cls(**hparams, head_dropout=[0.2, 0.2, 0.0])


def test_pvcnn_shapenetpart_head_dropout_skips_the_last_hidden_layer() -> None:
    model = create_model("pvcnn-c0p25.shapenetpart.mit-han-lab")
    assert isinstance(model.head, MLP)
    assert model.head.dropout == [0.2, 0.2, 0.0, 0.0]


def test_pvcnn_part_segmentation_reset_classifier(
    model_part: PVCNNPartSegmentation, data: Dict[str, Tensor], category: Tensor
) -> None:
    model_part.reset_classifier(num_classes=42)
    logits = model_part(data["x"], data["pos"], data["batch"], category)
    assert logits.shape == (data["pos"].shape[0], 42)

    model_part.reset_classifier(num_classes=0)
    assert isinstance(model_part.head, nn.Identity)
    features = model_part(data["x"], data["pos"], data["batch"], category)
    assert features.shape == (data["pos"].shape[0], model_part.num_features)
