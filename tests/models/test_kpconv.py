from typing import Any, Dict

import numpy as np
import pytest
import torch
from torch import Tensor
from torch_geometric.utils import scatter

from torch_pointcloud.layers.voxel_grid_pool import VoxelGridPool
from torch_pointcloud.models.kpconv import (
    KPConvEncoder,
    KPFCNNClassification,
    KPFCNNEncoderBlock,
    KPFCNNSegmentation,
)
from torch_pointcloud.ops.cluster import radius_graph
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
    pos = torch.rand(int(lengths.sum()), 3) * 0.3
    features = torch.randn(int(lengths.sum()), 3)
    batch = torch.repeat_interleave(torch.arange(len(lengths)), lengths)

    # Dummy edge_index connecting each point to 16 nearest indices
    row = torch.arange(len(pos)).repeat_interleave(16)
    cumsum = torch.cat([torch.tensor([0]), torch.cumsum(lengths, dim=0)])
    col = torch.cat([torch.arange(int(lengths[i])).repeat(16) + cumsum[i] for i in range(len(lengths))])
    edge_index = torch.stack([row, col])

    return dict(
        features=features,
        pos=pos,
        batch=batch,
        edge_index=edge_index,
    )


def test_encoder_block(data: Dict[str, Tensor]) -> None:
    block = KPFCNNEncoderBlock(
        depth=2,
        radius=0.1,
        max_num_neighbors=16,
        spatial_dim=3,
        in_channels=3,
        out_channels=32,
        kernel_size=15,
        kp_radius=0.1,
        kp_sigma=0.1,
        downsample=None,
    )

    out_x, out_pos, out_batch = block(data["features"], data["pos"], data["batch"])
    assert out_x.shape == (len(data["pos"]), 32)
    assert out_pos.shape == data["pos"].shape
    assert out_batch.shape == data["batch"].shape

    block = KPFCNNEncoderBlock(
        depth=2,
        radius=0.1,
        max_num_neighbors=16,
        spatial_dim=3,
        in_channels=3,
        out_channels=32,
        kernel_size=15,
        kp_radius=0.1,
        kp_sigma=0.1,
        downsample=VoxelGridPool(grid_size=0.5),
    )

    out_x, out_pos, out_batch, inverse = block(
        data["features"],
        data["pos"],
        data["batch"],
        return_inverse=True,
    )
    assert out_x.shape[1] == 32
    assert out_x.shape[0] == out_pos.shape[0] == out_batch.shape[0]
    assert len(out_pos) < len(data["pos"])  # Should be downsampled
    assert inverse.shape == (len(data["pos"]),)


def _create_encoder(**overrides: Any) -> KPConvEncoder:
    kwargs: Dict[str, Any] = dict(
        stem_channels=8,
        encoder_channels=[8, 16],
        depths=[1, 2],
        voxel_sizes=[0.05],
        radii=[0.1, 0.2],
        kp_sigma=[0.1, 0.2],
        max_num_neighbors=[8, 8],
        norm="group_norm",
        norm_kwargs={"num_groups": 4},
    )
    kwargs.update(overrides)
    return KPConvEncoder(1, **kwargs)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        pytest.param({"depths": [1]}, "one depth per stage", id="depths"),
        pytest.param({"voxel_sizes": []}, "one voxel size", id="voxel-sizes"),
        pytest.param({"radii": [0.1]}, "radii", id="radii"),
    ],
)
def test_kpconv_encoder_rejects_inconsistent_configs(overrides: Dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _create_encoder(**overrides)


def test_kpconv_encoder_stages() -> None:
    encoder = _create_encoder(depths=[2, 1])
    pos, batch = torch.rand(300, 3), torch.arange(2).repeat_interleave(150)
    fine, coarse = encoder(torch.ones(300, 1), pos, batch)
    assert fine["x"].shape == (300, 8) and torch.equal(fine["pos"], pos) and torch.equal(fine["batch"], batch)
    assert coarse["x"].shape == (coarse["pos"].size(0), 16) and set(coarse["batch"].tolist()) == {0, 1}
    assert [len(list(stage.children())) for stage in encoder.stages] == [3, 2]


def test_kpconv_encoder_normalizes_over_norm_batch() -> None:
    torch.manual_seed(0)
    encoder = _create_encoder().eval()
    pos, batch = torch.rand(300, 3), torch.arange(2).repeat_interleave(150)
    x = torch.rand(300, 1)
    alone = encoder(x[:150], pos[:150], batch[:150])
    per_cloud, together = encoder(x, pos, batch), encoder(x, pos, batch, torch.zeros_like(batch))
    assert torch.allclose(per_cloud[0]["x"][:150], alone[0]["x"], atol=1e-5)
    assert not torch.allclose(together[0]["x"][:150], alone[0]["x"], atol=1e-3)


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu"),
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")),
    ],
)
def test_kpconv_encoder_counts_the_cells_from_the_corner_of_each_cloud(device: str) -> None:
    """Coordinates in millimetres lie on cell boundaries, where the cell follows the rounding of the arithmetic."""
    torch.manual_seed(0)
    voxel_size = 0.05
    encoder = _create_encoder(voxel_sizes=[voxel_size]).to(device).eval()
    pos = (torch.randint(-400, 400, (3000, 3)).double() / 500).float()
    pos[1500:] += torch.tensor([0.31, -0.17, 0.05])
    cloud = torch.arange(2).repeat_interleave(1500)
    with torch.no_grad():
        _, coarse = encoder(torch.ones(3000, 1, device=device), pos.to(device), cloud.to(device))

    # The float32 arithmetic of the reference: a multiplication for the corner, a division for the cell.
    size, inverse_size = np.float32(voxel_size), np.float32(1.0 / voxel_size)
    expected = []
    for index in range(2):
        points = pos[cloud == index].numpy()
        corner = np.floor(points.min(axis=0) * inverse_size) * size
        cells = torch.from_numpy(((points - corner) / size).astype(np.int64))
        inverse = torch.unique(cells, dim=0, return_inverse=True)[1]
        expected.append(scatter(torch.from_numpy(points), inverse, dim=0, reduce="mean"))

    world_cells = torch.unique(torch.floor(pos[:1500] / voxel_size), dim=0).size(0)
    assert world_cells != expected[0].size(0)
    for index in range(2):
        pooled = coarse["pos"][coarse["batch"] == index].cpu()
        assert pooled.size(0) == expected[index].size(0)
        distances = torch.cdist(expected[index], pooled, compute_mode="donot_use_mm_for_euclid_dist")
        assert distances.min(dim=1).values.max().item() < 1e-6


@pytest.fixture
def model_clf() -> KPFCNNClassification:
    return KPFCNNClassification(
        in_channels=3,
        num_classes=10,
        encoder_depths=[2, 2],
        encoder_channels=[32, 64],
        encoder_num_neighbors=[16, 16],
        grid_sizes=[0.1],
        radii=[0.1, 0.2],
        kernel_size=15,
        kp_radius=0.1,
        kp_sigma=0.1,
    )


@pytest.fixture
def model_seg() -> KPFCNNSegmentation:
    return KPFCNNSegmentation(
        in_channels=3,
        num_classes=10,
        encoder_depths=[2, 2],
        encoder_channels=[32, 64],
        encoder_num_neighbors=[16, 16],
        fp_channels=[[32], [16]],
        grid_sizes=[0.1],
        radii=[0.1, 0.2],
        kernel_size=15,
        kp_radius=0.1,
        kp_sigma=0.1,
    )


def test_kpconv_clf_forward(model_clf: KPFCNNClassification, data: Dict[str, Tensor]) -> None:
    logits = model_clf(data["features"], data["pos"], data["batch"])
    assert logits.shape == (data["batch"].max() + 1, model_clf.num_classes)


def test_kpconv_clf_forward_x_none_uses_pos(model_clf: KPFCNNClassification, data: Dict[str, Tensor]) -> None:
    with pytest.warns(FutureWarning, match="Got `x=None`"):
        logits = model_clf(None, data["pos"], data["batch"])
    assert logits.shape == (data["batch"].max() + 1, model_clf.num_classes)


@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize(
    "stem_kwargs",
    [
        pytest.param({"stem_channels": None}, id="no-stem"),
        pytest.param({"stem_channels": 16, "stem_type": "linear"}, id="linear"),
        pytest.param({"stem_channels": 16, "stem_type": "kpconv"}, id="kpconv"),
    ],
)
@pytest.mark.parametrize(
    "model_cls, model_kwargs",
    [
        pytest.param(KPFCNNClassification, {}, id="classification"),
        pytest.param(KPFCNNSegmentation, {"fp_channels": [[32], [16]]}, id="segmentation"),
    ],
)
def test_kpconv_without_input_channels_uses_pos(
    model_cls: type, model_kwargs: Dict[str, Any], stem_kwargs: Dict[str, Any], data: Dict[str, Tensor]
) -> None:
    config: Dict[str, Any] = dict(
        num_classes=10,
        encoder_depths=[2, 2],
        encoder_channels=[32, 64],
        encoder_num_neighbors=[16, 16],
        grid_sizes=[0.1],
        radii=[0.1, 0.2],
        kernel_size=15,
        kp_radius=0.1,
        kp_sigma=0.1,
        **model_kwargs,
        **stem_kwargs,
    )
    model = model_cls(in_channels=0, **config).eval()
    reference = model_cls(in_channels=3, **config).eval()
    reference.load_state_dict(model.state_dict())

    logits = model(None, data["pos"], data["batch"])
    assert torch.equal(logits, reference(data["pos"], data["pos"], data["batch"]))


def test_kpconv_clf_forward_x_none_channel_mismatch_raises(data: Dict[str, Tensor]) -> None:
    model = KPFCNNClassification(
        in_channels=6,
        num_classes=10,
        encoder_depths=[2, 2],
        encoder_channels=[32, 64],
        encoder_num_neighbors=[16, 16],
        grid_sizes=[0.1],
        radii=[0.1, 0.2],
        kernel_size=15,
        kp_radius=0.1,
        kp_sigma=0.1,
    )
    with pytest.raises(ValueError, match="in_channels=6"):
        model(None, data["pos"], data["batch"])


def test_kpconv_seg_forward_x_none_channel_mismatch_raises(data: Dict[str, Tensor]) -> None:
    model = KPFCNNSegmentation(
        in_channels=6,
        num_classes=10,
        encoder_depths=[2, 2],
        encoder_channels=[32, 64],
        encoder_num_neighbors=[16, 16],
        fp_channels=[[32], [16]],
        grid_sizes=[0.1],
        radii=[0.1, 0.2],
        kernel_size=15,
        kp_radius=0.1,
        kp_sigma=0.1,
    )
    with pytest.raises(ValueError, match="in_channels=6"):
        model(None, data["pos"], data["batch"])


def test_kpconv_clf_reset_classifier(model_clf: KPFCNNClassification, data: Dict[str, Tensor]) -> None:
    new_num_classes = 20
    model_clf.reset_classifier(new_num_classes)

    assert model_clf.num_classes == new_num_classes
    assert model_clf.head.out_features == new_num_classes
    logits = model_clf(data["features"], data["pos"], data["batch"])
    assert logits.shape == (data["batch"].max() + 1, new_num_classes)


def test_kpconv_clf_reset_classifier_keeps_current_pooling(model_clf: KPFCNNClassification) -> None:
    model_clf.reset_classifier(10, global_pool="mean")
    pool = model_clf.global_pool
    model_clf.reset_classifier(7)
    assert model_clf.global_pool is pool
    assert type(pool).__name__ == "MeanPool"


def test_kpconv_clf_forward_features(model_clf: KPFCNNClassification, data: Dict[str, Tensor]) -> None:
    out_x, out_pos, out_batch = model_clf.forward_features(data["features"], data["pos"], data["batch"])
    assert out_x.dim() == 2
    assert out_pos.dim() == 2
    assert out_batch.dim() == 1

    out_x, out_pos, out_batch, intermediates = model_clf.forward_features(
        data["features"],
        data["pos"],
        data["batch"],
        return_intermediates=True,
    )
    assert len(intermediates) == len(model_clf.encoder.blocks) - 1
    for intermediate in intermediates:
        assert "x" in intermediate
        assert "pos" in intermediate
        assert "batch" in intermediate
        if "pooling_inverse" in intermediate:
            assert intermediate["pooling_inverse"].dim() == 1


def test_kpconv_clf_forward_features_and_head(model_clf: KPFCNNClassification, data: Dict[str, Tensor]) -> None:
    out_x, _, out_batch = model_clf.forward_features(data["features"], data["pos"], data["batch"])
    logits = model_clf.forward_head(out_x, out_batch)
    assert logits.shape == (data["batch"].max() + 1, model_clf.num_classes)


def test_kpconv_seg_forward(model_seg: KPFCNNSegmentation, data: Dict[str, Tensor]) -> None:
    logits = model_seg(data["features"], data["pos"], data["batch"])
    assert logits.shape == (data["pos"].shape[0], model_seg.num_classes)


def test_kpconv_seg_forward_features(model_seg: KPFCNNSegmentation, data: Dict[str, Tensor]) -> None:
    out_x, out_pos, out_batch = model_seg.forward_features(data["features"], data["pos"], data["batch"])
    assert out_x.shape[0] == out_pos.shape[0] == out_batch.shape[0]
    assert out_x.dim() == 2
    assert out_pos.dim() == 2
    assert out_batch.dim() == 1


def test_kpconv_seg_forward_features_and_head(model_seg: KPFCNNSegmentation, data: Dict[str, Tensor]) -> None:
    out_x, out_pos, out_batch, intermediates = model_seg.forward_features(
        data["features"],
        data["pos"],
        data["batch"],
        return_intermediates=True,
    )

    out_x = model_seg.forward_decoder(out_x, out_pos, out_batch, intermediates)
    logits = model_seg.forward_head(out_x)
    assert logits.shape == (data["pos"].shape[0], model_seg.num_classes)


def test_kpconv_seg_reset_classifier_keeps_head_channels() -> None:
    model = KPFCNNSegmentation(
        in_channels=3,
        num_classes=10,
        encoder_depths=[2, 2],
        encoder_channels=[32, 64],
        encoder_num_neighbors=[16, 16],
        fp_channels=[[32], [16]],
        grid_sizes=[0.1],
        radii=[0.1, 0.2],
        kernel_size=15,
        kp_radius=0.1,
        kp_sigma=0.1,
        head_channels=[8],
    )
    model.reset_classifier(num_classes=7)
    assert isinstance(model.head, torch.nn.Sequential)
    assert model.head[-1].out_features == 7
    hidden = model.head[0]
    assert isinstance(hidden, torch.nn.Sequential)
    assert hidden[0].out_features == 8


def test_kpconv_fixture_has_neighbors_within_the_first_radius(data: Dict[str, Tensor]) -> None:
    edge_index = radius_graph(data["pos"], r=0.1, batch=data["batch"], max_num_neighbors=16, loop=False)
    num_neighbors = edge_index[1].bincount(minlength=data["pos"].size(0))
    assert num_neighbors.float().mean() > 8


def test_kpconv_seg_logits_depend_on_neighbors_of_the_same_cloud_only(
    model_seg: KPFCNNSegmentation, data: Dict[str, Tensor]
) -> None:
    model_seg.eval()
    features = data["features"].clone()
    features[0] += 10.0
    with torch.no_grad():
        logits = model_seg(data["features"], data["pos"], data["batch"])
        logits_changed = model_seg(features, data["pos"], data["batch"])

    changed = (logits - logits_changed).abs().amax(dim=1) > 1e-6
    assert changed[1:256].any()
    assert not changed[256:].any()


def test_kpconv_encoder_unsorted_batch_raises(model_seg: KPFCNNSegmentation, data: Dict[str, Tensor]) -> None:
    perm = torch.randperm(data["pos"].size(0))
    with pytest.raises(ValueError, match="must be sorted"):
        model_seg.forward_features(data["features"][perm], data["pos"][perm], data["batch"][perm])
