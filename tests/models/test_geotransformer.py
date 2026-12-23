from typing import Any, Dict, List

import numpy as np
import pytest
import torch
from torch import Tensor
from torch_geometric.nn import MLP
from torch_geometric.utils import scatter

from torch_pointcloud.losses import GeoTransformerLoss
from torch_pointcloud.models import create_model
from torch_pointcloud.models.geotransformer import (
    GeometricTransformer,
    GeoTransformerDecoder,
    GeoTransformerRegistration,
    KPConvEncoder,
)
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.imports import _PYG_LIB_AVAILABLE
from torch_pointcloud.utils.types import FeaturesDict

pytestmark = pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")


def _create_model(**overrides: Any) -> GeoTransformerRegistration:
    kwargs: Dict[str, Any] = dict(
        in_channels=1,
        stem_channels=8,
        encoder_channels=[16, 32, 64],
        decoder_channels=[32, 16],
        voxel_sizes=[0.1, 0.2],
        radii=[0.125, 0.25, 0.5],
        kp_sigma=[0.1, 0.2, 0.4],
        max_num_neighbors=[16, 16, 16],
        num_groups=4,
        embed_dim=32,
        coarse_channels=32,
        num_heads=4,
        depth=1,
        sigma_d=0.2,
        num_points_in_patch=16,
        matching_radius=0.05,
        acceptance_radius=0.1,
        num_correspondences=32,
        num_targets=16,
        num_sinkhorn_iterations=10,
    )
    kwargs.update(overrides)
    return GeoTransformerRegistration(**kwargs)


def _pair(num_src: int = 600, num_ref: int = 700, seed: int = 0) -> Dict[str, Tensor]:
    torch.manual_seed(seed)
    pos = torch.rand(num_src, 3) * 2.0
    ref_pos = torch.rand(num_ref, 3) * 2.0
    transform = torch.eye(4)
    transform[:3, 3] = torch.tensor([0.1, -0.2, 0.05])
    return {
        DataKeys.POS: pos,
        DataKeys.BATCH: torch.zeros(num_src, dtype=torch.long),
        DataKeys.REF_POS: ref_pos,
        DataKeys.BATCH_REF_POS: torch.zeros(num_ref, dtype=torch.long),
        DataKeys.TRANSFORM: transform.unsqueeze(0),
    }


def test_geometric_transformer_runs_on_a_single_superpoint() -> None:
    transformer = GeometricTransformer(24, 32, 16, 4, 1, 0.2, 15.0, 3)
    src_feats, ref_feats = transformer(
        torch.rand(1, 1, 3), torch.rand(1, 5, 3), torch.randn(1, 1, 24), torch.randn(1, 5, 24)
    )
    assert src_feats.shape == (1, 1, 16) and ref_feats.shape == (1, 5, 16)


def test_geometric_transformer_shapes() -> None:
    transformer = GeometricTransformer(24, 32, 16, 4, 1, 0.2, 15.0, 3)
    src, ref = torch.rand(1, 10, 3), torch.rand(1, 12, 3)
    src_feats, ref_feats = transformer(src, ref, torch.randn(1, 10, 24), torch.randn(1, 12, 24))
    assert src_feats.shape == (1, 10, 16)
    assert ref_feats.shape == (1, 12, 16)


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


def test_geotransformer_decoder_copies_the_nearest_coarse_features() -> None:
    torch.manual_seed(0)
    decoder = GeoTransformerDecoder(6, skip_channels=[2, 4], decoder_channels=[8, 5], num_groups=4)
    batch = torch.arange(2).repeat_interleave(10)
    stages: List[FeaturesDict] = [
        {"x": torch.randn(20, channels), "pos": torch.rand(20, 3), "batch": batch} for channels in (2, 4, 6)
    ]
    out = decoder(stages, num_pairs=1)
    assert out["x"].shape == (20, 5) and torch.equal(out["pos"], stages[0]["pos"])

    layer = decoder.layers[0]
    assert isinstance(layer, MLP)
    same_cloud = batch.unsqueeze(1) == batch.unsqueeze(0)
    distances = torch.cdist(stages[1]["pos"], stages[2]["pos"]).masked_fill(~same_cloud, torch.inf)
    x = layer(torch.cat([stages[2]["x"][distances.argmin(dim=1)], stages[1]["x"]], dim=1))
    distances = torch.cdist(stages[0]["pos"], stages[1]["pos"]).masked_fill(~same_cloud, torch.inf)
    x = decoder.layers[1](torch.cat([x[distances.argmin(dim=1)], stages[0]["x"]], dim=1))
    assert torch.allclose(out["x"], x, atol=1e-5)

    with pytest.raises(ValueError, match="decoder layer"):
        GeoTransformerDecoder(6, skip_channels=[4], decoder_channels=[8, 8])


@pytest.mark.parametrize(
    ("batch", "ref_batch"),
    [
        pytest.param([0, 0, 1, 1], [0, 0, 0, 0], id="last-reference-empty"),
        pytest.param([0, 0, 1, 1], [1, 1, 1, 1], id="first-reference-empty"),
        pytest.param([0, 0, 0, 0], [0, 0, 1, 1], id="last-source-empty"),
        pytest.param([], [], id="no-pair"),
    ],
)
def test_geotransformer_rejects_a_pair_with_an_empty_cloud(batch: List[int], ref_batch: List[int]) -> None:
    model = _create_model()
    pos, ref_pos = torch.rand(len(batch), 3), torch.rand(len(ref_batch), 3)
    with pytest.raises(ValueError, match="source and reference points"):
        model(
            None,
            pos,
            torch.tensor(batch, dtype=torch.long),
            None,
            ref_pos,
            torch.tensor(ref_batch, dtype=torch.long),
        )


def test_geotransformer_forward_decode_shapes() -> None:
    model = _create_model().eval()
    data = _pair()
    with torch.no_grad():
        fine, coarse = model.forward_features(
            None, data[DataKeys.POS], data[DataKeys.BATCH], None, data[DataKeys.REF_POS], data[DataKeys.BATCH_REF_POS]
        )
        output = model.forward_head(fine, coarse)
        registration = model.decode(output)
    assert fine["x"].shape[1] == model.num_features == 16
    assert set(fine["batch"].tolist()) == {0, 1}
    num_corr = output["node_corr_batch"].numel()
    assert 0 < num_corr <= 32
    assert output["matching_scores"].shape == (num_corr, 17, 17)
    assert output["ref_patch_points"].shape == (num_corr, 16, 3)
    assert output["src_feats_c"].shape[1] == 32
    assert torch.allclose(output["src_feats_c"].norm(dim=1), torch.ones(output["src_feats_c"].size(0)), atol=1e-4)
    assert "gt_node_corr_indices" not in output
    assert registration["transform"].shape == (1, 4, 4)
    assert torch.allclose(registration["transform"][0, 3], torch.tensor([0.0, 0.0, 0.0, 1.0]))
    rotation = registration["transform"][0, :3, :3]
    assert torch.allclose(rotation @ rotation.T, torch.eye(3), atol=1e-4)
    assert registration["src_points"].shape == registration["ref_points"].shape
    assert registration["scores"].shape[0] == registration["batch"].shape[0] == registration["src_points"].shape[0]


def test_geotransformer_batch_matches_single_pairs() -> None:
    model = _create_model().eval()
    first, second = _pair(seed=0), _pair(600, 650, seed=1)
    with torch.no_grad():
        out_first = model(
            None,
            first[DataKeys.POS],
            first[DataKeys.BATCH],
            None,
            first[DataKeys.REF_POS],
            first[DataKeys.BATCH_REF_POS],
        )
        out_second = model(
            None,
            second[DataKeys.POS],
            second[DataKeys.BATCH],
            None,
            second[DataKeys.REF_POS],
            second[DataKeys.BATCH_REF_POS],
        )
        out = model(
            None,
            torch.cat([first[DataKeys.POS], second[DataKeys.POS]]),
            torch.cat([first[DataKeys.BATCH], second[DataKeys.BATCH] + 1]),
            None,
            torch.cat([first[DataKeys.REF_POS], second[DataKeys.REF_POS]]),
            torch.cat([first[DataKeys.BATCH_REF_POS], second[DataKeys.BATCH_REF_POS] + 1]),
        )
    transforms = model.decode(out)["transform"]
    assert transforms.shape == (2, 4, 4)
    for pair, out_alone in enumerate((out_first, out_second)):
        selected = out["node_corr_batch"] == pair
        assert torch.equal(out["src_node_corr_indices"][selected], out_alone["src_node_corr_indices"])
        assert torch.equal(out["ref_node_corr_indices"][selected], out_alone["ref_node_corr_indices"])
        assert torch.allclose(out["matching_scores"][selected], out_alone["matching_scores"], atol=1e-4)
        assert torch.allclose(transforms[pair], model.decode(out_alone)["transform"][0], atol=1e-4)


def test_geotransformer_decode_without_point_correspondences_is_identity() -> None:
    """No patch assignment above `confidence_threshold` leaves a pair without point correspondences."""
    model = _create_model(confidence_threshold=2.0).eval()
    first, second = _pair(seed=0), _pair(500, 550, seed=1)
    with torch.no_grad():
        out = model(
            None,
            torch.cat([first[DataKeys.POS], second[DataKeys.POS]]),
            torch.cat([first[DataKeys.BATCH], second[DataKeys.BATCH] + 1]),
            None,
            torch.cat([first[DataKeys.REF_POS], second[DataKeys.REF_POS]]),
            torch.cat([first[DataKeys.BATCH_REF_POS], second[DataKeys.BATCH_REF_POS] + 1]),
        )
        registration = model.decode(out)
    assert out["node_corr_batch"].numel() > 0
    assert torch.equal(registration["transform"], torch.eye(4).repeat(2, 1, 1))
    assert registration["src_points"].shape == (0, 3) and registration["batch"].shape == (0,)


def test_geotransformer_decode_without_superpoint_correspondences_is_identity() -> None:
    """A training pair whose ground-truth transform leaves no overlap samples no patch pair."""
    model = _create_model().train()
    data = _pair()
    far = torch.eye(4).unsqueeze(0)
    far[0, :3, 3] = 100.0
    with torch.no_grad():
        out = model(
            None,
            data[DataKeys.POS],
            data[DataKeys.BATCH],
            None,
            data[DataKeys.REF_POS],
            data[DataKeys.BATCH_REF_POS],
            transform=far,
        )
        registration = model.decode(out)
    assert out["node_corr_batch"].numel() == 0
    assert torch.equal(registration["transform"], torch.eye(4).unsqueeze(0))
    assert registration["src_points"].shape == (0, 3) and registration["scores"].shape == (0,)


def test_geotransformer_runs_under_bfloat16_autocast() -> None:
    model = _create_model().eval()
    data = _pair()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(
            None, data[DataKeys.POS], data[DataKeys.BATCH], None, data[DataKeys.REF_POS], data[DataKeys.BATCH_REF_POS]
        )
        registration = model.decode(out)
    assert torch.isfinite(registration["transform"]).all()


def test_geotransformer_training_loss_of_a_batch_is_the_mean_of_pair_losses() -> None:
    model = _create_model(num_targets=1000).train()
    first, second = _pair(seed=0), _pair(500, 550, seed=1)
    criterion = GeoTransformerLoss(positive_radius=0.05)

    def loss(*pairs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        data = {
            key: torch.cat(
                [
                    pair[key] + (i if key in (DataKeys.BATCH, DataKeys.BATCH_REF_POS) else 0)
                    for i, pair in enumerate(pairs)
                ]
            )
            for key in (DataKeys.POS, DataKeys.BATCH, DataKeys.REF_POS, DataKeys.BATCH_REF_POS, DataKeys.TRANSFORM)
        }
        torch.manual_seed(0)
        output = model(
            None,
            data[DataKeys.POS],
            data[DataKeys.BATCH],
            None,
            data[DataKeys.REF_POS],
            data[DataKeys.BATCH_REF_POS],
            transform=data[DataKeys.TRANSFORM],
        )
        return criterion(output, data)

    batched, alone_first, alone_second = loss(first, second), loss(first), loss(second)
    expected = (alone_first["coarse_loss"] + alone_second["coarse_loss"]) / 2
    assert torch.allclose(batched["coarse_loss"], expected, atol=1e-5)


def test_geotransformer_training_uses_ground_truth_targets() -> None:
    model = _create_model(num_targets=4).train()
    data = _pair()
    with pytest.raises(ValueError, match="transform"):
        model(
            None, data[DataKeys.POS], data[DataKeys.BATCH], None, data[DataKeys.REF_POS], data[DataKeys.BATCH_REF_POS]
        )

    output = model(
        None,
        data[DataKeys.POS],
        data[DataKeys.BATCH],
        None,
        data[DataKeys.REF_POS],
        data[DataKeys.BATCH_REF_POS],
        transform=data[DataKeys.TRANSFORM],
    )
    assert output["gt_node_corr_indices"].shape[1] == 2
    assert output["node_corr_batch"].numel() == 4
    losses = GeoTransformerLoss(positive_radius=0.05)(output, data)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert model.transformer.in_proj.weight.grad is not None


def test_geotransformer_x_none_uses_constant_feature() -> None:
    model = _create_model().eval()
    data = _pair()
    ones = torch.ones(data[DataKeys.POS].size(0), 1)
    ref_ones = torch.ones(data[DataKeys.REF_POS].size(0), 1)
    with torch.no_grad():
        a = model(
            None, data[DataKeys.POS], data[DataKeys.BATCH], None, data[DataKeys.REF_POS], data[DataKeys.BATCH_REF_POS]
        )
        b = model(
            ones,
            data[DataKeys.POS],
            data[DataKeys.BATCH],
            ref_ones,
            data[DataKeys.REF_POS],
            data[DataKeys.BATCH_REF_POS],
        )
    assert torch.equal(a["matching_scores"], b["matching_scores"])


@pytest.mark.parametrize(
    "name",
    ["geotransformer.3dmatch.zheng-qin", "geotransformer.kitti.zheng-qin", "geotransformer.modelnet40.zheng-qin"],
)
def test_registered_geotransformer_builds(name: str) -> None:
    model = create_model(name, task="registration")
    assert isinstance(model, GeoTransformerRegistration)
    assert model.num_features == 256
