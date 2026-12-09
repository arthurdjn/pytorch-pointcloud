from typing import Any, Dict

import pytest
import torch
from torch import Tensor

from torch_pointcloud.models import create_model
from torch_pointcloud.models.predator import (
    CrossAttentionBlock,
    EdgeConvBlock,
    OverlapAttention,
    PredatorDecoder,
    PredatorEncoder,
    PredatorOutput,
    PredatorRegistration,
)
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.imports import _PYG_LIB_AVAILABLE

pytestmark = pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")


def _create_model(**overrides: Any) -> PredatorRegistration:
    kwargs: Dict[str, Any] = dict(
        in_channels=1,
        stem_channels=8,
        encoder_channels=[16, 32, 64],
        depths=[1, 2, 2],
        decoder_channels=[[16], [12]],
        voxel_sizes=[0.1, 0.2],
        radii=[0.125, 0.25, 0.5],
        kp_sigma=[0.1, 0.2, 0.4],
        max_num_neighbors=[16, 16, 16],
        embed_dim=16,
        num_heads=4,
        k=4,
        distance_threshold=0.05,
        num_samples=200,
        max_iterations=500,
        max_validations=50,
    )
    kwargs.update(overrides)
    return PredatorRegistration(**kwargs)


def _pair(num_src: int = 600, num_ref: int = 700, seed: int = 0) -> Dict[str, Tensor]:
    torch.manual_seed(seed)
    return {
        DataKeys.POS: torch.rand(num_src, 3) * 2.0,
        DataKeys.BATCH: torch.zeros(num_src, dtype=torch.long),
        DataKeys.REF_POS: torch.rand(num_ref, 3) * 2.0,
        DataKeys.BATCH_REF_POS: torch.zeros(num_ref, dtype=torch.long),
    }


def _forward(model: PredatorRegistration, *pairs: Dict[str, Tensor]) -> PredatorOutput:
    pos = torch.cat([pair[DataKeys.POS] for pair in pairs])
    batch = torch.cat([pair[DataKeys.BATCH] + i for i, pair in enumerate(pairs)])
    ref_pos = torch.cat([pair[DataKeys.REF_POS] for pair in pairs])
    ref_batch = torch.cat([pair[DataKeys.BATCH_REF_POS] + i for i, pair in enumerate(pairs)])
    with torch.no_grad():
        return model(None, pos, batch, None, ref_pos, ref_batch)


def test_predator_encoder_stage_shapes() -> None:
    encoder = PredatorEncoder(
        1,
        stem_channels=8,
        encoder_channels=[16, 32],
        depths=[2, 1],
        voxel_sizes=[0.2],
        radii=[0.25, 0.5],
        kp_sigma=[0.2, 0.4],
        max_num_neighbors=[16, 16],
    )
    pos = torch.rand(300, 3)
    cloud = torch.cat([torch.zeros(150, dtype=torch.long), torch.ones(150, dtype=torch.long)])
    stages, groups = encoder(torch.ones(300, 1), pos, cloud, torch.zeros(300, dtype=torch.long))
    assert len(stages) == len(groups) == 2
    assert stages[0]["x"].shape == (300, 16) and torch.equal(stages[0]["pos"], pos)
    assert stages[1]["x"].shape[1] == 32 and stages[1]["x"].size(0) < 300
    assert set(stages[1]["batch"].tolist()) == {0, 1} and groups[1].shape == stages[1]["batch"].shape
    assert [len(list(stage.children())) for stage in encoder.stages] == [3, 2]


def test_predator_encoder_rejects_inconsistent_configs() -> None:
    with pytest.raises(ValueError, match="one depth per stage"):
        PredatorEncoder(
            1,
            stem_channels=8,
            encoder_channels=[16, 32],
            depths=[1],
            voxel_sizes=[0.2],
            radii=[0.25, 0.5],
            kp_sigma=[0.2, 0.4],
            max_num_neighbors=[16, 16],
        )
    with pytest.raises(ValueError, match="radii"):
        PredatorEncoder(
            1,
            stem_channels=8,
            encoder_channels=[16, 32],
            depths=[1, 1],
            voxel_sizes=[0.2],
            radii=[0.25],
            kp_sigma=[0.2, 0.4],
            max_num_neighbors=[16, 16],
        )


def test_edge_conv_block_is_per_cloud() -> None:
    block = EdgeConvBlock(8, k=4).eval()
    x, pos = torch.randn(40, 8), torch.rand(40, 3)
    batch = torch.cat([torch.zeros(25, dtype=torch.long), torch.ones(15, dtype=torch.long)])
    with torch.no_grad():
        out = block(x, pos, batch, 2)
        first = block(x[:25], pos[:25], batch[:25], 1)
    assert out.shape == (40, 8)
    assert torch.allclose(out[:25], first, atol=1e-5)


def test_cross_attention_block_attends_to_its_pair_only() -> None:
    block = CrossAttentionBlock(8, num_heads=2).eval()
    x, memory = torch.randn(30, 8), torch.randn(20, 8)
    batch = torch.cat([torch.zeros(10, dtype=torch.long), torch.ones(20, dtype=torch.long)])
    memory_batch = torch.cat([torch.zeros(12, dtype=torch.long), torch.ones(8, dtype=torch.long)])
    with torch.no_grad():
        out = block(x, batch, memory, memory_batch, 2)
        first = block(x[:10], batch[:10], memory[:12], memory_batch[:12], 1)
    assert out.shape == (30, 8)
    assert torch.allclose(out[:10], first, atol=1e-5)


def test_overlap_attention_rejects_unknown_layers() -> None:
    with pytest.raises(ValueError, match="Unknown overlap attention layers"):
        OverlapAttention(8, num_heads=2, k=4, layers=["self", "global"])


def test_predator_decoder_rejects_mismatched_stages() -> None:
    with pytest.raises(ValueError, match="one decoder stage per encoder stage transition"):
        PredatorDecoder(18, skip_channels=[16, 32], decoder_channels=[[16]], radii=[0.1, 0.2, 0.4])


def test_predator_forward_decode_shapes() -> None:
    model = _create_model().eval()
    data = _pair()
    output = _forward(model, data)
    registration = model.decode(output, generator=torch.Generator().manual_seed(0))
    assert model.num_features == 10
    assert torch.equal(output["src_pos"], data[DataKeys.POS]) and torch.equal(output["ref_pos"], data[DataKeys.REF_POS])
    assert output["src_feats"].shape == (600, 10) and output["ref_feats"].shape == (700, 10)
    assert torch.allclose(output["src_feats"].norm(dim=1), torch.ones(600), atol=1e-5)
    for key in ("src_overlap", "src_saliency", "ref_overlap", "ref_saliency"):
        assert ((output[key] >= 0) & (output[key] <= 1)).all()
    assert registration["transform"].shape == (1, 4, 4)
    rotation = registration["transform"][0, :3, :3]
    assert torch.allclose(rotation @ rotation.T, torch.eye(3), atol=1e-4)
    num_matches = registration["src_points"].size(0)
    assert 0 < num_matches <= 200
    assert registration["ref_points"].shape == (num_matches, 3) and registration["batch"].shape == (num_matches,)


def test_predator_batch_matches_single_pairs() -> None:
    model = _create_model().eval()
    first, second = _pair(seed=0), _pair(500, 550, seed=1)
    out = _forward(model, first, second)
    for pair, data in enumerate((first, second)):
        alone = _forward(model, data)
        for key in ("src_feats", "src_overlap", "src_saliency"):
            assert torch.allclose(out[key][out["src_batch"] == pair], alone[key], atol=1e-4)
        for ref_key in ("ref_feats", "ref_overlap", "ref_saliency"):
            assert torch.allclose(out[ref_key][out["ref_batch"] == pair], alone[ref_key], atol=1e-4)
    assert model.decode(out)["transform"].shape == (2, 4, 4)


def test_predator_sample_points_follows_the_scores() -> None:
    model = _create_model(num_samples=3)
    scores = torch.tensor([0.0, 1.0, 1.0, 1.0, 0.5, 0.5])
    batch = torch.tensor([0, 0, 0, 0, 1, 1])
    index = model.sample_points(scores, batch, 2, torch.Generator().manual_seed(0))
    # A cloud of more points keeps the three of positive score; a smaller one keeps all of its points.
    assert index.tolist() == [1, 2, 3, 4, 5]


def test_predator_decode_recovers_a_known_transform() -> None:
    model = _create_model(num_samples=100)
    pos = torch.rand(100, 3)
    feats = torch.nn.functional.normalize(torch.randn(100, 10), dim=1)
    ones, batch = torch.ones(100), torch.zeros(100, dtype=torch.long)
    output: PredatorOutput = {
        "src_pos": pos,
        "src_batch": batch,
        "src_feats": feats,
        "src_overlap": ones,
        "src_saliency": ones,
        "ref_pos": pos + torch.tensor([0.3, -0.1, 0.2]),
        "ref_batch": batch,
        "ref_feats": feats,
        "ref_overlap": ones,
        "ref_saliency": ones,
    }
    registration = model.decode(output, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(registration["transform"][0, :3, 3], torch.tensor([0.3, -0.1, 0.2]), atol=1e-4)
    assert registration["src_points"].size(0) == 100


def test_predator_x_none_uses_constant_feature() -> None:
    model = _create_model().eval()
    data = _pair()
    with torch.no_grad():
        a = _forward(model, data)
        b = model(
            torch.ones(600, 1),
            data[DataKeys.POS],
            data[DataKeys.BATCH],
            torch.ones(700, 1),
            data[DataKeys.REF_POS],
            data[DataKeys.BATCH_REF_POS],
        )
    assert torch.equal(a["src_feats"], b["src_feats"])


@pytest.mark.parametrize(
    ("name", "num_features"),
    [
        pytest.param("predator.3dmatch.prs-eth", 32, id="3dmatch"),
        pytest.param("predator.kitti.prs-eth", 32, id="kitti"),
        pytest.param("predator.modelnet40.prs-eth", 96, id="modelnet40"),
    ],
)
def test_registered_predator_builds(name: str, num_features: int) -> None:
    model = create_model(name, task="registration")
    assert isinstance(model, PredatorRegistration)
    assert model.num_features == num_features


def test_edge_conv_block_uses_every_other_point_of_a_small_cloud() -> None:
    block = EdgeConvBlock(8, k=4).eval()
    x, pos = torch.randn(13, 8), torch.rand(13, 3)
    batch = torch.cat([torch.zeros(10, dtype=torch.long), torch.ones(3, dtype=torch.long)])
    with torch.no_grad():
        out = block(x, pos, batch, 2)
        large = block(x[:10], pos[:10], batch[:10], 1)
        small = block(x[10:], pos[10:], batch[10:] - 1, 1)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[:10], large, atol=1e-5) and torch.allclose(out[10:], small, atol=1e-5)
