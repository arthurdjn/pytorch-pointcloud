from typing import Any, Dict, List

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from torch_pointcloud.models import create_model
from torch_pointcloud.models.predator import (
    OverlapAttention,
    PredatorCrossAttentionBlock,
    PredatorDecoder,
    PredatorEdgeConvBlock,
    PredatorOutput,
    PredatorRegistration,
)
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.imports import _PYG_LIB_AVAILABLE
from torch_pointcloud.utils.types import FeaturesDict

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


def test_overlap_attention_updates_the_reference_from_the_updated_source() -> None:
    torch.manual_seed(0)
    module = OverlapAttention(8, num_heads=2, k=4, layers=["cross"]).eval()
    src_x, ref_x = torch.randn(20, 8), torch.randn(15, 8)
    src_pos, ref_pos = torch.rand(20, 3), torch.rand(15, 3)
    cross = module.layers[0]
    with torch.no_grad():
        out_src, out_ref = module(src_x, src_pos, ref_x, ref_pos)
        expected_src = src_x + cross(src_x, ref_x)
        expected_ref = ref_x + cross(ref_x, expected_src)
    assert torch.allclose(out_src, expected_src, atol=1e-6) and torch.allclose(out_ref, expected_ref, atol=1e-6)


def test_overlap_attention_rejects_unknown_layers() -> None:
    with pytest.raises(ValueError, match="Unknown overlap attention layers"):
        OverlapAttention(8, num_heads=2, k=4, layers=["self", "global"])


def test_predator_decoder_rejects_mismatched_stages() -> None:
    with pytest.raises(ValueError, match="one decoder stage per encoder stage transition"):
        PredatorDecoder(18, skip_channels=[16, 32], decoder_channels=[[16]])


def test_predator_forward_decode_shapes() -> None:
    model = _create_model().eval()
    data = _pair()
    output = _forward(model, data)
    registration = model.decode(output, generator=torch.Generator().manual_seed(0))
    assert model.num_features == 64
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


def test_predator_decoder_copies_the_nearest_coarse_features() -> None:
    torch.manual_seed(0)
    decoder = PredatorDecoder(6, skip_channels=[4], decoder_channels=[[5]])
    batch = torch.arange(2).repeat_interleave(10)
    fine: FeaturesDict = {"x": torch.randn(20, 4), "pos": torch.rand(20, 3), "batch": batch}
    coarse: FeaturesDict = {"x": torch.empty(20, 0), "pos": torch.rand(20, 3), "batch": batch}
    x = torch.randn(20, 6)
    same_cloud = batch.unsqueeze(1) == batch.unsqueeze(0)
    distances = torch.cdist(fine["pos"], coarse["pos"]).masked_fill(~same_cloud, torch.inf)
    expected = decoder.stages[0](torch.cat([x[distances.argmin(dim=1)], fine["x"]], dim=1))
    assert torch.allclose(decoder(x, [fine, coarse], num_pairs=1), expected, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_predator_decoder_keeps_its_statistics_under_autocast() -> None:
    torch.manual_seed(0)
    decoder = PredatorDecoder(8, [4, 4], [[16], [12]]).cuda()
    stages: List[FeaturesDict] = [
        {
            "x": torch.randn(n, 4, device="cuda") + 0.5,
            "pos": torch.rand(n, 3, device="cuda"),
            "batch": torch.arange(2, device="cuda").repeat_interleave(n // 2),
        }
        for n in (20000, 10000, 20)
    ]
    x = torch.randn(20, 8, device="cuda") + 0.5
    with torch.no_grad():
        expected = decoder(x, stages, num_pairs=1)
        with torch.autocast("cuda", dtype=torch.float16):
            out = decoder(x, stages, num_pairs=1)
    assert torch.linalg.norm(out.float() - expected) < 0.05 * torch.linalg.norm(expected)


def test_predator_rejects_a_pair_with_an_empty_cloud() -> None:
    model = _create_model()
    first, second = _pair(seed=0), _pair(seed=1)
    second[DataKeys.REF_POS], second[DataKeys.BATCH_REF_POS] = torch.zeros(0, 3), torch.zeros(0, dtype=torch.long)
    with pytest.raises(ValueError, match="source and reference points"):
        _forward(model, first, second)


def test_predator_rejects_a_cloud_of_a_single_coarse_point() -> None:
    data = _pair()
    data[DataKeys.REF_POS] = data[DataKeys.REF_POS] * 0.01
    with pytest.raises(ValueError, match="at least two points"):
        _forward(_create_model().eval(), data)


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_predator_sample_points_takes_a_cpu_generator_on_cuda() -> None:
    model = _create_model(num_samples=50)
    scores, batch = torch.rand(300), torch.arange(3).repeat_interleave(100)
    expected = model.sample_points(scores, batch, 3, torch.Generator().manual_seed(0))
    index = model.sample_points(scores.cuda(), batch.cuda(), 3, torch.Generator().manual_seed(0))
    assert torch.equal(index.cpu(), expected)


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
        pytest.param("predator.3dmatch.prs-eth", 1024, id="3dmatch"),
        pytest.param("predator.kitti.prs-eth", 2048, id="kitti"),
        pytest.param("predator.modelnet40.prs-eth", 2048, id="modelnet40"),
    ],
)
def test_registered_predator_builds(name: str, num_features: int) -> None:
    model = create_model(name, task="registration")
    assert isinstance(model, PredatorRegistration)
    assert model.num_features == num_features


def _dense_edge_conv(x: Tensor, neighbors: Tensor, weight: Tensor) -> Tensor:
    center = x.unsqueeze(1).expand(-1, neighbors.size(1), -1)
    edges = torch.cat([center, x[neighbors] - center], dim=2) @ weight.T  # (N, k, C)
    edges = F.instance_norm(edges.permute(2, 0, 1).unsqueeze(0))  # (1, C, N, k)
    return F.leaky_relu(edges, negative_slope=0.2).amax(dim=3).squeeze(0).T


def test_predator_edge_conv_block_matches_dense_edge_convolutions() -> None:
    torch.manual_seed(0)
    block = PredatorEdgeConvBlock(8, k=4).eval()
    x, pos = torch.randn(30, 8), torch.rand(30, 3)
    neighbors = torch.cdist(pos, pos).topk(5, dim=1, largest=False).indices[:, 1:]
    with torch.no_grad():
        out = block(x, pos)
        x1 = _dense_edge_conv(x, neighbors, block.lin1.weight)
        x2 = _dense_edge_conv(x1, neighbors, block.lin2.weight)
        fused = torch.cat([x, x1, x2], dim=1) @ block.lin3.weight.T
        expected = F.leaky_relu(F.instance_norm(fused.T.unsqueeze(0)).squeeze(0).T, negative_slope=0.2)
    assert out.shape == (30, 8)
    assert torch.allclose(out, expected, atol=1e-5)


def test_predator_edge_conv_block_uses_every_other_point_of_a_small_cloud() -> None:
    torch.manual_seed(0)
    block = PredatorEdgeConvBlock(8, k=10).eval()
    fewer_neighbors = PredatorEdgeConvBlock(8, k=2).eval()
    fewer_neighbors.load_state_dict(block.state_dict())
    x, pos = torch.randn(3, 8), torch.rand(3, 3)
    with torch.no_grad():
        out = block(x, pos)
        expected = fewer_neighbors(x, pos)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, expected, atol=1e-6)


@pytest.mark.parametrize("num_points", [0, 1])
def test_predator_edge_conv_block_rejects_a_cloud_without_edges(num_points: int) -> None:
    with pytest.raises(ValueError, match="at least two points"):
        PredatorEdgeConvBlock(8, k=4)(torch.randn(num_points, 8), torch.rand(num_points, 3))


def test_predator_edge_conv_block_backward_reaches_every_layer() -> None:
    block = PredatorEdgeConvBlock(8, k=4)
    out = block(torch.randn(20, 8), torch.rand(20, 3))
    out.sum().backward()
    for linear in (block.lin1, block.lin2, block.lin3):
        assert linear.weight.grad is not None and linear.weight.grad.abs().sum() > 0


def test_predator_cross_attention_block_ignores_the_order_of_the_other_cloud() -> None:
    torch.manual_seed(0)
    block = PredatorCrossAttentionBlock(8, num_heads=2).eval()
    x, memory = torch.randn(12, 8), torch.randn(9, 8)
    with torch.no_grad():
        out = block(x, memory)
        shuffled = block(x, memory[torch.randperm(9)])
    assert out.shape == (12, 8)
    assert torch.allclose(out, shuffled, atol=1e-5)


def test_predator_cross_attention_block_follows_the_points_of_its_cloud() -> None:
    torch.manual_seed(0)
    block = PredatorCrossAttentionBlock(8, num_heads=2).eval()
    x, memory = torch.randn(12, 8), torch.randn(9, 8)
    order = torch.randperm(12)
    with torch.no_grad():
        out = block(x, memory)
        permuted = block(x[order], memory)
    assert torch.allclose(out[order], permuted, atol=1e-5)
    assert not torch.allclose(out, block(x, torch.randn(9, 8)), atol=1e-3)
