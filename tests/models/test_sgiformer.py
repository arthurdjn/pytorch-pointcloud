from typing import Any, Dict, List, Optional, Tuple, Type

import pytest
import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import BatchNorm, LayerNorm

from torch_pointcloud.models import model_info
from torch_pointcloud.models.sgiformer import (
    SGIFormerInstanceSegmentation,
    SGIFormerOutput,
    SGIFormerQueryDecoder,
    SGIFormerSourceLayer,
    checkpoint_filter_fn,
)
from torch_pointcloud.utils.data import DataKeys, collate, select_inputs
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _PYG_LIB_AVAILABLE, _SPCONV_AVAILABLE
from torch_pointcloud.utils.types import InstanceSegmentation3D

_REQUIRES_SPCONV = pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
_REQUIRES_CUDA = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
_REQUIRES_PYG_LIB = pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")


def _decoder() -> SGIFormerQueryDecoder:
    torch.manual_seed(0)
    return SGIFormerQueryDecoder(
        8,
        3,
        num_sampled_queries=3,
        num_learned_queries=2,
        sample_ratio=0.5,
        embed_dim=16,
        num_layers=2,
        num_heads=2,
        mlp_dim=32,
    ).eval()


def _source_layer() -> SGIFormerSourceLayer:
    torch.manual_seed(0)
    return SGIFormerSourceLayer(16, num_heads=2).eval()


def _model(**kwargs: Any) -> SGIFormerInstanceSegmentation:
    torch.manual_seed(0)
    hparams: Dict[str, Any] = dict(
        channels=(8, 16),
        depths=1,
        spatial_padding=8,
        num_sampled_queries=3,
        num_learned_queries=2,
        embed_dim=16,
        num_layers=1,
        num_heads=2,
        mlp_dim=32,
        num_instances=5,
    )
    hparams.update(kwargs)
    return SGIFormerInstanceSegmentation(6, 3, **hparams).eval()


def _decoder_inputs(sizes: List[Tuple[int, int, int]]) -> Tuple[Tensor, ...]:
    """Packed decoder inputs for scenes of (voxels, points, superpoints); every superpoint holds a point."""
    torch.manual_seed(0)
    x, pos, batch, superpoint_x, superpoint, superpoint_batch, inverse = [], [], [], [], [], [], []
    num_voxels = num_superpoints = 0
    for scene, (voxels, points, superpoints) in enumerate(sizes):
        x.append(torch.randn(voxels, 8))
        pos.append(torch.rand(voxels, 3) * 4)
        batch.append(torch.full((voxels,), scene))
        superpoint_x.append(torch.randn(superpoints, 8))
        superpoint_batch.append(torch.full((superpoints,), scene))
        ids = torch.cat([torch.arange(superpoints), torch.randint(0, superpoints, (points - superpoints,))])
        superpoint.append(ids + num_superpoints)
        inverse.append(torch.randint(0, voxels, (points,)) + num_voxels)
        num_voxels += voxels
        num_superpoints += superpoints
    return tuple(torch.cat(t) for t in (x, pos, batch, superpoint_x, superpoint, superpoint_batch, inverse))


def _dense_masks(instances: InstanceSegmentation3D, num_points: int) -> Tensor:
    masks = torch.zeros(instances["labels"].shape[0], num_points, dtype=torch.bool, device=instances["labels"].device)
    masks[tuple(instances["mask_index"])] = True
    return masks


def _scenes() -> List[Dict[str, Tensor]]:
    """Two voxelized scenes sharing the grid corner (7, 7, 7), so they get one spatial shape alone or collated."""
    torch.manual_seed(0)
    scenes = []
    for num_voxels, num_points in ((40, 70), (60, 90)):
        flat = torch.cat([torch.randperm(8**3 - 1)[: num_voxels - 1], torch.tensor([8**3 - 1])])
        pos_grid = torch.stack([flat // 64, flat // 8 % 8, flat % 8], dim=1)
        scene: Dict[str, Tensor] = {
            DataKeys.X: torch.randn(num_voxels, 6),
            DataKeys.POS: pos_grid * 0.02,
            DataKeys.POS_GRID: pos_grid,
            DataKeys.SUPERPOINT: torch.cat([torch.arange(9), torch.randint(0, 9, (num_points - 9,))]),
            DataKeys.INVERSE: torch.randint(0, num_voxels, (num_points,)),
        }
        scenes.append(scene)
    return scenes


def _inputs(scenes: List[Dict[str, Tensor]]) -> List[Tensor]:
    data = collate(scenes, batch_from=DataKeys.POS_GRID, cat_keys=[DataKeys.INVERSE])
    input_keys = model_info("sgiformer-small.scannet.lei-yao", task="instance-segmentation")["input_keys"]
    return [value.cuda() for value in select_inputs(data, input_keys)]


def test_source_layer_scenes_of_different_sizes_are_independent() -> None:
    layer = _source_layer()
    sources = [torch.randn(7, 16), torch.randn(3, 16)]
    pos = [torch.randn(7, 16), torch.randn(3, 16)]
    queries = torch.randn(2, 5, 16)

    with torch.no_grad():
        together = layer(sources, pos, queries)
        alone = layer(sources[1:], pos[1:], queries[1:])

    assert [source.shape for source in together] == [(7, 16), (3, 16)]
    torch.testing.assert_close(together[1], alone[0])


def test_source_layer_rejects_a_scene_without_sources() -> None:
    layer = _source_layer()
    with pytest.raises(ValueError, match="shorter"):
        layer([torch.randn(7, 16)], [torch.randn(7, 16)], torch.randn(2, 5, 16))


def test_source_layer_matches_the_two_attention_residuals() -> None:
    layer = _source_layer()
    source, pos, queries = torch.randn(6, 16), torch.randn(6, 16), torch.randn(1, 4, 16)

    with torch.no_grad():
        out = layer([source], [pos], queries)[0]
        target = (source + pos)[None]
        attended = layer.norm0(layer.cross_attn(target, queries, queries)[0][0] + source)
        target = (attended + pos)[None]
        expected = layer.norm1(layer.self_attn(target, target, attended[None])[0][0] + attended)

    torch.testing.assert_close(out, expected)


def test_source_layer_reads_the_positions_and_the_queries() -> None:
    layer = _source_layer()
    source, pos, queries = torch.randn(6, 16), torch.randn(6, 16), torch.randn(1, 4, 16)

    with torch.no_grad():
        out = layer([source], [pos], queries)[0]
        moved = layer([source], [pos + 1.0], queries)[0]
        requeried = layer([source], [pos], queries + 1.0)[0]

    assert not torch.allclose(out, moved)
    assert not torch.allclose(out, requeried)


def test_query_decoder_predicts_after_every_layer() -> None:
    decoder = _decoder()
    with torch.no_grad():
        predictions, voxel_class_logits, voxel_offsets = decoder(*_decoder_inputs([(12, 20, 5), (8, 15, 4)]))
    assert len(predictions) == 3
    for prediction in predictions:
        assert prediction["class_logits"].shape == (2, 5, 4)
        assert prediction["mask_logits"].shape == (5, 9)
    assert voxel_class_logits.shape == (20, 4)
    assert voxel_offsets.shape == (20, 3)


def test_query_decoder_samples_queries_from_the_most_confident_voxels() -> None:
    """The sampled queries only depend on the `sample_ratio` most confident voxels of the scene."""
    decoder = _decoder()
    torch.manual_seed(0)
    x = torch.randn(10, 8)
    logits = torch.zeros(10, 4)
    logits[:5, 0] = 10.0
    batch = torch.zeros(10, dtype=torch.long)
    with torch.no_grad():
        queries = decoder.sample_queries(x, logits, batch)
        changed = decoder.sample_queries(torch.cat([x[:5], torch.randn(5, 8)]), logits, batch)
    assert queries.shape == (1, 5, 16)
    torch.testing.assert_close(queries, changed)
    torch.testing.assert_close(queries[0, 3:], decoder.query_embed.weight)


def test_query_decoder_scenes_are_independent() -> None:
    """A scene's predictions do not depend on the other scenes of the batch."""
    decoder = _decoder()
    x, pos, batch, superpoint_x, superpoint, superpoint_batch, inverse = _decoder_inputs([(12, 20, 5), (8, 15, 4)])
    with torch.no_grad():
        together = decoder(x, pos, batch, superpoint_x, superpoint, superpoint_batch, inverse)
        alone = decoder(
            x[12:],
            pos[12:],
            batch[12:] - 1,
            superpoint_x[5:],
            superpoint[20:] - 5,
            superpoint_batch[5:] - 1,
            inverse[20:] - 12,
        )
    torch.testing.assert_close(together[0][-1]["class_logits"][1:], alone[0][-1]["class_logits"])
    torch.testing.assert_close(together[0][-1]["mask_logits"][:, 5:], alone[0][-1]["mask_logits"])
    torch.testing.assert_close(together[1][12:], alone[1])


def test_query_decoder_superpoint_positions_average_the_points() -> None:
    """Every point twice leaves the superpoint positions, the means of their shifted points, unchanged."""
    decoder = _decoder()
    x, pos, batch, superpoint_x, superpoint, superpoint_batch, inverse = _decoder_inputs([(12, 20, 5), (8, 15, 4)])
    with torch.no_grad():
        once = decoder(x, pos, batch, superpoint_x, superpoint, superpoint_batch, inverse)
        twice = decoder(x, pos, batch, superpoint_x, superpoint.repeat(2), superpoint_batch, inverse.repeat(2))
    torch.testing.assert_close(once[0][-1]["class_logits"], twice[0][-1]["class_logits"])
    torch.testing.assert_close(once[0][-1]["mask_logits"], twice[0][-1]["mask_logits"])


def test_query_decoder_reset_classifier() -> None:
    decoder = _decoder()
    mask_proj = decoder.mask_proj
    decoder.reset_classifier(6)
    decoder.eval()
    with torch.no_grad():
        predictions, voxel_class_logits, _ = decoder(*_decoder_inputs([(12, 20, 5)]))
    assert decoder.num_classes == 6
    assert predictions[-1]["class_logits"].shape == (1, 5, 7)
    assert voxel_class_logits.shape == (12, 7)
    assert decoder.mask_proj is mask_proj


@_REQUIRES_SPCONV
def test_checkpoint_filter_fn_maps_the_released_keys() -> None:
    model = _model(channels=(8, 16, 24), depths=2)
    expected = {
        "module.backbone.input_conv.0.weight": "encoder.stem.weight",
        "module.backbone.unet.blocks.block0.conv_branch.0.weight": "encoder.blocks.0.blocks.block0.conv_branch.0.module.weight",
        "module.backbone.unet.u.blocks.block0.conv_branch.2.weight": "encoder.blocks.1.blocks.block0.conv_branch.2.weight",
        "module.backbone.unet.u.u.blocks.block1.conv_branch.5.weight": "encoder.blocks.2.blocks.block1.conv_branch.5.weight",
        "module.backbone.unet.u.conv.0.running_var": "encoder.blocks.2.downsample.0.module.running_var",
        "module.backbone.unet.u.conv.2.weight": "encoder.blocks.2.downsample.2.weight",
        "module.backbone.unet.u.deconv.2.weight": "decoder.blocks.0.upsample.2.weight",
        "module.backbone.unet.deconv.0.bias": "decoder.blocks.1.upsample.0.module.bias",
        "module.backbone.unet.blocks_tail.block0.i_branch.0.weight": "decoder.blocks.1.blocks.block0.i_branch.weight",
        "module.backbone.unet.u.blocks_tail.block1.conv_branch.3.weight": "decoder.blocks.0.blocks.block1.conv_branch.3.module.weight",
        "module.backbone.output_layer.0.bias": "decoder.output_layer.0.module.bias",
        "module.decoder.vx_seg_head.1.running_mean": "head.voxel_class_head.norms.0.module.running_mean",
        "module.decoder.vx_bias_head.3.weight": "head.voxel_offset_head.lins.1.weight",
        "module.decoder.rep_layer.1.weight": "head.query_sample_proj.1.weight",
        "module.decoder.cross_attn_layers.0.attn.out_proj.weight": "head.layers.0.cross_attn.out_proj.weight",
        "module.decoder.cross_attn_layers.0.norm.weight": "head.layers.0.norm0.weight",
        "module.decoder.feat_query_attn_layers.0.attn.in_proj_bias": "head.superpoint_layers.0.cross_attn.in_proj_bias",
        "module.decoder.feat_self_attn_layers.0.norm.bias": "head.superpoint_layers.0.norm1.bias",
        "module.decoder.ffn_layers.0.net.3.weight": "head.layers.0.mlp.lins.1.weight",
        "module.decoder.x_mask.0.weight": "head.mask_proj.lins.0.weight",
        "module.decoder.sp_pos.gauss_B": "head.pos_embedding.gauss_b",
        "module.decoder.out_cls.2.bias": "head.class_head.lins.1.bias",
    }
    state = checkpoint_filter_fn({key: torch.zeros(1) for key in expected}, model)
    assert list(state) == list(expected.values())
    assert set(expected.values()) <= set(model.state_dict())


@_REQUIRES_PYG_LIB
@pytest.mark.parametrize(
    "model_name",
    [
        pytest.param("sgiformer-small.scannet.lei-yao", id="scannet"),
        pytest.param("sgiformer-small.scannet200.lei-yao", id="scannet200"),
    ],
)
def test_registered_transform_runs_without_labels(model_name: str) -> None:
    """The voxel features hold the color and the mean position of their points, and `pos` is that position."""
    transform = model_info(model_name, task="instance-segmentation")["transform"]
    assert transform is not None
    torch.manual_seed(0)
    sample = {
        DataKeys.POS: torch.rand(500, 3) * 0.2,
        DataKeys.COLOR: torch.randint(0, 256, (500, 3)).float(),
        DataKeys.SUPERPOINT: torch.randint(0, 20, (500,)),
    }
    data = transform(sample)
    num_voxels = data[DataKeys.POS_GRID].shape[0]
    assert num_voxels < 500
    assert data[DataKeys.INVERSE].shape == (500,)
    assert data[DataKeys.X].shape == (num_voxels, 6)
    torch.testing.assert_close(data[DataKeys.X][:, 3:], data[DataKeys.POS])
    assert int(data[DataKeys.POS_GRID].min()) == 0


@_REQUIRES_PYG_LIB
@pytest.mark.parametrize(
    "model_name,segment,expected",
    [
        pytest.param("sgiformer-small.scannet.lei-yao", [0, 1, 2, 3, 20], [-1, -1, -1, 0, 17], id="scannet"),
        pytest.param(
            "sgiformer-small.scannet200.lei-yao", [0, 1, 2, 3, 4, 200], [-1, -1, 0, -1, 1, 197], id="scannet200"
        ),
    ],
)
def test_registered_transform_keeps_the_labels_per_point(
    model_name: str, segment: List[int], expected: List[int]
) -> None:
    """Wall and floor are no instance class; the labels stay at the resolution of the decoded masks."""
    transform = model_info(model_name, task="instance-segmentation")["transform"]
    assert transform is not None
    num_points = len(segment)
    data = transform(
        {
            DataKeys.POS: torch.rand(num_points, 3) * 0.01,
            DataKeys.COLOR: torch.zeros(num_points, 3),
            DataKeys.SUPERPOINT: torch.zeros(num_points, dtype=torch.long),
            DataKeys.SEGMENT: torch.tensor(segment),
        }
    )
    assert data[DataKeys.SEGMENT].tolist() == expected


@_REQUIRES_SPCONV
def test_decode_keeps_the_best_pairs_of_every_scene() -> None:
    """Hand-built output: 2 scenes of 3 and 2 superpoints, 4 queries, 3 classes."""
    model = _model()
    class_logits = torch.full((2, 4, 4), -10.0)
    class_logits[0, 0, 1] = 10.0  # scene 0, query 0: class 1
    class_logits[1, 2, 2] = 10.0  # scene 1, query 2: class 2
    mask_logits = torch.full((4, 5), -10.0)
    mask_logits[0, :2] = 10.0  # scene 0, query 0 covers its superpoints 0 and 1
    mask_logits[2, 4] = 10.0  # scene 1, query 2 covers its superpoint 1 (packed index 4)
    output: SGIFormerOutput = {
        "class_logits": class_logits,
        "mask_logits": mask_logits,
        "voxel_class_logits": torch.zeros(0, 4),
        "voxel_offsets": torch.zeros(0, 3),
        "superpoint_index": torch.tensor([0, 0, 1, 2, 3, 4, 4]),
        "superpoint_batch": torch.tensor([0, 0, 0, 1, 1]),
        "aux_outputs": [],
    }
    instances = model.decode(output)
    masks = _dense_masks(instances, 7)
    assert masks.shape == (10, 7)
    assert instances["batch"].tolist() == [0] * 5 + [1] * 5
    assert instances["labels"][[0, 5]].tolist() == [1, 2]
    torch.testing.assert_close(instances["scores"][[0, 5]], torch.ones(2), atol=1e-3, rtol=0)
    assert masks[0].tolist() == [True, True, True, False, False, False, False]
    assert masks[5].tolist() == [False, False, False, False, False, True, True]
    assert not masks[:5, 4:].any() and not masks[5:, :4].any()


@_REQUIRES_SPCONV
def test_decode_thresholds_the_mask_probabilities() -> None:
    """A superpoint joins a mask above `mask_threshold`; the mask score averages the positive-logit superpoints."""
    model = _model(num_instances=1, mask_threshold=0.55)
    class_logits = torch.full((1, 4, 4), -10.0)
    class_logits[0, 0, 0] = 10.0
    mask_logits = torch.full((4, 3), -10.0)
    mask_logits[0] = torch.tensor([0.1, 0.3, 2.0])  # probabilities 0.525, 0.574, 0.881
    output: SGIFormerOutput = {
        "class_logits": class_logits,
        "mask_logits": mask_logits,
        "voxel_class_logits": torch.zeros(0, 4),
        "voxel_offsets": torch.zeros(0, 3),
        "superpoint_index": torch.tensor([0, 1, 2]),
        "superpoint_batch": torch.tensor([0, 0, 0]),
        "aux_outputs": [],
    }
    instances = model.decode(output)
    assert _dense_masks(instances, 3).tolist() == [[False, True, True]]
    torch.testing.assert_close(instances["scores"], mask_logits[0].sigmoid().mean()[None], atol=1e-3, rtol=0)


@_REQUIRES_SPCONV
def test_decode_scores_half_precision_masks_in_single_precision() -> None:
    """One query over 600 superpoints of logit 1 scores sigmoid(1): a half-precision sum misses the fourth decimal."""
    model = _model(num_instances=1)
    class_logits = torch.full((1, 4, 4), -30.0, dtype=torch.float16)
    class_logits[0, 0, 0] = 30.0
    mask_logits = torch.full((4, 600), -10.0, dtype=torch.float16)
    mask_logits[0] = 1.0
    output: SGIFormerOutput = {
        "class_logits": class_logits,
        "mask_logits": mask_logits,
        "voxel_class_logits": torch.zeros(0, 4, dtype=torch.float16),
        "voxel_offsets": torch.zeros(0, 3, dtype=torch.float16),
        "superpoint_index": torch.arange(600),
        "superpoint_batch": torch.zeros(600, dtype=torch.long),
        "aux_outputs": [],
    }
    instances = model.decode(output)
    assert instances["labels"].tolist() == [0]
    assert instances["mask_index"].shape == (2, 600)
    assert instances["scores"].item() == pytest.approx(torch.tensor(1.0).sigmoid().item(), abs=5e-5)


@_REQUIRES_SPCONV
def test_reset_classifier_rebuilds_the_class_heads_only() -> None:
    model = _model()
    mask_proj = model.head.mask_proj
    model.reset_classifier(7)
    assert model.num_classes == model.head.num_classes == 7
    assert model.head.mask_proj is mask_proj
    model.eval()
    with torch.no_grad():
        predictions, voxel_class_logits, _ = model.head(*_decoder_inputs([(12, 20, 5)]))
    assert predictions[-1]["class_logits"].shape == (1, 5, 8)
    assert voxel_class_logits.shape == (12, 8)
    with pytest.raises(ValueError, match="at least one class"):
        model.reset_classifier(0)


@_REQUIRES_SPCONV
@pytest.mark.parametrize(
    "norm,head_norm_kwargs,expected",
    [
        pytest.param("batch_norm", {"eps": 1e-3}, BatchNorm, id="batch-norm"),
        pytest.param("layer_norm", None, LayerNorm, id="layer-norm"),
        pytest.param(None, None, nn.Identity, id="none"),
    ],
)
def test_norm_reaches_the_voxel_heads(
    norm: Optional[str], head_norm_kwargs: Optional[Dict[str, Any]], expected: Type[nn.Module]
) -> None:
    model = _model(norm=norm, head_norm_kwargs=head_norm_kwargs)
    model.reset_classifier(5)
    layers = [model.head.get_submodule(f"{name}.norms.0") for name in ("voxel_class_head", "voxel_offset_head")]
    assert [type(layer) for layer in layers] == [expected, expected]
    if norm == "batch_norm":
        assert [layer.get_submodule("module").eps for layer in layers] == [1e-3, 1e-3]


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
def test_forward_and_decode() -> None:
    model = _model().cuda()
    points = [70, 90]
    with torch.no_grad():
        output = model(*_inputs(_scenes()))
        instances = model.decode(output)

    num_superpoints = output["superpoint_batch"].shape[0]
    assert num_superpoints == 18
    assert output["class_logits"].shape == (2, 5, 4)
    assert output["mask_logits"].shape == (5, num_superpoints)
    assert output["voxel_class_logits"].shape == (100, 4)
    assert output["voxel_offsets"].shape == (100, 3)
    assert output["superpoint_index"].shape == (sum(points),)
    assert len(output["aux_outputs"]) == 1
    masks = _dense_masks(instances, sum(points))
    assert instances["labels"].shape == (10,)
    assert not masks[instances["batch"] == 0, points[0] :].any()
    assert not masks[instances["batch"] == 1, : points[0]].any()


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
def test_forward_scenes_are_independent() -> None:
    """Collated through the registered input keys, a scene predicts what it predicts alone."""
    model = _model().cuda()
    scenes = _scenes()
    with torch.no_grad():
        together = model(*_inputs(scenes))
        alone = model(*_inputs(scenes[1:]))
    num_superpoints = int((together["superpoint_batch"] == 0).sum())
    torch.testing.assert_close(together["class_logits"][1:], alone["class_logits"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(together["mask_logits"][:, num_superpoints:], alone["mask_logits"], atol=1e-4, rtol=1e-4)
