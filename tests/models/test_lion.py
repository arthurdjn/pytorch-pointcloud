from typing import Any, Callable, Dict, Sequence

import pytest
import torch
import torch.nn as nn

from torch_pointcloud.layers.transfusion_head import TransFusionHead, TransFusionHeadOutput
from torch_pointcloud.models import create_model, list_models
from torch_pointcloud.models.lion import (
    BiMamba,
    FlattenedWindowMapping,
    LION3DBackbone,
    LIONBlock,
    LIONDetection,
    PatchMerging3D,
    checkpoint_filter_fn,
)
from torch_pointcloud.utils.imports import (
    _CUDA_AVAILABLE,
    _MAMBA_SSM_AVAILABLE,
    _SPCONV_AVAILABLE,
)

RANGE = (-54.0, -54.0, -5.0, 54.0, 54.0, 3.0)
DEVICE = "cuda" if _CUDA_AVAILABLE else "cpu"

_FULL_STACK = _CUDA_AVAILABLE and _MAMBA_SSM_AVAILABLE and _SPCONV_AVAILABLE


def test_lion_registered_variant() -> None:
    assert "lion-mamba.nuscenes.zhe-liu" in list_models("lion*", task="detection")


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
def test_lion_create_model_hparams() -> None:
    model = create_model("lion-mamba.nuscenes.zhe-liu", task="detection")
    assert isinstance(model, LIONDetection)
    assert model.in_channels == 5
    assert model.num_classes == 10
    assert model.grid_size == (360, 360, 32)
    assert model.backbone_3d.sparse_shape == [32, 360, 360]
    assert model.backbone.num_bev_features == 384
    assert model.num_features == 384
    assert model.head.feature_map_stride == 2


def test_lion_checkpoint_filter_fn_transposes_the_head_convolutions() -> None:
    state = {
        "head.shared_conv.weight": torch.randn(4, 3, 3, 3),
        "head.shared_conv.bias": torch.randn(4),
        "backbone.blocks.0.1.conv.weight": torch.randn(4, 3, 3, 3),
        "head.class_encoding.weight": torch.randn(4, 3),
    }
    out = checkpoint_filter_fn(state, nn.Identity())
    assert torch.equal(out["head.shared_conv.weight"], state["head.shared_conv.weight"].transpose(-1, -2))
    for key in ("head.shared_conv.bias", "backbone.blocks.0.1.conv.weight", "head.class_encoding.weight"):
        assert out[key] is state[key]


def test_lion_checkpoint_filter_fn_reads_the_authors_bev_layout() -> None:
    """The authors' head convolves the transposed BEV map: the filtered head on $x$ gives its heatmap on $x^T$."""
    torch.manual_seed(0)
    geometry: Dict[str, Any] = dict(voxel_size=(0.3, 0.3, 0.25), point_cloud_range=RANGE, feature_map_stride=8)
    authors = TransFusionHead(16, 3, height_code="top", num_proposals=5, **geometry).eval()
    ours = TransFusionHead(16, 3, height_code="top", num_proposals=5, **geometry).eval()
    state = checkpoint_filter_fn({f"head.{k}": v for k, v in authors.state_dict().items()}, nn.Identity())
    ours.load_state_dict({key.removeprefix("head."): value for key, value in state.items()})
    x = torch.randn(2, 16, 6, 9)
    with torch.no_grad():
        expected = authors(x.transpose(-1, -2))["dense_heatmap"].transpose(-1, -2)
        actual = ours(x)["dense_heatmap"]
    assert torch.allclose(actual, expected, atol=1e-6)


def _make_head_output(num_classes: int, q: int) -> TransFusionHeadOutput:
    torch.manual_seed(0)
    return {
        "center": torch.rand(1, 2, q) * 180,
        "height": torch.randn(1, 1, q),
        "dim": torch.randn(1, 3, q),
        "rot": torch.randn(1, 2, q),
        "vel": torch.randn(1, 2, q),
        "iou": torch.rand(1, 1, q) * 2 - 1,
        "heatmap": torch.randn(1, num_classes, q),
        "query_heatmap_score": torch.rand(1, num_classes, q),
        "query_labels": torch.randint(0, num_classes, (1, q)),
        "dense_heatmap": torch.randn(1, num_classes, 8, 8),
    }


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
def test_lion_decode_rescores_by_the_predicted_iou() -> None:
    """By default the candidates are rescored as $\\sqrt{s \\cdot \\text{iou}}$, the checkpoint's rectifier $0.5$."""
    model = create_model("lion-mamba.nuscenes.zhe-liu", task="detection").eval()
    assert isinstance(model, LIONDetection)
    out = _make_head_output(10, model.head.num_proposals)
    raw = model.decode(out, iou_rectifier=0)["scores"]
    assert torch.equal(raw, model.head.decode(out)["scores"])
    iou = ((out["iou"][:, 0] + 1) * 0.5).clamp(0, 1).reshape(-1)
    assert torch.allclose(model.decode(out)["scores"], (raw * iou).sqrt())


def test_bi_mamba_starts_with_a_long_memory_in_both_directions() -> None:
    """Each channel starts with the decay rates 1 to N and one step size in [0.001, 0.1], as in Mamba."""
    mixer = BiMamba(32, d_state=8)
    for a_log, dt_proj in ((mixer.A_log, mixer.dt_proj), (mixer.A_b_log, mixer.dt_proj_b)):
        assert torch.allclose(a_log.exp(), torch.arange(1.0, 9.0).expand(64, 8))
        step = nn.functional.softplus(dt_proj.bias)
        assert step.min() > 0.00099 and step.max() < 0.101
        assert step.unique().numel() > 32


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
def test_lion_block_shifts_every_second_layer() -> None:
    block = LIONBlock(8, 3, [[2, 2, 2]] * 3, (4, 4, 4), 16, ("x", "y"), shift=True, d_state=4, d_conv=4, expand=2)
    for layers in (block.encoder, block.decoder):
        assert [m.shift for m in layers.modules() if isinstance(m, FlattenedWindowMapping)] == [False, True, False]


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
def test_lion_decodes_any_number_of_classes() -> None:
    model = create_model("lion-mamba.nuscenes.zhe-liu", task="detection", num_classes=5)
    assert isinstance(model, LIONDetection)
    num_proposals = model.head.num_proposals
    assert model.decode(_make_head_output(5, num_proposals))["scores"].shape == (num_proposals,)


def test_lion_window_mapping_empty_batch_element() -> None:
    torch.manual_seed(0)
    pos = torch.cat(
        [
            torch.stack(
                [
                    torch.full((n,), b, dtype=torch.long),
                    torch.randint(0, 8, (n,)),
                    torch.randint(0, 32, (n,)),
                    torch.randint(0, 32, (n,)),
                ],
                dim=1,
            )
            for b, n in [(0, 30), (2, 40)]
        ]
    )
    mapping = FlattenedWindowMapping(window_shape=[13, 13, 32], group_size=16, shift=False)

    out = mapping(pos, batch_size=3, sparse_shape=(8, 32, 32))
    assert out["win2flat"].shape == (70,)
    assert out["flat2win"].shape == (80,)  # 30 and 40 voxels each padded up to a multiple of group_size


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
def test_lion_patch_merging_invalid_diffusion_scale_raises() -> None:
    import spconv.pytorch as spconv

    merge = PatchMerging3D(8)
    x = spconv.SparseConvTensor(torch.randn(4, 8), torch.zeros(4, 4, dtype=torch.int32), [4, 4, 4], batch_size=1)
    with pytest.raises(ValueError, match="diffusion_scale"):
        merge(x, diffusion_scale=3)


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
def test_lion_patch_merging_keeps_distinct_cells_apart_on_an_odd_grid(
    spconv_to_device: Callable[[torch.nn.Module, str], None],
) -> None:
    import spconv.pytorch as spconv

    merge = PatchMerging3D(4, down_scale=[2, 2, 2]).eval()
    spconv_to_device(merge, "cpu")
    indices = torch.tensor([[0, 4, 0, 0], [0, 0, 2, 0], [0, 0, 0, 8]], dtype=torch.int32)
    x = spconv.SparseConvTensor(torch.randn(3, 4), indices, [5, 9, 9], batch_size=1)

    out, inverse = merge(x)

    assert out.spatial_shape == [3, 5, 5]
    assert out.indices[inverse].tolist() == [[0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 4]]


def test_lion_backbone_3d_num_layers_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="num_layers"):
        LION3DBackbone((360, 360, 32), num_layers=2, depths=(2, 2, 2))


def _make_inputs(scene_sizes: Sequence[int] = (30000,)) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    pos, x, batch = [], [], []
    for i, num_points in enumerate(scene_sizes):
        p = torch.rand(num_points, 3)
        for d in range(3):
            p[:, d] = p[:, d] * (RANGE[d + 3] - RANGE[d]) + RANGE[d]
        pos.append(p)
        x.append(torch.rand(num_points, 2))
        batch.append(torch.full((num_points,), i, dtype=torch.long))
    return torch.cat(pos).to(DEVICE), torch.cat(x).to(DEVICE), torch.cat(batch).to(DEVICE)


@pytest.mark.skipif(not _FULL_STACK, reason="LION forward needs CUDA + mamba_ssm + spconv")
def test_lion_forward_and_decode() -> None:
    model = create_model("lion-mamba.nuscenes.zhe-liu", task="detection").to(DEVICE).eval()
    assert isinstance(model, LIONDetection)
    pos, x, batch = _make_inputs()
    with torch.no_grad():
        out = model(x, pos, batch)
        det = model.decode(out)
        feat = model.forward_features(x, pos, batch)
    assert feat.shape[1] == model.num_features
    assert out["heatmap"].shape == (1, 10, model.head.num_proposals)
    assert out["dense_heatmap"].shape[1] == 10
    assert torch.isfinite(out["heatmap"]).all()
    assert det["boxes"].shape[1] == 7
    assert det["velocity"].shape == (det["boxes"].shape[0], 2)
    assert det["scores"].shape[0] == det["boxes"].shape[0] == det["labels"].shape[0] == det["batch"].shape[0]
    assert torch.isfinite(det["boxes"]).all()

    # decode must stay a pure function of the output dict, even after a later forward
    with torch.no_grad():
        model(torch.rand_like(x), pos, batch)
        det_again = model.decode(out)
    assert torch.equal(det_again["boxes"], det["boxes"])
    assert torch.equal(det_again["scores"], det["scores"])
    assert torch.equal(det_again["labels"], det["labels"])


@pytest.mark.skipif(not _FULL_STACK, reason="LION forward needs CUDA + mamba_ssm + spconv")
@pytest.mark.pretrained
def test_lion_pretrained_smoke() -> None:
    """Pretrained LION strict-loads and produces finite, in-range detections on a random scene."""
    model = create_model("lion-mamba.nuscenes.zhe-liu", task="detection", pretrained=True).to(DEVICE).eval()
    assert isinstance(model, LIONDetection)
    pos, x, batch = _make_inputs()
    with torch.no_grad():
        det = model.decode(model(x, pos, batch))
    assert torch.isfinite(det["scores"]).all()
    assert (det["labels"] >= 0).all() and (det["labels"] < 10).all()


@pytest.mark.skipif(not _FULL_STACK, reason="LION forward needs CUDA + mamba_ssm + spconv")
@pytest.mark.parametrize(
    "dtype", [pytest.param(torch.float16, id="float16"), pytest.param(torch.bfloat16, id="bfloat16")]
)
def test_lion_trains_under_autocast(dtype: torch.dtype) -> None:
    model = create_model("lion-mamba.nuscenes.zhe-liu", task="detection").to(DEVICE).train()
    pos, x, batch = _make_inputs((3000,))
    with torch.autocast("cuda", dtype=dtype):
        features = model.forward_features(x, pos, batch)
    features.float().square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.skipif(not _FULL_STACK, reason="LION forward needs CUDA + mamba_ssm + spconv")
@pytest.mark.parametrize(
    "dtype", [pytest.param(torch.float16, id="float16"), pytest.param(torch.bfloat16, id="bfloat16")]
)
def test_lion_inference_under_autocast(dtype: torch.dtype) -> None:
    model = create_model("lion-mamba.nuscenes.zhe-liu", task="detection").to(DEVICE).eval()
    assert isinstance(model, LIONDetection)
    pos, x, batch = _make_inputs((3000,))
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        out = model(x, pos, batch)
        det = model.decode(out)
    assert torch.isfinite(out["dense_heatmap"]).all()
    assert torch.isfinite(det["boxes"]).all()
