import math
from typing import Callable, Tuple

import pytest
import torch
from torch import Tensor
from torch_geometric.nn import InstanceNorm

from torch_pointcloud.models import create_model
from torch_pointcloud.models.fcaf3d import FCAF3DDetection, FCAF3DEncoder, FCAF3DHead, FCAF3DOutput
from torch_pointcloud.ops.voxelization import lookup_coordinates, voxelize_to_spconv_tensor
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _SPCONV_AVAILABLE

SPCONV = pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
CUDA = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
DEVICES = pytest.mark.parametrize("device", [pytest.param("cpu"), pytest.param("cuda", marks=CUDA)])


def _scenes(device: str, n_per_scene: int = 3000, batch_size: int = 2) -> Tuple[Tensor, Tensor, Tensor]:
    """Random coloured points on the floor and two walls of a 4 m room, per scene."""
    generator = torch.Generator().manual_seed(0)
    pos = torch.rand(batch_size * n_per_scene, 3, generator=generator) * torch.tensor([4.0, 4.0, 2.5])
    pos[0::3, 2] = 0.0
    pos[1::3, 0] = 0.0
    pos[2::3, 1] = 4.0
    x = torch.rand(batch_size * n_per_scene, 3, generator=generator)
    batch = torch.arange(batch_size).repeat_interleave(n_per_scene)
    return x.to(device), pos.to(device), batch.to(device)


@SPCONV
@DEVICES
def test_fcaf3d_encoder_halves_the_resolution_at_every_stage(
    device: str,
    spconv_to_device: Callable[[torch.nn.Module, str], None],
) -> None:
    x, pos, batch = _scenes(device, n_per_scene=500)
    sparse, _ = voxelize_to_spconv_tensor(x, pos, batch, voxel_size=0.05, alignment=32)
    encoder = FCAF3DEncoder(3, 8, channels=(8, 16, 24), depths=(1, 2, 1)).eval()
    spconv_to_device(encoder, device)
    with torch.no_grad():
        stages = encoder(sparse)

    assert encoder.strides == (8, 16, 32)
    assert [stage.features.shape[1] for stage in stages] == [8, 16, 24]
    for stage, stride in zip(stages, encoder.strides):
        indices = sparse.indices.long()
        parents = torch.cat([indices[:, :1], indices[:, 1:] // stride], dim=1).unique(dim=0)
        assert torch.equal(stage.indices.long(), parents)


def test_fcaf3d_encoder_rejects_channels_and_depths_of_different_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        FCAF3DEncoder(3, 8, channels=(8, 16), depths=(1,))


@SPCONV
def test_fcaf3d_registered_variants() -> None:
    expected = {
        "fcaf3d.scannet.mmdet3d": (18, 6),
        "fcaf3d.sunrgbd.mmdet3d": (10, 8),
        "fcaf3d.s3dis-area5.mmdet3d": (5, 6),
    }
    for name, (num_classes, num_box_outputs) in expected.items():
        model = create_model(name, task="detection")
        assert isinstance(model, FCAF3DDetection)
        assert model.num_classes == num_classes and model.head.cls.out_features == num_classes
        assert model.head.box.out_features == num_box_outputs
        assert isinstance(model.encoder.norm1, InstanceNorm) and model.encoder.supports_norm_batch
        assert model.strides == (8, 16, 32, 64)
        assert model.num_features == 512


@SPCONV
@pytest.mark.parametrize(
    "name",
    [
        pytest.param("fcaf3d.scannet.mmdet3d", id="scannet"),
        pytest.param("fcaf3d.sunrgbd.mmdet3d", id="sunrgbd"),
        pytest.param("fcaf3d.s3dis-area5.mmdet3d", id="s3dis-area5"),
    ],
)
def test_fcaf3d_registered_models_build_an_affine_stem_instance_norm(name: str) -> None:
    model = create_model(name, task="detection")
    assert isinstance(model, FCAF3DDetection)
    norm = model.encoder.norm1
    assert isinstance(norm, InstanceNorm) and norm.eps == 1e-8
    assert norm.weight is not None and norm.bias is not None


@SPCONV
def test_fcaf3d_stem_norm_takes_only_the_passed_kwargs() -> None:
    model = FCAF3DDetection(3, 18, voxel_size=0.01, oriented_boxes=False, max_voxels_per_scene=100000)
    norm = model.encoder.norm1
    assert model.stem_norm_kwargs is None
    assert isinstance(norm, InstanceNorm) and norm.eps == 1e-5 and norm.weight is None


@SPCONV
def test_fcaf3d_head_prunes_at_exact_positions_in_half_precision() -> None:
    import spconv.pytorch as spconv

    head = FCAF3DHead((8, 8), 8, 2, num_box_outputs=6, max_voxels_per_scene=1)
    indices = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 2049]], dtype=torch.int32)
    x = spconv.SparseConvTensor(torch.zeros(2, 8, dtype=torch.half), indices, [1, 1, 4096], batch_size=1)
    coarse = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1025]], dtype=torch.int32)
    scores = spconv.SparseConvTensor(torch.tensor([[2.0], [8.0]], dtype=torch.half), coarse, [1, 1, 2048], batch_size=1)

    pruned = head.prune(x, scores)

    assert pruned.indices.tolist() == [[0, 0, 0, 2049]]


@SPCONV
def test_fcaf3d_rejects_no_classes() -> None:
    with pytest.raises(ValueError, match="at least one class"):
        create_model("fcaf3d.scannet.mmdet3d", task="detection", num_classes=0)


@SPCONV
def test_fcaf3d_decode_boxes_axis_aligned_face_distances() -> None:
    model = create_model("fcaf3d.scannet.mmdet3d", task="detection")
    assert isinstance(model, FCAF3DDetection)
    box = torch.tensor([[1.0, 3.0, 0.5, 0.5, 2.0, 0.0]])
    boxes = model.decode_boxes(box, torch.ones(1, 3))
    torch.testing.assert_close(boxes, torch.tensor([[2.0, 1.0, 0.0, 4.0, 1.0, 2.0, 0.0]]))


@SPCONV
def test_fcaf3d_decode_boxes_oriented_heading_code() -> None:
    model = create_model("fcaf3d.sunrgbd.mmdet3d", task="detection")
    assert isinstance(model, FCAF3DDetection)
    ratio, heading = 2.0, 0.3
    code = [math.log(ratio) * math.sin(2 * heading), math.log(ratio) * math.cos(2 * heading)]
    boxes = model.decode_boxes(torch.tensor([[0.5, 0.5, 1.0, 1.0, 0.25, 0.75, *code]]), torch.ones(1, 3))

    width = 3.0 / (1 + ratio)
    torch.testing.assert_close(boxes, torch.tensor([[1.0, 1.0, 1.25, width, width * ratio, 1.0, heading]]))


@SPCONV
def test_fcaf3d_decode_scores_by_class_and_centerness() -> None:
    model = create_model("fcaf3d.scannet.mmdet3d", task="detection")
    assert isinstance(model, FCAF3DDetection)
    cls = torch.full((2, 18), -10.0)
    cls[0, 4], cls[1, 7] = 2.0, 0.5
    out: FCAF3DOutput = {
        "cls_logits": cls,
        "centerness": torch.tensor([[1.0], [-1.0]]),
        "boxes": torch.rand(2, 7),
        "pos": torch.rand(2, 3),
        "batch": torch.tensor([0, 1]),
        "level": torch.tensor([0, 3]),
    }
    det = model.decode(out)

    assert det["labels"].tolist() == [4, 7]
    assert det["boxes"] is out["boxes"] and det["batch"] is out["batch"]
    torch.testing.assert_close(det["class_scores"], cls.sigmoid() * out["centerness"].sigmoid())
    torch.testing.assert_close(det["scores"], det["class_scores"].max(dim=1).values)


@SPCONV
def test_fcaf3d_reset_classifier() -> None:
    model = create_model("fcaf3d.scannet.mmdet3d", task="detection")
    assert isinstance(model, FCAF3DDetection)
    model.reset_classifier(3)
    assert model.num_classes == 3 and model.head.cls.out_features == 3


@SPCONV
@DEVICES
def test_fcaf3d_forward_and_decode_shapes(
    device: str,
    spconv_to_device: Callable[[torch.nn.Module, str], None],
) -> None:
    model = create_model("fcaf3d.sunrgbd.mmdet3d", task="detection").eval()
    assert isinstance(model, FCAF3DDetection)
    spconv_to_device(model, device)
    x, pos, batch = _scenes(device)
    with torch.no_grad():
        out = model(x, pos, batch)
        det = model.decode(out)

    m = len(out["cls_logits"])
    assert out["cls_logits"].shape == (m, 10) and out["centerness"].shape == (m, 1) and out["boxes"].shape == (m, 7)
    assert set(out["level"].unique().tolist()) == {0, 1, 2, 3}
    assert set(out["batch"].unique().tolist()) == {0, 1}
    assert (out["boxes"][:, 3:6] > 0).all()
    assert det["boxes"].shape == (m, 7) and det["class_scores"].shape == (m, 10)
    # Every location sits on the grid of its level.
    stride = torch.tensor(model.strides, device=device)[out["level"]].unsqueeze(1)
    cells = torch.round(out["pos"] / model.voxel_size).long()
    assert (cells % stride == 0).all()


@SPCONV
@DEVICES
def test_fcaf3d_voxelizes_the_positions_times_the_inverse_voxel_size_on_every_device(
    boundary_cloud: Tensor,
    device: str,
    spconv_to_device: Callable[[torch.nn.Module, str], None],
) -> None:
    model = FCAF3DDetection(
        3,
        18,
        voxel_size=0.01,
        oriented_boxes=False,
        max_voxels_per_scene=100000,
        stem_channels=8,
        encoder_channels=(8, 16, 24, 32),
        encoder_depths=(1, 1, 1, 1),
        head_channels=16,
    ).eval()
    spconv_to_device(model, device)
    x = torch.rand(len(boundary_cloud), 3, device=device)
    batch = torch.zeros(len(boundary_cloud), dtype=torch.long, device=device)
    with torch.no_grad():
        stages, origin = model.forward_features(x, boundary_cloud.to(device), batch)

    # The finest stage holds the parents of the input voxels.
    stride = model.encoder.strides[0]
    cells = torch.floor(boundary_cloud * (1.0 / model.voxel_size)).long()
    expected = torch.div(cells, stride, rounding_mode="floor").unique(dim=0)
    parents = stages[0].indices[:, 1:].long().cpu() + torch.div(origin.cpu(), stride, rounding_mode="floor")
    assert torch.equal(parents.unique(dim=0), expected)


@SPCONV
@DEVICES
def test_fcaf3d_scenes_are_independent_in_a_batch(
    device: str,
    spconv_to_device: Callable[[torch.nn.Module, str], None],
) -> None:
    model = create_model("fcaf3d.scannet.mmdet3d", task="detection").eval()
    assert isinstance(model, FCAF3DDetection)
    spconv_to_device(model, device)
    x, pos, batch = _scenes(device)
    first = batch == 0
    # The CPU kernels of the CPU-only spconv wheel race on several threads: their outputs change from run to run.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            both = model(x, pos, batch)
            alone = model(x[first], pos[first], batch[first])
    finally:
        torch.set_num_threads(threads)

    rows = both["batch"] == 0
    keys_both = torch.cat([both["level"][rows, None], torch.round(both["pos"][rows] / 0.01).long()], 1)
    keys_alone = torch.cat([alone["level"][:, None], torch.round(alone["pos"] / 0.01).long()], 1)
    index = lookup_coordinates(keys_both, keys_alone)
    assert (index >= 0).all() and len(keys_alone) == len(keys_both)
    torch.testing.assert_close(both["cls_logits"][rows][index], alone["cls_logits"], atol=1e-4, rtol=1e-4)


@SPCONV
@DEVICES
def test_fcaf3d_head_prunes_every_scene_to_max_voxels_per_scene(
    device: str,
    spconv_to_device: Callable[[torch.nn.Module, str], None],
) -> None:
    model = create_model("fcaf3d.scannet.mmdet3d", task="detection", max_voxels_per_scene=200).eval()
    assert isinstance(model, FCAF3DDetection)
    spconv_to_device(model, device)
    x, pos, batch = _scenes(device)
    with torch.no_grad():
        out = model(x, pos, batch)

    for level in range(3):
        for scene in range(2):
            assert int(((out["level"] == level) & (out["batch"] == scene)).sum()) <= 200


@SPCONV
@DEVICES
@pytest.mark.parametrize("num_points", [pytest.param(1), pytest.param(3), pytest.param(8)])
def test_fcaf3d_forward_on_a_tiny_cloud(
    device: str,
    num_points: int,
    spconv_to_device: Callable[[torch.nn.Module, str], None],
) -> None:
    model = create_model("fcaf3d.scannet.mmdet3d", task="detection").eval()
    spconv_to_device(model, device)
    generator = torch.Generator().manual_seed(num_points)
    pos = (torch.rand(num_points, 3, generator=generator) * 2).to(device)
    with torch.no_grad():
        out = model(
            torch.rand(num_points, 3, device=device), pos, torch.zeros(num_points, dtype=torch.long, device=device)
        )

    assert set(out["level"].tolist()) == {0, 1, 2, 3}
    assert torch.isfinite(out["boxes"]).all()


@SPCONV
@CUDA
def test_fcaf3d_runs_in_half_precision() -> None:
    model = create_model("fcaf3d.scannet.mmdet3d", task="detection").cuda().eval().half()
    x, pos, batch = _scenes("cuda")
    with torch.no_grad():
        out = model(x.half(), pos, batch)

    assert out["cls_logits"].dtype == torch.half
    assert torch.isfinite(out["boxes"]).all()
