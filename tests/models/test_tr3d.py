import math
from typing import Callable, Tuple

import pytest
import torch
from torch import Tensor

from torch_pointcloud.models import create_model
from torch_pointcloud.models.fcaf3d import FCAF3DEncoder
from torch_pointcloud.models.tr3d import TR3DDetection, TR3DNeck, TR3DOutput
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
def test_tr3d_neck_outputs_one_level_per_stage_but_the_coarsest(
    device: str,
    spconv_to_device: Callable[[torch.nn.Module, str], None],
) -> None:
    x, pos, batch = _scenes(device, n_per_scene=500)
    sparse, _ = voxelize_to_spconv_tensor(x, pos, batch, voxel_size=0.05, alignment=32)
    encoder = FCAF3DEncoder(3, 8, channels=(8, 16, 24), depths=(1, 1, 1)).eval()
    neck = TR3DNeck((8, 16, 24), 12).eval()
    spconv_to_device(encoder, device)
    spconv_to_device(neck, device)
    with torch.no_grad():
        stages = encoder(sparse)
        levels = neck(stages)

    assert len(levels) == 2
    for level, stage in zip(levels, stages):
        assert level.features.shape[1] == 12
        assert level.spatial_shape == stage.spatial_shape
        # A level holds the voxels of its stage and those the coarser level generates around them.
        assert (lookup_coordinates(level.indices, stage.indices) >= 0).all()
        assert len(level.indices) == len(torch.unique(level.indices, dim=0))


@SPCONV
def test_tr3d_voxels_are_the_cells_of_the_product_with_the_inverse_size(monkeypatch: pytest.MonkeyPatch) -> None:
    model = create_model("tr3d.s3dis-area5.mmdet3d", task="detection")
    assert isinstance(model, TR3DDetection)
    monkeypatch.setattr(model.encoder, "forward", lambda sparse: [sparse])
    # Every coordinate lies on a voxel boundary, where the division and the product give other voxels.
    pos = torch.arange(500.0).view(-1, 1).expand(-1, 3) / 100
    stages, origin = model.forward_features(torch.rand(500, 3), pos, torch.zeros(500, dtype=torch.long))
    cells = torch.floor(pos * (1.0 / model.voxel_size)).long().unique(dim=0)
    assert torch.equal(stages[0].indices[:, 1:] + origin, cells)


@SPCONV
def test_tr3d_registered_variants() -> None:
    expected = {"tr3d.scannet.mmdet3d": (18, 6), "tr3d.sunrgbd.mmdet3d": (10, 8), "tr3d.s3dis-area5.mmdet3d": (5, 6)}
    for name, (num_classes, num_box_outputs) in expected.items():
        model = create_model(name, task="detection")
        assert isinstance(model, TR3DDetection)
        assert model.num_classes == num_classes and model.cls.out_features == num_classes
        assert model.box.out_features == num_box_outputs
        assert model.strides == (16, 32)
        assert model.num_features == 128


@SPCONV
def test_tr3d_rejects_no_classes() -> None:
    with pytest.raises(ValueError, match="at least one class"):
        create_model("tr3d.scannet.mmdet3d", task="detection", num_classes=0)


@SPCONV
def test_tr3d_decode_boxes_axis_aligned_offsets() -> None:
    model = create_model("tr3d.scannet.mmdet3d", task="detection")
    assert isinstance(model, TR3DDetection)
    box = torch.tensor([[0.5, -0.25, 0.0, math.log(2.0), 0.0, math.log(0.5)]])
    boxes = model.decode_boxes(box, torch.ones(1, 3))
    torch.testing.assert_close(boxes, torch.tensor([[1.5, 0.75, 1.0, 2.0, 1.0, 0.5, 0.0]]))


@SPCONV
def test_tr3d_decode_boxes_oriented_heading_code() -> None:
    model = create_model("tr3d.sunrgbd.mmdet3d", task="detection")
    assert isinstance(model, TR3DDetection)
    ratio, heading = 3.0, -0.4
    code = [math.log(ratio) * math.sin(2 * heading), math.log(ratio) * math.cos(2 * heading)]
    box = torch.tensor([[0.0, 0.0, 0.0, 0.0, math.log(3.0), math.log(0.5), *code]])
    boxes = model.decode_boxes(box, torch.ones(1, 3))

    # The height of an oriented box is the sum of the last two regressed sizes.
    torch.testing.assert_close(boxes, torch.tensor([[1.0, 1.0, 1.0, 1.0, 3.0, 3.5, heading]]))


@SPCONV
@pytest.mark.parametrize("code", [pytest.param(1e-3, id="1e-3"), pytest.param(1e-4, id="1e-4")])
def test_tr3d_decode_boxes_oriented_gradient_is_finite_in_half_precision(code: float) -> None:
    model = create_model("tr3d.sunrgbd.mmdet3d", task="detection")
    assert isinstance(model, TR3DDetection)
    box = torch.full((2, 8), code, dtype=torch.float16, requires_grad=True)
    model.decode_boxes(box, torch.zeros(2, 3))[0].sum().backward()  # the second box is not matched
    assert box.grad is not None and torch.isfinite(box.grad).all()


@SPCONV
def test_tr3d_decode_scores_by_class() -> None:
    model = create_model("tr3d.scannet.mmdet3d", task="detection")
    assert isinstance(model, TR3DDetection)
    cls = torch.full((1, 18), -10.0)
    cls[0, 2] = 1.0
    out: TR3DOutput = {
        "cls_logits": cls,
        "boxes": torch.rand(1, 7),
        "pos": torch.rand(1, 3),
        "batch": torch.tensor([0]),
        "level": torch.tensor([1]),
    }
    det = model.decode(out)

    assert det["labels"].tolist() == [2]
    torch.testing.assert_close(det["scores"], torch.sigmoid(torch.tensor([1.0])))
    torch.testing.assert_close(det["class_scores"], cls.sigmoid())


@SPCONV
def test_tr3d_reset_classifier() -> None:
    model = create_model("tr3d.scannet.mmdet3d", task="detection")
    assert isinstance(model, TR3DDetection)
    model.reset_classifier(4)
    assert model.num_classes == 4 and model.cls.out_features == 4


@SPCONV
@DEVICES
def test_tr3d_forward_and_decode_shapes(
    device: str,
    spconv_to_device: Callable[[torch.nn.Module, str], None],
) -> None:
    model = create_model("tr3d.scannet.mmdet3d", task="detection").eval()
    assert isinstance(model, TR3DDetection)
    spconv_to_device(model, device)
    x, pos, batch = _scenes(device)
    with torch.no_grad():
        out = model(x, pos, batch)
        det = model.decode(out)

    m = len(out["cls_logits"])
    assert out["cls_logits"].shape == (m, 18) and out["boxes"].shape == (m, 7)
    assert set(out["level"].unique().tolist()) == {0, 1}
    assert set(out["batch"].unique().tolist()) == {0, 1}
    assert (out["boxes"][:, 3:6] > 0).all()
    assert det["boxes"].shape == (m, 7) and det["class_scores"].shape == (m, 18)
    stride = torch.tensor(model.strides, device=device)[out["level"]].unsqueeze(1)
    cells = torch.round(out["pos"] / model.voxel_size).long()
    assert (cells % stride == 0).all()


@SPCONV
@DEVICES
@pytest.mark.parametrize("num_points", [pytest.param(1), pytest.param(3), pytest.param(8)])
def test_tr3d_forward_on_a_tiny_cloud(
    device: str,
    num_points: int,
    spconv_to_device: Callable[[torch.nn.Module, str], None],
) -> None:
    model = create_model("tr3d.scannet.mmdet3d", task="detection").eval()
    spconv_to_device(model, device)
    generator = torch.Generator().manual_seed(num_points)
    pos = (torch.rand(num_points, 3, generator=generator) * 2).to(device)
    with torch.no_grad():
        out = model(
            torch.rand(num_points, 3, device=device), pos, torch.zeros(num_points, dtype=torch.long, device=device)
        )

    assert set(out["level"].tolist()) == {0, 1}
    assert torch.isfinite(out["boxes"]).all()


@SPCONV
@CUDA
def test_tr3d_runs_in_half_precision() -> None:
    model = create_model("tr3d.scannet.mmdet3d", task="detection").cuda().eval().half()
    x, pos, batch = _scenes("cuda")
    with torch.no_grad():
        out = model(x.half(), pos, batch)

    assert out["cls_logits"].dtype == torch.half
    assert torch.isfinite(out["boxes"]).all()
