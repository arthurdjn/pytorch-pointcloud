from typing import Any, Dict, Literal, Optional, Sequence, Tuple

import pytest
import torch
from torch import Tensor

from torch_pointcloud.losses import TransFusionHeadLoss
from torch_pointcloud.utils.data import DataKeys

_POINT_CLOUD_RANGE = (-12.0, -12.0, -2.0, 12.0, 12.0, 4.0)
_VOXEL_SIZE = (1.0, 1.0, 6.0)
_STRIDE = 1
_NUM_CLASSES = 3
_CODE_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0)


def _data(batch_size: int = 2, num_queries: int = 20, size: int = 24) -> Tuple[Dict[str, Tensor], Dict[str, Any]]:
    torch.manual_seed(0)
    output: Dict[str, Tensor] = {
        "center": torch.rand(batch_size, 2, num_queries) * size,
        "height": torch.randn(batch_size, 1, num_queries),
        "dim": torch.randn(batch_size, 3, num_queries) * 0.2 + 1.0,
        "rot": torch.randn(batch_size, 2, num_queries),
        "vel": torch.randn(batch_size, 2, num_queries),
        "iou": torch.randn(batch_size, 1, num_queries),
        "heatmap": torch.randn(batch_size, _NUM_CLASSES, num_queries),
        "dense_heatmap": torch.randn(batch_size, _NUM_CLASSES, size, size),
    }
    box = torch.tensor(
        [
            [2.0, 3.0, 0.2, 3.5, 2.0, 1.5, 0.4],
            [-5.0, 4.0, 0.1, 4.0, 1.8, 1.6, -0.6],
            [6.0, -3.0, 0.0, 3.2, 1.7, 1.5, 1.1],
        ]
    )
    data: Dict[str, Any] = {
        DataKeys.BOX: box,
        DataKeys.LABEL: torch.tensor([0, 1, 2]),
        DataKeys.BATCH_BOX: torch.tensor([0, 0, 1]),
    }
    return output, data


def _loss(
    height_code: Literal["center", "top"] = "top", code_weights: Sequence[float] = _CODE_WEIGHTS
) -> TransFusionHeadLoss:
    return TransFusionHeadLoss(
        _NUM_CLASSES,
        point_cloud_range=_POINT_CLOUD_RANGE,
        voxel_size=_VOXEL_SIZE,
        feature_map_stride=_STRIDE,
        code_weights=code_weights,
        height_code=height_code,
    )


def _perfect_output(
    boxes: Tensor, labels: Tensor, num_queries: int = 4, height_code: Literal["center", "top"] = "top"
) -> Dict[str, Tensor]:
    r"""Queries 0..K-1 decode exactly to the GT boxes with confident class logits; the rest are background.

    The height channel carries the box-top code $z + d_z / 2$ (the decode recovers the gravity center as
    $\text{height} - d_z / 2$), or the gravity center itself with `height_code="center"`.
    """
    k = boxes.shape[0]
    center = torch.full((1, 2, num_queries), 1.0)
    height = torch.zeros(1, 1, num_queries)
    dim = torch.zeros(1, 3, num_queries)
    rot = torch.zeros(1, 2, num_queries)
    rot[0, 1] = 1.0
    heatmap = torch.full((1, _NUM_CLASSES, num_queries), -10.0)
    iou = torch.ones(1, 1, num_queries)

    center[0, 0, :k] = (boxes[:, 0] + 12.0) / 1.0
    center[0, 1, :k] = (boxes[:, 1] + 12.0) / 1.0
    height[0, 0, :k] = boxes[:, 2] + 0.5 * boxes[:, 5] if height_code == "top" else boxes[:, 2]
    dim[0, :, :k] = boxes[:, 3:6].log().t()
    rot[0, 0, :k] = torch.sin(boxes[:, 6])
    rot[0, 1, :k] = torch.cos(boxes[:, 6])
    heatmap[0, labels, torch.arange(k)] = 10.0
    return {
        "center": center,
        "height": height,
        "dim": dim,
        "rot": rot,
        "vel": torch.zeros(1, 2, num_queries),
        "iou": iou,
        "heatmap": heatmap,
        "dense_heatmap": torch.zeros(1, _NUM_CLASSES, 24, 24),
    }


def test_transfusion_loss_perfect_queries_regression_terms_zero() -> None:
    boxes = torch.tensor([[2.0, 3.0, 0.2, 3.5, 2.0, 1.5, 0.4], [-5.0, 4.0, 0.1, 4.0, 1.8, 1.6, -0.6]])
    labels = torch.tensor([0, 2])
    data: Dict[str, Any] = {
        DataKeys.BOX: boxes,
        DataKeys.LABEL: labels,
        DataKeys.BATCH_BOX: torch.zeros(2, dtype=torch.long),
    }
    output = _perfect_output(boxes, labels)
    out = _loss()(output, data)
    assert out["box_loss"] < 1e-5
    assert out["iou_loss"] < 1e-5
    assert out["cls_loss"] < 1e-3


def test_transfusion_loss_encode_decode_height_convention() -> None:
    r"""The height code is the box top $z + d_z / 2$ and the loss decode inverts it back to the gravity center."""
    boxes = torch.tensor([[2.0, 3.0, -1.0, 3.5, 2.0, 1.8, 0.4]])
    loss_fn = _loss()
    targets = loss_fn._encode(boxes)
    assert torch.isclose(targets[0, 2], torch.tensor(-1.0 + 0.9))

    output = _perfect_output(boxes, torch.tensor([0]))
    decoded = loss_fn._decode_queries(output)[0]  # type: ignore[arg-type]
    assert torch.allclose(decoded[0], boxes[0], atol=1e-5)


def test_transfusion_loss_center_height_code_keeps_the_gravity_center() -> None:
    boxes = torch.tensor([[2.0, 3.0, -1.0, 3.5, 2.0, 1.8, 0.4]])
    loss_fn = _loss(height_code="center")
    assert torch.isclose(loss_fn._encode(boxes)[0, 2], torch.tensor(-1.0))

    output = _perfect_output(boxes, torch.tensor([0]), height_code="center")
    decoded = loss_fn._decode_queries(output)[0]  # type: ignore[arg-type]
    assert torch.allclose(decoded[0], boxes[0], atol=1e-5)


@pytest.mark.parametrize("height_code", ["center", "top"])
def test_transfusion_loss_perfect_queries_for_each_height_code(height_code: Literal["center", "top"]) -> None:
    boxes = torch.tensor([[2.0, 3.0, 0.2, 3.5, 2.0, 1.5, 0.4], [-5.0, 4.0, 0.1, 4.0, 1.8, 1.6, -0.6]])
    labels = torch.tensor([0, 2])
    data: Dict[str, Any] = {
        DataKeys.BOX: boxes,
        DataKeys.LABEL: labels,
        DataKeys.BATCH_BOX: torch.zeros(2, dtype=torch.long),
    }
    out = _loss(height_code)(_perfect_output(boxes, labels, height_code=height_code), data)
    assert out["box_loss"] < 1e-5
    assert out["iou_loss"] < 1e-5


def test_transfusion_loss_without_iou_branch_has_no_iou_term() -> None:
    output, data = _data()
    with_iou = _loss()(output, data)
    del output["iou"]
    out = _loss()(output, data)
    assert "iou_loss" not in out
    assert torch.allclose(out["loss"], with_iou["loss"] - with_iou["iou_loss"])


def test_transfusion_loss_perturbed_queries_are_larger() -> None:
    boxes = torch.tensor([[2.0, 3.0, 0.2, 3.5, 2.0, 1.5, 0.4], [-5.0, 4.0, 0.1, 4.0, 1.8, 1.6, -0.6]])
    labels = torch.tensor([0, 2])
    data: Dict[str, Any] = {
        DataKeys.BOX: boxes,
        DataKeys.LABEL: labels,
        DataKeys.BATCH_BOX: torch.zeros(2, dtype=torch.long),
    }
    output = _perfect_output(boxes, labels)
    perfect = _loss()(output, data)
    output["center"][0, 0, 0] += 0.5
    out = _loss()(output, data)
    assert out["box_loss"] > perfect["box_loss"] + 1e-3
    assert out["loss"] > perfect["loss"]


def test_transfusion_loss_returns_scalar_dict() -> None:
    output, data = _data()
    out = _loss()(output, data)
    for key in ("loss", "heatmap_loss", "cls_loss", "box_loss", "iou_loss"):
        assert key in out, key
        assert out[key].ndim == 0
        assert torch.isfinite(out[key])


def test_transfusion_loss_forward_returns_dict() -> None:
    output, data = _data()
    out = _loss()(output, data)
    assert isinstance(out, dict) and out["loss"].ndim == 0


def test_transfusion_loss_backward() -> None:
    output, data = _data()
    for value in output.values():
        value.requires_grad_(True)
    _loss()(output, data)["loss"].backward()
    assert output["dense_heatmap"].grad is not None
    assert output["heatmap"].grad is not None
    assert output["iou"].grad is not None


def test_transfusion_loss_no_boxes_is_finite() -> None:
    output, data = _data()
    data[DataKeys.BOX] = data[DataKeys.BOX][:0]
    data[DataKeys.LABEL] = data[DataKeys.LABEL][:0]
    data[DataKeys.BATCH_BOX] = data[DataKeys.BATCH_BOX][:0]
    assert torch.isfinite(_loss()(output, data)["loss"])


def test_transfusion_loss_last_scene_without_boxes_is_finite() -> None:
    output, data = _data()
    data[DataKeys.BATCH_BOX] = torch.zeros(3, dtype=torch.long)
    out = _loss()(output, data)
    assert torch.isfinite(out["loss"])


def test_transfusion_loss_without_height_code_is_deprecated() -> None:
    with pytest.warns(FutureWarning, match="`height_code` .* will be an error in a future release"):
        loss_fn = TransFusionHeadLoss(
            _NUM_CLASSES,
            point_cloud_range=_POINT_CLOUD_RANGE,
            voxel_size=_VOXEL_SIZE,
            feature_map_stride=_STRIDE,
        )
    assert loss_fn.height_code == "top"


def test_transfusion_loss_num_proposals_is_deprecated() -> None:
    with pytest.warns(FutureWarning, match="`num_proposals` .* will be removed in a future release"):
        TransFusionHeadLoss(
            _NUM_CLASSES,
            point_cloud_range=_POINT_CLOUD_RANGE,
            voxel_size=_VOXEL_SIZE,
            feature_map_stride=_STRIDE,
            height_code="top",
            num_proposals=200,
        )


def test_transfusion_loss_rejects_an_unknown_height_code() -> None:
    with pytest.raises(ValueError, match="height_code"):
        TransFusionHeadLoss(
            _NUM_CLASSES,
            point_cloud_range=_POINT_CLOUD_RANGE,
            voxel_size=_VOXEL_SIZE,
            feature_map_stride=_STRIDE,
            height_code="bottom",  # type: ignore[arg-type]
        )


def test_transfusion_loss_half_precision_logits_match_single_precision() -> None:
    output, data = _data()
    expected = _loss()(output, data)

    out = _loss()({key: value.half() for key, value in output.items()}, data)

    assert torch.isfinite(out["loss"])
    assert out["loss"].item() == pytest.approx(expected["loss"].item(), rel=2e-2)


def test_transfusion_loss_zero_extent_box_is_finite() -> None:
    output, data = _data()
    data[DataKeys.BOX][0, 5] = 0.0

    out = _loss()(output, data)

    assert torch.isfinite(out["loss"]) and torch.isfinite(out["box_loss"])


def test_transfusion_loss_ignores_a_box_outside_the_range() -> None:
    output, data = _data()
    expected = _loss()(output, data)
    outside = data[DataKeys.BOX][:1] + torch.tensor([40.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    data = {
        DataKeys.BOX: torch.cat([data[DataKeys.BOX], outside]),
        DataKeys.LABEL: torch.cat([data[DataKeys.LABEL], torch.tensor([0])]),
        DataKeys.BATCH_BOX: torch.cat([data[DataKeys.BATCH_BOX], torch.tensor([1])]),
    }
    torch.testing.assert_close(_loss()(output, data), expected)


@pytest.mark.parametrize(
    "velocity",
    [pytest.param(None, id="missing"), pytest.param(torch.full((3, 2), float("nan")), id="nan")],
)
def test_transfusion_loss_unknown_velocity_adds_nothing(velocity: Optional[Tensor]) -> None:
    output, data = _data()
    expected = _loss()(output, data)
    loss_fn = _loss(code_weights=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2))
    if velocity is not None:
        data[DataKeys.BOX] = torch.cat([data[DataKeys.BOX], velocity], dim=1)
    torch.testing.assert_close(loss_fn(output, data), expected)
