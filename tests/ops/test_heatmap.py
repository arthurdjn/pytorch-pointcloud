import math
from typing import Any, Dict, Literal, Tuple

import pytest
import torch

from torch_pointcloud.ops.heatmap import (
    decode_query_codes,
    draw_gaussian_to_heatmap,
    draw_heatmap_targets,
    draw_sparse_heatmap_targets,
    gaussian_radius,
    transpose_gather,
)
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE


def test_gaussian_radius_monotonic_in_size() -> None:
    sizes = torch.tensor([2.0, 4.0, 8.0, 16.0])
    r = gaussian_radius(sizes, sizes)
    assert torch.all(r[1:] > r[:-1])


def test_gaussian_radius_symmetric_in_args() -> None:
    height = torch.tensor([3.0, 7.0, 11.0])
    width = torch.tensor([5.0, 2.0, 9.0])
    assert torch.allclose(gaussian_radius(height, width), gaussian_radius(width, height))


def test_draw_gaussian_peaks_at_one_at_center() -> None:
    hm = torch.zeros(21, 21)
    draw_gaussian_to_heatmap(hm, torch.tensor([10.0, 10.0]), radius=4)
    assert torch.isclose(hm[10, 10], torch.tensor(1.0))
    assert hm.max().item() == hm[10, 10].item()


def test_draw_gaussian_is_symmetric() -> None:
    hm = torch.zeros(21, 21)
    draw_gaussian_to_heatmap(hm, torch.tensor([10.0, 10.0]), radius=4)
    assert torch.allclose(hm, hm.flip(0))
    assert torch.allclose(hm, hm.flip(1))
    assert torch.allclose(hm, hm.t())


def test_draw_gaussian_max_combines() -> None:
    hm = torch.zeros(21, 21)
    draw_gaussian_to_heatmap(hm, torch.tensor([10.0, 10.0]), radius=4)
    draw_gaussian_to_heatmap(hm, torch.tensor([12.0, 10.0]), radius=4)
    assert torch.isclose(hm[10, 10], torch.tensor(1.0))
    assert torch.isclose(hm[10, 12], torch.tensor(1.0))


def test_draw_gaussian_k_scales_peak() -> None:
    hm = torch.zeros(21, 21)
    draw_gaussian_to_heatmap(hm, torch.tensor([10.0, 10.0]), radius=4, k=0.5)
    assert torch.isclose(hm[10, 10], torch.tensor(0.5))


def test_draw_gaussian_out_of_bounds_center_draws_clipped_tail() -> None:
    hm = torch.zeros(10, 10)
    draw_gaussian_to_heatmap(hm, torch.tensor([-1.0, 2.0]), radius=2)
    # Only the in-bounds tail of the Gaussian appears, identical to the same splat on a wider map.
    ref = torch.zeros(10, 30)
    draw_gaussian_to_heatmap(ref, torch.tensor([19.0, 2.0]), radius=2)
    assert torch.allclose(hm, ref[:, 20:30])
    assert hm[2, 0] > hm[2, 1] > 0
    assert hm[:, 2:].sum() == 0


def test_draw_gaussian_fully_outside_center_draws_nothing() -> None:
    hm = torch.zeros(10, 10)
    draw_gaussian_to_heatmap(hm, torch.tensor([-4.0, 2.0]), radius=2)
    assert hm.sum() == 0


def test_draw_heatmap_targets_shapes_and_peak() -> None:
    boxes = torch.tensor([[0.0, 0.0, -1.0, 4.0, 2.0, 1.5, 0.3]])
    labels = torch.tensor([0])
    hm, reg, inds, mask = draw_heatmap_targets(
        boxes,
        labels,
        num_classes=3,
        feature_map_size=(16, 20),
        voxel_size=[0.5, 0.5, 0.5],
        point_cloud_range=[-4.0, -5.0, -2.0, 4.0, 5.0, 2.0],
        feature_map_stride=1,
        num_max_objs=64,
    )
    assert hm.shape == (3, 20, 16)
    assert reg.shape == (64, 8)
    assert inds.shape == (64,) and inds.dtype == torch.long
    assert mask.shape == (64,) and mask.dtype == torch.long
    assert int(mask.sum()) == 1
    assert torch.isclose(hm.max(), torch.tensor(1.0))
    peak_yx = (hm[0] == hm[0].max()).nonzero()[0]
    assert int(inds[0]) == int(peak_yx[0]) * 16 + int(peak_yx[1])


def test_draw_heatmap_targets_regression_encoding() -> None:
    boxes = torch.tensor([[0.0, 0.0, -1.25, 4.0, 2.0, 1.5, 0.3]])
    labels = torch.tensor([1])
    _, reg, _, mask = draw_heatmap_targets(
        boxes,
        labels,
        num_classes=2,
        feature_map_size=(16, 16),
        voxel_size=[0.5, 0.5, 0.5],
        point_cloud_range=[-4.0, -4.0, -2.0, 4.0, 4.0, 2.0],
        feature_map_stride=1,
    )
    assert reg[0, 2].item() == -1.25
    assert torch.allclose(reg[0, 3:6], boxes[0, 3:6].log())
    assert torch.isclose(reg[0, 6], torch.cos(boxes[0, 6]))
    assert torch.isclose(reg[0, 7], torch.sin(boxes[0, 6]))


def test_draw_heatmap_targets_zero_height_box_is_assigned_finite_targets() -> None:
    boxes = torch.tensor([[0.0, 0.0, -1.0, 4.0, 2.0, 0.0, 0.3]])
    labels = torch.tensor([0])
    _, reg, _, mask = draw_heatmap_targets(
        boxes,
        labels,
        num_classes=1,
        feature_map_size=(16, 16),
        voxel_size=[0.5, 0.5, 0.5],
        point_cloud_range=[-4.0, -4.0, -2.0, 4.0, 4.0, 2.0],
        feature_map_stride=1,
    )
    assert int(mask.sum()) == 1
    assert torch.isfinite(reg).all()
    assert torch.isclose(reg[0, 5], torch.tensor(1e-5).log())


def test_transpose_gather_reads_channel_vectors_at_flat_indices() -> None:
    feat = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    ind = torch.tensor([[0, 7], [19, 3]])
    out = transpose_gather(feat, ind)
    assert out.shape == (2, 2, 3)
    # Cell 7 of scene 0 is (y=1, x=2): channel c holds feat[0, c, 1, 2].
    assert torch.equal(out[0, 1], feat[0, :, 1, 2])
    assert torch.equal(out[1, 0], feat[1, :, 3, 4])
    assert torch.equal(out[1, 1], feat[1, :, 0, 3])


def test_transpose_gather_matches_draw_heatmap_targets_indices() -> None:
    """Gathering a map built from `y * W + x` indices recovers the per-object peak-cell values."""
    boxes = torch.tensor([[0.0, 0.0, -1.0, 4.0, 2.0, 1.5, 0.3]])
    labels = torch.tensor([0])
    _, _, inds, mask = draw_heatmap_targets(
        boxes,
        labels,
        num_classes=1,
        feature_map_size=(16, 20),
        voxel_size=[0.5, 0.5, 0.5],
        point_cloud_range=[-4.0, -5.0, -2.0, 4.0, 5.0, 2.0],
        feature_map_stride=1,
        num_max_objs=4,
    )
    feat = torch.arange(20 * 16, dtype=torch.float32).reshape(1, 1, 20, 16)
    out = transpose_gather(feat, inds.unsqueeze(0))
    assert out.shape == (1, 4, 1)
    assert int(mask[0]) == 1
    assert out[0, 0, 0] == float(inds[0])  # feat holds its own flat index at every cell


def test_draw_heatmap_targets_empty() -> None:
    hm, reg, inds, mask = draw_heatmap_targets(
        torch.zeros(0, 7),
        torch.zeros(0, dtype=torch.long),
        num_classes=2,
        feature_map_size=(8, 8),
        voxel_size=[0.5, 0.5, 0.5],
        point_cloud_range=[-2.0, -2.0, -2.0, 2.0, 2.0, 2.0],
        feature_map_stride=1,
    )
    assert hm.shape == (2, 8, 8) and hm.sum() == 0
    assert int(mask.sum()) == 0


def _draw_heatmap_targets_loop(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    **kwargs: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The per-object loop the vectorized `draw_heatmap_targets` replaced, kept as the reference."""
    num_classes, feature_map_size = kwargs["num_classes"], kwargs["feature_map_size"]
    voxel_size, point_cloud_range = kwargs["voxel_size"], kwargs["point_cloud_range"]
    feature_map_stride, num_max_objs = kwargs["feature_map_stride"], kwargs["num_max_objs"]
    gaussian_overlap, min_radius = kwargs["gaussian_overlap"], kwargs["min_radius"]
    width, height = feature_map_size
    code_size = boxes.shape[-1] + 1
    heatmap = boxes.new_zeros(num_classes, height, width)
    reg_targets = boxes.new_zeros(num_max_objs, code_size)
    inds = boxes.new_zeros(num_max_objs, dtype=torch.long)
    mask = boxes.new_zeros(num_max_objs, dtype=torch.long)
    if boxes.shape[0] == 0:
        return heatmap, reg_targets, inds, mask

    x, y, z = boxes[:, 0], boxes[:, 1], boxes[:, 2]
    pos_x = torch.clamp((x - point_cloud_range[0]) / voxel_size[0] / feature_map_stride, min=0, max=width - 0.5)
    pos_y = torch.clamp((y - point_cloud_range[1]) / voxel_size[1] / feature_map_stride, min=0, max=height - 0.5)
    center = torch.stack([pos_x, pos_y], dim=-1)
    center_int = center.int()
    center_int_float = center_int.float()
    dx = boxes[:, 3] / voxel_size[0] / feature_map_stride
    dy = boxes[:, 4] / voxel_size[1] / feature_map_stride
    radius = torch.clamp_min(gaussian_radius(dy, dx, min_overlap=gaussian_overlap).int(), min_radius)
    for i in range(min(num_max_objs, boxes.shape[0])):
        if dx[i] <= 0 or dy[i] <= 0:
            continue

        if not (0 <= center_int[i, 0] <= width and 0 <= center_int[i, 1] <= height):
            continue

        draw_gaussian_to_heatmap(heatmap[int(labels[i])], center[i], int(radius[i].item()))
        inds[i] = center_int[i, 1] * width + center_int[i, 0]
        mask[i] = 1
        reg_targets[i, 0:2] = center[i] - center_int_float[i]
        reg_targets[i, 2] = z[i]
        reg_targets[i, 3:6] = boxes[i, 3:6].clamp_min(1e-5).log()
        reg_targets[i, 6] = torch.cos(boxes[i, 6])
        reg_targets[i, 7] = torch.sin(boxes[i, 6])
        if boxes.shape[1] > 7:
            reg_targets[i, 8:] = boxes[i, 7:]
    return heatmap, reg_targets, inds, mask


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_draw_heatmap_targets_matches_per_object_loop(seed: int) -> None:
    """The vectorized drawing equals the per-object reference loop exactly (boxes near and over the map edges,
    big and degenerate boxes, velocity columns, a capped object count)."""
    torch.manual_seed(seed)
    num = 70
    boxes = torch.cat(
        [
            torch.rand(num, 2) * 60 - 30,  # some centers outside the +-24 range: clamped to the border
            torch.rand(num, 1) * 2 - 1,
            torch.rand(num, 3) * 12 + 0.1,  # wide radii
            (torch.rand(num, 1) - 0.5) * 6.28,
            torch.randn(num, 2),  # velocity
        ],
        dim=1,
    )
    boxes[:3, 3] = 0.0  # degenerate boxes are skipped
    labels = torch.randint(0, 4, (num,))
    kwargs: Dict[str, Any] = dict(
        num_classes=4,
        feature_map_size=(48, 40),
        voxel_size=(0.5, 0.6, 1.0),
        point_cloud_range=(-24.0, -24.0, -2.0, 24.0, 24.0, 2.0),
        feature_map_stride=1,
        num_max_objs=64,
        gaussian_overlap=0.1,
        min_radius=2,
    )
    expected = _draw_heatmap_targets_loop(boxes, labels, **kwargs)
    result = draw_heatmap_targets(boxes, labels, **kwargs)
    for got, ref in zip(result, expected):
        assert torch.equal(got, ref)


def _draw_sparse_heatmap_targets_loop(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    **kwargs: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The per-object loop the vectorized `draw_sparse_heatmap_targets` replaced, kept as the reference."""
    num_classes, voxel_xy, feature_map_size = kwargs["num_classes"], kwargs["voxel_xy"], kwargs["feature_map_size"]
    voxel_size, point_cloud_range = kwargs["voxel_size"], kwargs["point_cloud_range"]
    feature_map_stride, num_max_objs = kwargs["feature_map_stride"], kwargs["num_max_objs"]
    gaussian_overlap, min_radius = kwargs["gaussian_overlap"], kwargs["min_radius"]

    width, height = feature_map_size
    num_voxels = voxel_xy.shape[0]
    heatmap = boxes.new_zeros(num_classes, num_voxels)
    reg_targets = boxes.new_zeros(num_max_objs, boxes.shape[-1] + 1)
    inds = boxes.new_zeros(num_max_objs, dtype=torch.long)
    mask = boxes.new_zeros(num_max_objs, dtype=torch.long)
    if boxes.shape[0] == 0 or num_voxels == 0:
        return heatmap, reg_targets, inds, mask

    x, y, z = boxes[:, 0], boxes[:, 1], boxes[:, 2]
    pos_x = torch.clamp((x - point_cloud_range[0]) / voxel_size[0] / feature_map_stride, min=0, max=width - 0.5)
    pos_y = torch.clamp((y - point_cloud_range[1]) / voxel_size[1] / feature_map_stride, min=0, max=height - 0.5)
    center = torch.stack([pos_x, pos_y], dim=-1)
    dx = boxes[:, 3] / voxel_size[0] / feature_map_stride
    dy = boxes[:, 4] / voxel_size[1] / feature_map_stride
    radius = torch.clamp_min(gaussian_radius(dy, dx, min_overlap=gaussian_overlap).int(), min_radius)
    for k in range(min(num_max_objs, boxes.shape[0])):
        if dx[k] <= 0 or dy[k] <= 0:
            continue

        dist_center = ((voxel_xy - center[k]) ** 2).sum(dim=-1)
        nearest = int(dist_center.argmin())
        inds[k] = nearest
        mask[k] = 1
        cls = int(labels[k])
        r = int(radius[k].item())
        for distances in (dist_center, ((voxel_xy - voxel_xy[nearest]) ** 2).sum(dim=-1)):
            sigma = (2 * r + 1) / 6
            torch.max(heatmap[cls], torch.exp(-distances / (2 * sigma * sigma)), out=heatmap[cls])
        reg_targets[k, 0:2] = center[k] - voxel_xy[nearest]
        reg_targets[k, 2] = z[k]
        reg_targets[k, 3:6] = boxes[k, 3:6].clamp_min(1e-5).log()
        reg_targets[k, 6] = torch.cos(boxes[k, 6])
        reg_targets[k, 7] = torch.sin(boxes[k, 6])
        if boxes.shape[1] > 7:
            reg_targets[k, 8:] = boxes[k, 7:]
    return heatmap, reg_targets, inds, mask


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_draw_sparse_heatmap_targets_matches_per_object_loop(seed: int) -> None:
    """The vectorized sparse assignment equals the per-object reference loop (degenerate boxes, a capped count)."""
    torch.manual_seed(seed)
    num = 40
    boxes = torch.cat(
        [
            torch.rand(num, 2) * 24 - 12,
            torch.rand(num, 1),
            torch.rand(num, 3) * 6 + 0.2,
            torch.randn(num, 1),
            torch.randn(num, 2),
        ],
        dim=1,
    )
    boxes[:2, 4] = 0.0
    labels = torch.randint(0, 3, (num,))
    voxel_xy = torch.randint(0, 24, (300, 2)).float()
    kwargs: Dict[str, Any] = dict(
        num_classes=3,
        voxel_xy=voxel_xy,
        feature_map_size=(24, 24),
        voxel_size=(1.0, 1.0, 6.0),
        point_cloud_range=(-12.0, -12.0, -2.0, 12.0, 12.0, 4.0),
        feature_map_stride=1,
        num_max_objs=32,
        gaussian_overlap=0.1,
        min_radius=2,
    )
    expected = _draw_sparse_heatmap_targets_loop(boxes, labels, **kwargs)
    result = draw_sparse_heatmap_targets(boxes, labels, **kwargs)
    for got, ref in zip(result, expected):
        assert torch.allclose(got.float(), ref.float(), atol=1e-6, rtol=1e-6), (got - ref).abs().max()
    assert torch.equal(result[2], expected[2]) and torch.equal(result[3], expected[3])


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
@pytest.mark.parametrize(
    ("voxel_size", "feature_map_stride"),
    [
        pytest.param(0.075, 8, id="stride-8"),
        pytest.param(0.3, 3, id="stride-3"),
    ],
)
def test_draw_heatmap_targets_is_the_same_on_cuda_and_cpu(voxel_size: float, feature_map_stride: int) -> None:
    """Boxes centered on a cell boundary get the same peak cell and offset on both devices."""
    g = torch.Generator().manual_seed(0)
    width = 96
    step = voxel_size * feature_map_stride
    low = -0.5 * width * step
    boxes = torch.zeros(400, 7)
    boxes[:, :2] = low + torch.randint(0, width, (400, 2), generator=g) * step
    boxes[:, 3:6] = 0.5 + 4.0 * torch.rand(400, 3, generator=g)
    labels = torch.randint(0, 3, (400,), generator=g)
    kwargs: Dict[str, Any] = dict(
        num_classes=3,
        feature_map_size=(width, width),
        voxel_size=(voxel_size, voxel_size, 0.2),
        point_cloud_range=(low, low, -3.0, -low, -low, 3.0),
        feature_map_stride=feature_map_stride,
    )
    heatmap, reg_targets, inds, mask = draw_heatmap_targets(boxes, labels, **kwargs)
    heatmap_cuda, reg_targets_cuda, inds_cuda, mask_cuda = draw_heatmap_targets(boxes.cuda(), labels.cuda(), **kwargs)
    assert torch.equal(inds_cuda.cpu(), inds)
    assert torch.equal(mask_cuda.cpu(), mask)
    assert torch.equal(reg_targets_cuda[:, :2].cpu(), reg_targets[:, :2])
    assert torch.equal(heatmap_cuda.cpu() == 1.0, heatmap == 1.0)


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
def test_draw_sparse_heatmap_targets_projects_the_centers_the_same_on_cuda_and_cpu() -> None:
    g = torch.Generator().manual_seed(0)
    width = 48
    step = 0.075 * 8
    low = -0.5 * width * step
    cells = torch.randint(0, width, (200, 2), generator=g)
    quarter = torch.randint(0, 2, (200, 2), generator=g) * 0.25
    boxes = torch.zeros(200, 7)
    boxes[:, :2] = low + (cells + quarter) * step
    boxes[:, 3:6] = 0.5 + 4.0 * torch.rand(200, 3, generator=g)
    labels = torch.randint(0, 3, (200,), generator=g)
    voxel_xy = torch.cartesian_prod(torch.arange(width), torch.arange(width)).float()
    kwargs: Dict[str, Any] = dict(
        num_classes=3,
        feature_map_size=(width, width),
        voxel_size=(0.075, 0.075, 0.2),
        point_cloud_range=(low, low, -3.0, -low, -low, 3.0),
        feature_map_stride=8,
    )
    _, reg_targets, inds, mask = draw_sparse_heatmap_targets(boxes, labels, voxel_xy=voxel_xy, **kwargs)
    _, reg_targets_cuda, inds_cuda, mask_cuda = draw_sparse_heatmap_targets(
        boxes.cuda(),
        labels.cuda(),
        voxel_xy=voxel_xy.cuda(),
        **kwargs,
    )
    assert torch.equal(inds_cuda.cpu(), inds)
    assert torch.equal(mask_cuda.cpu(), mask)
    assert torch.equal(reg_targets_cuda[:, :2].cpu(), reg_targets[:, :2])


_QUERY_GRID: Dict[str, Any] = dict(
    voxel_size=(0.3, 0.3, 0.25),
    point_cloud_range=(-54.0, -54.0, -5.0, 54.0, 54.0, 3.0),
    feature_map_stride=8,
)


@pytest.mark.parametrize("height_code", [pytest.param("center", id="center"), pytest.param("top", id="top")])
def test_decode_query_codes_inverts_the_box_code(height_code: Literal["center", "top"]) -> None:
    torch.manual_seed(0)
    boxes = torch.cat(
        [
            torch.rand(2, 5, 2) * 100 - 50,
            torch.rand(2, 5, 1) * 4 - 3,
            torch.rand(2, 5, 3) * 4 + 0.5,
            torch.rand(2, 5, 1) * 6 - 3,
        ],
        dim=-1,
    )
    boxes[0, 0, 6] = math.pi - 1e-3
    boxes[0, 1, 6] = -math.pi + 1e-3
    center = (boxes[..., :2] + 54.0) / (8 * 0.3)
    height = boxes[..., 2:3] + boxes[..., 5:6] / 2 if height_code == "top" else boxes[..., 2:3]
    rot = torch.stack([boxes[..., 6].sin(), boxes[..., 6].cos()], dim=-1)

    decoded = decode_query_codes(center, height, boxes[..., 3:6].log(), rot, height_code=height_code, **_QUERY_GRID)

    assert decoded.shape == (2, 5, 7)
    assert torch.allclose(decoded, boxes, atol=1e-4)


def test_decode_query_codes_rejects_an_unknown_height_code() -> None:
    codes = (torch.zeros(1, 2), torch.zeros(1, 1), torch.zeros(1, 3), torch.tensor([[0.0, 1.0]]))
    with pytest.raises(ValueError, match="height_code"):
        decode_query_codes(*codes, height_code="bottom", **_QUERY_GRID)  # type: ignore[arg-type]
