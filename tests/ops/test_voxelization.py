from typing import Literal, Optional

import pytest
import torch

from torch_pointcloud.ops.voxelization import (
    _point_to_voxel_generator,
    dense_voxelize,
    dynamic_voxelize,
    first_permutation,
    hard_voxelize,
    lookup_coordinates,
    majority_label,
    sparse_voxelize,
    trilinear_dense_devoxelize,
    trilinear_sparse_devoxelize,
    voxel_grid_fnv,
    voxel_patch_partition,
    voxelize_to_spconv_tensor,
)
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _PYG_LIB_AVAILABLE, _SPCONV_AVAILABLE


def test_dense_voxelize_mean_known_values() -> None:
    x = torch.tensor([[1.0], [3.0], [5.0]])
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    batch = torch.zeros(3, dtype=torch.long)
    out = dense_voxelize(x, pos, batch, resolution=2, reduce="mean")
    assert out.shape == (1, 1, 2, 2, 2)  # (B, C, x, y, z)
    assert out[0, 0, 0, 0, 0].item() == pytest.approx(2.0)
    assert out[0, 0, 1, 0, 0].item() == pytest.approx(5.0)
    assert out.sum().item() == pytest.approx(7.0)


def test_dense_voxelize_separates_batches() -> None:
    x = torch.tensor([[1.0], [5.0]])
    pos = torch.zeros(2, 3)
    batch = torch.tensor([0, 1])
    out = dense_voxelize(x, pos, batch, resolution=2, reduce="sum")
    assert out.shape == (2, 1, 2, 2, 2)
    assert out[0, 0, 0, 0, 0].item() == pytest.approx(1.0)
    assert out[1, 0, 0, 0, 0].item() == pytest.approx(5.0)


def test_dense_voxelize_rejects_non_3d_positions() -> None:
    with pytest.raises(ValueError, match="must be 3D"):
        dense_voxelize(torch.zeros(2, 1), torch.zeros(2, 2), torch.zeros(2, dtype=torch.long), resolution=2)


def test_trilinear_dense_devoxelize_at_grid_points() -> None:
    x_voxel = torch.arange(8.0).view(1, 1, 2, 2, 2)  # value at (x, y, z) = 4x + 2y + z
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    batch = torch.zeros(3, dtype=torch.long)
    out = trilinear_dense_devoxelize(x_voxel, pos, batch, resolution=2)
    assert out.shape == (3, 1)
    assert out[:, 0].tolist() == [0.0, 4.0, 7.0]


def test_trilinear_dense_devoxelize_midpoint_averages_neighbors() -> None:
    x_voxel = torch.arange(8.0).view(1, 1, 2, 2, 2)
    pos = torch.tensor([[0.5, 0.0, 0.0]])
    batch = torch.zeros(1, dtype=torch.long)
    out = trilinear_dense_devoxelize(x_voxel, pos, batch, resolution=2)
    assert out.item() == pytest.approx(2.0)  # midpoint of voxels at x=0 (value 0) and x=1 (value 4)


def test_trilinear_devoxelize_inverts_dense_voxelize_at_grid_points() -> None:
    x = torch.tensor([[1.0], [3.0], [5.0]])
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    batch = torch.zeros(3, dtype=torch.long)
    x_voxel = dense_voxelize(x, pos, batch, resolution=2)
    out = trilinear_dense_devoxelize(x_voxel, pos, batch, resolution=2)
    assert out[:, 0].tolist() == [2.0, 2.0, 5.0]


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_sparse_voxelize_mean_known_values() -> None:
    # Exact binary fractions: the first two points share the voxel at grid (0, 0, 0), the third is at (2, 0, 0).
    x = torch.tensor([[2.0], [4.0], [10.0]])
    pos = torch.tensor([[0.0625, 0.0625, 0.0625], [0.125, 0.0625, 0.0625], [0.5625, 0.0625, 0.0625]])
    batch = torch.zeros(3, dtype=torch.long)
    x_voxel, pos_voxel, batch_voxel, inverse = sparse_voxelize(
        x, pos, batch, voxel_size=0.25, reduce="mean", return_inverse=True
    )
    assert x_voxel.shape == (2, 1)
    assert pos_voxel.dtype == torch.int32
    assert batch_voxel.tolist() == [0, 0]
    assert torch.equal(x_voxel[inverse], torch.tensor([[3.0], [3.0], [10.0]]))
    order = pos_voxel[:, 0].argsort()
    assert pos_voxel[order].tolist() == [[0, 0, 0], [2, 0, 0]]


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_sparse_voxelize_separates_batches() -> None:
    x = torch.tensor([[1.0], [5.0]])
    pos = torch.zeros(2, 3)
    batch = torch.tensor([0, 1])
    x_voxel, pos_voxel, batch_voxel = sparse_voxelize(x, pos, batch, voxel_size=0.25)
    assert x_voxel.shape == (2, 1)
    order = batch_voxel.argsort()
    assert batch_voxel[order].tolist() == [0, 1]
    assert x_voxel[order].tolist() == [[1.0], [5.0]]


def test_sparse_voxelize_grid_origin_keeps_the_first_point_of_each_cell() -> None:
    x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    pos = torch.tensor([[-0.3, 0.1, 0.0], [-0.4, 0.2, 0.0], [0.6, 0.1, 0.0], [-0.3, 0.1, 0.0]])
    batch = torch.tensor([0, 0, 0, 1])
    x_voxel, pos_voxel, batch_voxel, inverse = sparse_voxelize(
        x,
        pos,
        batch,
        voxel_size=0.5,
        reduce="first",
        return_inverse=True,
        origin="grid",
    )

    # Cells floor(pos / 0.5) through the origin, negative ones included, one per scene.
    assert pos_voxel.dtype == torch.int32
    assert sorted(zip(batch_voxel.tolist(), map(tuple, pos_voxel.tolist()))) == [
        (0, (-1, 0, 0)),
        (0, (1, 0, 0)),
        (1, (-1, 0, 0)),
    ]
    assert x_voxel[inverse].view(-1).tolist() == [1.0, 1.0, 3.0, 4.0]


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_sparse_voxelize_first_point_follows_the_input_order_of_an_unsorted_batch() -> None:
    x = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
    pos = torch.tensor([[0.1, 0.1, 0.1], [0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.9, 0.9, 0.9], [0.2, 0.1, 0.1]])
    batch = torch.tensor([1, 0, 1, 0, 0])
    for origin in ("min", "grid"):
        x_voxel, pos_voxel, batch_voxel, inverse = sparse_voxelize(
            x,
            pos,
            batch,
            voxel_size=0.5,
            reduce="first",
            return_inverse=True,
            origin=origin,
        )

        assert sorted(zip(batch_voxel.tolist(), map(tuple, pos_voxel.tolist()))) == [
            (0, (0, 0, 0)),
            (0, (1, 1, 1)),
            (1, (0, 0, 0)),
        ]
        assert x_voxel[inverse].view(-1).tolist() == [1.0, 2.0, 1.0, 4.0, 2.0]


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu"),
        pytest.param("cuda", marks=pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")),
    ],
)
def test_sparse_voxelize_gives_each_voxel_the_cell_of_its_points(device: str) -> None:
    """Points on the boundaries of 0.02 cells and between them: no two voxels share their coordinates."""
    k = torch.arange(100, dtype=torch.float32)
    x = torch.cat([k, k + 0.5]) * 0.02
    pos = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], dim=1).to(device)
    batch = torch.zeros(len(pos), dtype=torch.long, device=device)
    _, pos_voxel, _, inverse = sparse_voxelize(pos[:, :1], pos, batch, 0.02, "mean", return_inverse=True)
    assert len(torch.unique(pos_voxel, dim=0)) == len(pos_voxel)
    assert torch.equal(pos_voxel[inverse].cpu().long(), torch.div(pos.cpu(), 0.02, rounding_mode="trunc").long())


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_sparse_voxelize_starts_the_grid_of_each_cloud_at_its_own_minimum() -> None:
    torch.manual_seed(0)
    pos = torch.rand(500, 3)
    batch = torch.zeros(500, dtype=torch.long)
    _, alone, _, inverse_alone = sparse_voxelize(pos, pos, batch, 0.05, return_inverse=True)

    packed = torch.cat([pos, pos - 0.0173])
    batch = torch.arange(2).repeat_interleave(500)
    _, batched, _, inverse_batched = sparse_voxelize(packed, packed, batch, 0.05, return_inverse=True)
    assert torch.equal(batched[inverse_batched[:500]], alone[inverse_alone])


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
@pytest.mark.parametrize("origin", [pytest.param("min"), pytest.param("grid")])
def test_sparse_voxelize_keeps_the_precision_of_map_coordinates(origin: Literal["min", "grid"]) -> None:
    cells = torch.randint(0, 40, (500, 3))
    cells[0] = 0
    corner = torch.tensor([650000.0, 6860000.0, 40.0], dtype=torch.float64)
    pos = corner + cells * 0.25 + 0.0625
    batch = torch.zeros(500, dtype=torch.long)
    _, pos_voxel, _, inverse = sparse_voxelize(pos, pos, batch, 0.25, return_inverse=True, origin=origin)
    start = (corner / 0.25).long() if origin == "grid" else 0
    assert torch.equal(pos_voxel[inverse].long(), cells + start)


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="the cells are compared between the CPU and CUDA")
@pytest.mark.parametrize(
    ("dtype", "unit", "size"),
    [
        pytest.param(torch.float32, 1000, 0.05, id="float32"),
        pytest.param(torch.float16, 1000, 0.05, id="float16"),
        pytest.param(torch.int64, 1, 14.0, id="int64"),
    ],
)
def test_voxels_are_the_same_on_cuda(dtype: torch.dtype, unit: int, size: float) -> None:
    torch.manual_seed(0)
    # Many coordinates lie on a cell boundary, where the rounding decides the cell.
    pos = (torch.randint(-3000, 3000, (5000, 3)) / unit).to(dtype)
    x, batch = torch.rand(5000, 1), torch.arange(2).repeat_interleave(2500)
    _, voxels, _ = sparse_voxelize(x, pos, batch, size, origin="grid")
    _, voxels_cuda, _ = sparse_voxelize(x.cuda(), pos.cuda(), batch.cuda(), size, origin="grid")
    assert torch.equal(voxels, voxels_cuda.cpu())
    assert torch.equal(voxel_grid_fnv(pos, size), voxel_grid_fnv(pos.cuda(), size).cpu())
    start = pos.min(dim=0).values
    assert torch.equal(voxel_grid_fnv(pos, size, start), voxel_grid_fnv(pos.cuda(), size, start.cuda()).cpu())


def test_sparse_voxelize_grid_origin_reduces_the_points_of_a_cell() -> None:
    x = torch.tensor([[1.0], [3.0], [5.0]])
    pos = torch.tensor([[-0.3, 0.1, 0.0], [-0.4, 0.2, 0.0], [0.6, 0.1, 0.0]])
    x_voxel, pos_voxel, _ = sparse_voxelize(x, pos, torch.zeros(3, dtype=torch.long), voxel_size=0.5, origin="grid")

    assert pos_voxel.tolist() == [[-1, 0, 0], [1, 0, 0]]
    assert x_voxel.view(-1).tolist() == [2.0, 5.0]


def test_point_to_voxel_generator_cache_is_bounded() -> None:
    assert _point_to_voxel_generator.cache_info().maxsize == 8


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
def test_hard_voxelize_known_voxel_indices() -> None:
    points = torch.tensor([[0.25, 0.25, 0.25], [0.75, 0.25, 0.25]])
    batch = torch.zeros(2, dtype=torch.long)
    voxels, voxel_indices, num_points = hard_voxelize(
        points, batch, (0.5, 0.5, 0.5), (0, 0, 0, 1, 1, 1), max_num_points=5, max_num_voxels=10
    )
    assert voxels.shape == (2, 5, 3)
    assert voxel_indices.tolist() == [[0, 0, 0, 0], [0, 0, 0, 1]]  # (batch, z, y, x)
    assert num_points.tolist() == [1, 1]
    assert voxels[0, 0].tolist() == [0.25, 0.25, 0.25]
    assert voxels[1, 0].tolist() == [0.75, 0.25, 0.25]


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
def test_hard_voxelize_batch_column() -> None:
    points = torch.tensor([[0.25, 0.25, 0.25], [0.25, 0.25, 0.25]])
    batch = torch.tensor([0, 1])
    voxels, voxel_indices, num_points = hard_voxelize(
        points, batch, (0.5, 0.5, 0.5), (0, 0, 0, 1, 1, 1), max_num_points=5, max_num_voxels=10
    )
    assert voxel_indices.shape == (2, 4)
    assert voxel_indices[:, 0].tolist() == [0, 1]
    assert num_points.tolist() == [1, 1]


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
def test_hard_voxelize_empty_input_returns_empty_outputs() -> None:
    voxels, voxel_indices, num_points = hard_voxelize(
        torch.zeros(0, 4),
        torch.zeros(0, dtype=torch.long),
        (0.1, 0.1, 0.1),
        (0, 0, 0, 1, 1, 1),
        max_num_points=5,
        max_num_voxels=10,
    )
    assert voxels.shape == (0, 5, 4)
    assert voxel_indices.shape == (0, 4)
    assert num_points.shape == (0,)
    assert voxel_indices.dtype == torch.int32
    assert num_points.dtype == torch.int32


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
def test_voxelize_to_spconv_tensor_keeps_first_point_and_aligns_origin() -> None:
    pos = torch.tensor([[0.01, 0.0, 0.0], [0.02, 0.0, 0.0], [-0.55, 0.21, 0.1], [0.0, 0.0, 0.0]])
    x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    batch = torch.tensor([0, 0, 0, 1])
    sparse, origin = voxelize_to_spconv_tensor(x, pos, batch, voxel_size=0.1, alignment=4)

    assert origin.tolist() == [-12, -4, -4]
    assert (origin % 4 == 0).all()
    cells = torch.cat([sparse.indices[:, :1].long(), sparse.indices[:, 1:].long() + origin], 1)
    rows = {tuple(row): feature for row, feature in zip(cells.tolist(), sparse.features.view(-1).tolist())}
    assert rows == {(0, 0, 0, 0): 1.0, (0, -6, 2, 1): 3.0, (1, 0, 0, 0): 4.0}
    assert sparse.indices[:, 1:].min() >= 4
    shape = torch.tensor(sparse.spatial_shape)
    assert (shape % 4 == 0).all() and (sparse.indices[:, 1:].max(0).values + 4 < shape).all()


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
def test_voxelize_to_spconv_tensor_rejects_an_empty_cloud() -> None:
    empty = torch.empty(0, 3)
    with pytest.raises(ValueError, match="empty point cloud"):
        voxelize_to_spconv_tensor(empty, empty, torch.empty(0, dtype=torch.long), voxel_size=0.1)


def _two_voxel_cloud() -> torch.Tensor:
    """Six points: 4 in voxel A=[0,1)^3 and 2 in voxel B=[1,2)x[0,1)^2."""
    return torch.tensor(
        [
            [0.1, 0.1, 0.1],
            [0.2, 0.2, 0.2],
            [0.3, 0.3, 0.3],
            [0.4, 0.4, 0.4],
            [1.1, 0.1, 0.1],
            [1.2, 0.2, 0.2],
        ]
    )


def test_voxel_grid_fnv_default_returns_only_hashed() -> None:
    """Without flags the return is a single $(N,)$ hash tensor (back-compat path)."""
    pos = _two_voxel_cloud()
    hashed = voxel_grid_fnv(pos, size=1.0)
    assert isinstance(hashed, torch.Tensor)
    assert hashed.shape == (6,)


def test_voxel_grid_fnv_inverse_marks_each_point_with_its_voxel_id() -> None:
    """`return_inverse=True` returns `(hashed, inverse)` where inverse is $(N,)$ consecutive voxel IDs."""
    pos = _two_voxel_cloud()
    hashed, inverse = voxel_grid_fnv(pos, size=1.0, return_inverse=True)
    assert hashed.shape == (6,)
    assert inverse.shape == (6,)
    # Points 0-3 share a voxel, points 4-5 share another; the two groups must differ in inverse.
    assert torch.equal(inverse[:4], inverse[:4][0].repeat(4))
    assert torch.equal(inverse[4:], inverse[4:][0].repeat(2))
    assert inverse[0].item() != inverse[4].item()


def test_voxel_grid_fnv_counts_returns_per_voxel_population() -> None:
    """`return_counts=True` returns `(hashed, count)` where `count` is $(V,)$ per-voxel sizes."""
    pos = _two_voxel_cloud()
    hashed, count = voxel_grid_fnv(pos, size=1.0, return_counts=True)
    assert hashed.shape == (6,)
    assert count.shape == (2,)
    assert sorted(count.tolist()) == [2, 4]


def test_voxel_grid_fnv_inverse_and_counts_return_triple() -> None:
    """Both flags enabled: returns `(hashed, inverse, count)` consistent with each other."""
    pos = _two_voxel_cloud()
    hashed, inverse, count = voxel_grid_fnv(pos, size=1.0, return_inverse=True, return_counts=True)
    assert hashed.shape == (6,) and inverse.shape == (6,) and count.shape == (2,)
    # `count[v]` must match how often `inverse` references voxel `v`.
    assert torch.equal(torch.bincount(inverse), count)


def test_first_permutation_picks_first_occurrence() -> None:
    cluster = torch.tensor([1, 0, 1, 2, 0])
    perm = first_permutation(cluster)
    assert perm.tolist() == [1, 0, 3]


def test_first_permutation_with_explicit_num_clusters() -> None:
    cluster = torch.tensor([0, 0, 1, 1, 1, 2])
    perm = first_permutation(cluster, num_clusters=3)
    assert perm.tolist() == [0, 2, 5]


def test_first_permutation_empty() -> None:
    cluster = torch.empty(0, dtype=torch.long)
    perm = first_permutation(cluster)
    assert perm.shape == (0,)
    assert perm.dtype == torch.long


@pytest.mark.parametrize(
    "labels, cluster, ignore_index, expected",
    [
        pytest.param([2, 2, 0, 1, 1, 0], [0, 0, 0, 1, 1, 1], None, [2, 1], id="majority"),
        pytest.param([0, 1, 1, 0], [0, 0, 1, 1], None, [0, 0], id="tie-to-lowest-class"),
        pytest.param([2, 255, 255, 1], [0, 0, 0, 1], 255, [255, 1], id="ignored-majority"),
        pytest.param([255, 1], [0, 0], 255, [1], id="tie-against-ignored"),
        pytest.param([-1, -1, 0, 2], [0, 0, 1, 1], -1, [-1, 0], id="negative-ignore-index"),
    ],
)
def test_majority_label(labels: list, cluster: list, ignore_index: Optional[int], expected: list) -> None:
    result = majority_label(torch.tensor(labels), torch.tensor(cluster), num_classes=3, ignore_index=ignore_index)
    assert torch.equal(result, torch.tensor(expected))


def test_majority_label_counts_above_label_dtype_range() -> None:
    labels = torch.cat([torch.full((256,), 1), torch.full((200,), 2)]).to(torch.uint8)
    result = majority_label(labels, torch.zeros(456, dtype=torch.long), num_classes=3)
    assert torch.equal(result, torch.tensor([1]))


@pytest.mark.parametrize(
    "labels, ignore_index",
    [
        pytest.param([0, 3, 1], None, id="above-num-classes"),
        pytest.param([0, -1, 1], None, id="negative"),
        pytest.param([0, 4, 255], 255, id="above-num-classes-with-ignore-index"),
    ],
)
def test_majority_label_out_of_range_labels_raise(labels: list, ignore_index: Optional[int]) -> None:
    with pytest.raises(ValueError, match="labels"):
        majority_label(torch.tensor(labels), torch.tensor([0, 0, 1]), num_classes=3, ignore_index=ignore_index)


@pytest.mark.parametrize(
    "ignore_index, expected",
    [
        pytest.param(None, [0, 1, 0], id="first-class"),
        pytest.param(255, [255, 1, 255], id="ignore-index"),
    ],
)
def test_majority_label_empty_clusters(ignore_index: Optional[int], expected: list) -> None:
    result = majority_label(
        torch.tensor([1]),
        torch.tensor([1]),
        num_classes=3,
        num_clusters=3,
        ignore_index=ignore_index,
    )
    assert torch.equal(result, torch.tensor(expected))


def test_lookup_coordinates_finds_rows_and_flags_missing() -> None:
    coordinates = torch.tensor([[0, 1, 2], [0, -3, 0], [1, 1, 2], [0, 0, 7]])
    query = torch.tensor([[1, 1, 2], [0, 1, 3], [0, -3, 0], [0, 0, 7], [2, 1, 2]])
    assert lookup_coordinates(coordinates, query).tolist() == [2, -1, 1, 3, -1]


def test_lookup_coordinates_matches_brute_force() -> None:
    generator = torch.Generator().manual_seed(0)
    coordinates = torch.unique(torch.randint(-20, 20, (300, 4), generator=generator), dim=0)
    query = torch.randint(-20, 20, (500, 4), generator=generator)
    expected = [next((j for j, row in enumerate(coordinates.tolist()) if row == q), -1) for q in query.tolist()]
    assert lookup_coordinates(coordinates, query).tolist() == expected


def test_lookup_coordinates_accepts_mixed_integer_types_and_repeated_queries() -> None:
    coordinates = torch.tensor([[0, 4, 4, 4], [1, 4, 4, 4], [0, 0, 0, 0]], dtype=torch.int32)
    query = torch.tensor([[1, 4, 4, 4], [1, 4, 4, 4], [1, 0, 0, 0], [0, 0, 0, 0]])
    index = lookup_coordinates(coordinates, query)

    assert index.dtype == torch.long
    assert index.tolist() == [1, 1, -1, 2]


def test_lookup_coordinates_empty_inputs() -> None:
    assert lookup_coordinates(torch.zeros(0, 4, dtype=torch.long), torch.zeros(3, 4, dtype=torch.long)).tolist() == [
        -1,
        -1,
        -1,
    ]
    assert lookup_coordinates(torch.zeros(2, 4, dtype=torch.long), torch.zeros(0, 4, dtype=torch.long)).shape == (0,)


def test_lookup_coordinates_rejects_width_mismatch() -> None:
    with pytest.raises(ValueError, match="same width"):
        lookup_coordinates(torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 3, dtype=torch.long))


def test_trilinear_sparse_devoxelize_reads_voxels_on_the_grid() -> None:
    x_voxel = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    pos_voxel = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 0, 0]])
    batch_voxel = torch.tensor([0, 0, 1])
    pos = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    out = trilinear_sparse_devoxelize(x_voxel, pos_voxel, batch_voxel, pos, torch.tensor([0, 1, 0]))
    assert out.tolist() == [[2.0, 20.0], [3.0, 30.0], [1.0, 10.0]]


def test_trilinear_sparse_devoxelize_missing_voxels_count_as_zero() -> None:
    x_voxel = torch.tensor([[4.0]])
    pos_voxel = torch.tensor([[0, 0, 0]])
    batch_voxel = torch.tensor([0])
    pos = torch.tensor([[0.5, 0.5, 0.5], [0.25, 0.0, 0.0], [5.0, 5.0, 5.0]])
    out = trilinear_sparse_devoxelize(x_voxel, pos_voxel, batch_voxel, pos, torch.zeros(3, dtype=torch.long))
    assert out.view(-1).tolist() == pytest.approx([0.5, 3.0, 0.0])


def test_trilinear_sparse_devoxelize_matches_dense_on_a_full_grid() -> None:
    generator = torch.Generator().manual_seed(0)
    grid = torch.rand(1, 2, 4, 4, 4, generator=generator)
    pos_voxel = torch.stack(torch.meshgrid(*[torch.arange(4)] * 3, indexing="ij"), -1).view(-1, 3)
    x_voxel = grid[0].permute(1, 2, 3, 0).reshape(-1, 2)
    pos = torch.rand(50, 3, generator=generator) * 3
    batch = torch.zeros(50, dtype=torch.long)
    sparse = trilinear_sparse_devoxelize(x_voxel, pos_voxel, torch.zeros(64, dtype=torch.long), pos, batch)
    dense = trilinear_dense_devoxelize(grid, pos, batch, resolution=4)
    torch.testing.assert_close(sparse, dense)
    # Every corner is occupied, so renormalizing changes nothing.
    normalized = trilinear_sparse_devoxelize(
        x_voxel,
        pos_voxel,
        torch.zeros(64, dtype=torch.long),
        pos,
        batch,
        normalize=True,
    )
    torch.testing.assert_close(normalized, dense)


def test_trilinear_sparse_devoxelize_normalize_averages_the_occupied_corners() -> None:
    x_voxel = torch.tensor([[2.0], [6.0], [9.0]])
    pos_voxel = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 0, 0]])
    batch_voxel = torch.tensor([0, 0, 1])
    pos = torch.tensor([[0.25, 0.5, 0.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0], [0.5, 0.5, 0.5]])
    batch = torch.tensor([0, 0, 0, 1])
    out = trilinear_sparse_devoxelize(x_voxel, pos_voxel, batch_voxel, pos, batch, normalize=True)

    # Weights 0.375 and 0.125 on the two occupied corners, divided by their sum; scene 1 reads only its own voxel.
    assert out.view(-1).tolist() == pytest.approx([3.0, 2.0, 0.0, 9.0])


def test_trilinear_sparse_devoxelize_normalize_in_half_precision_reads_zeros_without_corners() -> None:
    x_voxel = torch.tensor([[2.0], [6.0]], dtype=torch.half)
    pos_voxel = torch.tensor([[0, 0, 0], [1, 0, 0]])
    pos = torch.tensor([[0.25, 0.5, 0.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0]], dtype=torch.half)
    zeros = torch.zeros(3, dtype=torch.long)
    out = trilinear_sparse_devoxelize(x_voxel, pos_voxel, zeros[:2], pos, zeros, normalize=True)

    assert out.dtype == torch.half
    assert out.view(-1).tolist() == pytest.approx([3.0, 2.0, 0.0])


def test_trilinear_sparse_devoxelize_backward_reaches_the_voxels() -> None:
    x_voxel = torch.tensor([[1.0], [3.0]], requires_grad=True)
    pos_voxel = torch.tensor([[0, 0, 0], [1, 0, 0]])
    pos = torch.tensor([[0.25, 0.0, 0.0], [0.5, 0.5, 0.0]])
    for normalize in (False, True):
        out = trilinear_sparse_devoxelize(
            x_voxel,
            pos_voxel,
            torch.zeros(2, dtype=torch.long),
            pos,
            torch.zeros(2, dtype=torch.long),
            normalize=normalize,
        )
        (grad,) = torch.autograd.grad(out.sum(), x_voxel)
        assert torch.isfinite(grad).all() and (grad > 0).all()


def test_trilinear_sparse_devoxelize_empty_inputs() -> None:
    empty = torch.empty(0, dtype=torch.long)
    out = trilinear_sparse_devoxelize(torch.empty(0, 2), torch.empty(0, 3), empty, torch.rand(3, 3), empty.new_zeros(3))
    assert out.shape == (3, 2) and not out.any()
    out = trilinear_sparse_devoxelize(torch.rand(2, 2), torch.zeros(2, 3), empty.new_zeros(2), torch.empty(0, 3), empty)
    assert out.shape == (0, 2)


def test_voxel_patch_partition_known_values() -> None:
    pos_grid = torch.tensor([[0, 0, 0], [1, 2, 3], [4, 0, 0], [0, 0, 0]])
    batch = torch.tensor([0, 0, 0, 1])

    patch_grid, patch_batch, inverse, offset = voxel_patch_partition(pos_grid, batch, patch_size=4)

    assert torch.equal(patch_grid, torch.tensor([[0, 0, 0], [1, 0, 0], [0, 0, 0]]))
    assert torch.equal(patch_batch, torch.tensor([0, 0, 1]))
    assert torch.equal(inverse, torch.tensor([0, 0, 1, 2]))
    assert torch.equal(offset, torch.tensor([0, 1 * 16 + 2 * 4 + 3, 0, 0]))


def test_voxel_patch_partition_round_trips_the_voxel_coordinates() -> None:
    torch.manual_seed(0)
    pos_grid = torch.unique(torch.randint(0, 20, (500, 3)), dim=0)
    batch = (torch.arange(pos_grid.size(0)) >= pos_grid.size(0) // 2).long()
    k = 5

    patch_grid, patch_batch, inverse, offset = voxel_patch_partition(pos_grid, batch, patch_size=k)

    local = torch.stack([offset // (k * k), offset // k % k, offset % k], dim=1)
    assert torch.equal(patch_grid[inverse] * k + local, pos_grid)
    assert torch.equal(patch_batch[inverse], batch)
    assert bool((patch_batch.diff() >= 0).all())
    assert torch.unique(torch.stack([inverse, offset], dim=1), dim=0).size(0) == pos_grid.size(0)


def test_voxel_patch_partition_rejects_empty_patches() -> None:
    with pytest.raises(ValueError, match="patch_size"):
        voxel_patch_partition(torch.zeros(1, 3, dtype=torch.long), torch.zeros(1, dtype=torch.long), patch_size=0)


def test_dynamic_voxelize_means_points_and_sorts_voxels() -> None:
    points = torch.tensor([[0.8, 0.8, 0.8, 5.0], [0.2, 0.2, 0.2, 1.0], [0.4, 0.2, 0.2, 3.0], [1.5, 0.2, 0.2, 7.0]])
    batch = torch.tensor([1, 0, 0, 0])
    voxels, voxel_indices, num_points = dynamic_voxelize(points, batch, (0.5, 0.5, 0.5), (0, 0, 0, 1, 1, 1))
    # The out-of-range point is dropped; voxels come out sorted by (batch, z, y, x).
    assert voxel_indices.tolist() == [[0, 0, 0, 0], [1, 1, 1, 1]]
    assert num_points.tolist() == [2, 1]
    assert torch.allclose(voxels, torch.tensor([[0.3, 0.2, 0.2, 2.0], [0.8, 0.8, 0.8, 5.0]]))
    assert voxel_indices.dtype == torch.int32 and num_points.dtype == torch.int32


def test_dynamic_voxelize_assigns_half_precision_points_like_float32() -> None:
    torch.manual_seed(0)
    points = (torch.rand(500, 4) * torch.tensor([70.4, 80.0, 4.0, 1.0]) + torch.tensor([0.0, -40.0, -3.0, 0.0])).half()
    batch = torch.zeros(500, dtype=torch.long)
    voxel_size, point_cloud_range = (0.05, 0.05, 0.1), (0.0, -40.0, -3.0, 70.4, 40.0, 1.0)
    _, half_indices, half_counts = dynamic_voxelize(points, batch, voxel_size, point_cloud_range)
    _, indices, counts = dynamic_voxelize(points.float(), batch, voxel_size, point_cloud_range)
    assert torch.equal(half_indices, indices) and torch.equal(half_counts, counts)


def test_dynamic_voxelize_means_a_crowded_voxel_in_half_precision() -> None:
    points = torch.full((2000, 4), 70.0, dtype=torch.float16)
    batch = torch.zeros(2000, dtype=torch.long)
    voxels, _, num_points = dynamic_voxelize(points, batch, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 100.0, 100.0, 100.0))
    assert voxels.dtype == torch.float16
    assert voxels.tolist() == [[70.0] * 4]
    assert num_points.tolist() == [2000]
