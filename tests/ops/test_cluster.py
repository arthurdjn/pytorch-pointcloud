from typing import Callable, List, Literal
from unittest.mock import Mock, patch, sentinel

import pytest
import torch
import torch_geometric.nn.pool as pool
from torch import Tensor

from torch_pointcloud.ops.cluster import (
    FPS_TAKES_SAMPLE_RATIOS,
    dense_neighbors,
    fps,
    gather_neighbors,
    grid_cluster,
    group,
    knn,
    knn_graph,
    knn_interpolate,
    knn_table,
    mean_shift,
    radius,
    radius_graph,
    radius_knn,
    region_grow,
)
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _PYG_LIB_AVAILABLE


def test_fps_with_ratio_and_num_nodes() -> None:
    """Test that the utility fps raises a ValueError if both ratio and num_nodes are provided."""
    with pytest.raises(ValueError, match="Only one of `ratio` or `num_nodes` can be provided."):
        fps(sentinel.src, ratio=sentinel.ratio, num_nodes=sentinel.num_nodes)


@patch("torch_pointcloud.ops.cluster.pool.fps")
def test_fps_with_ratio(mock_fps: Mock) -> None:
    """Test that the utility fps wraps `torch_geometric.nn.pool.fps` and passes the correct arguments."""
    src = torch.randn(6, 3)
    batch = torch.zeros(6, dtype=torch.long)
    out = fps(
        src,
        batch=batch,
        ratio=0.5,
        batch_size=sentinel.batch_size,
        random_start=sentinel.random_start,
    )

    mock_fps.assert_called_once()
    call = mock_fps.call_args
    assert call.args[0] is src
    assert call.args[1] is batch
    assert call.kwargs["ratio"] == 0.5
    assert call.kwargs["random_start"] is sentinel.random_start
    assert call.kwargs["batch_size"] is sentinel.batch_size
    assert out is mock_fps.return_value


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_fps_num_nodes_matches_per_sample_fps() -> None:
    """A fixed count on clouds of uneven sizes gives, per cloud, the indices of running FPS on that cloud alone."""
    torch.manual_seed(0)
    sizes = [7, 300, 64]
    src = torch.randn(sum(sizes), 3)
    batch = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    ptr = [0, 7, 307, 371]

    out = fps(src, batch, num_nodes=32, random_start=False)

    expected = [fps(src[ptr[i] : ptr[i + 1]], num_nodes=32, random_start=False) + ptr[i] for i in range(len(sizes))]
    assert torch.equal(out, torch.cat(expected))
    assert torch.equal(fps(src, ptr=ptr, num_nodes=32, random_start=False), out)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
@pytest.mark.skipif(not FPS_TAKES_SAMPLE_RATIOS, reason="the fps kernel takes a single ratio")
def test_fps_num_nodes_samples_each_cloud_at_its_own_ratio() -> None:
    torch.manual_seed(0)
    sizes = [16, 400]
    src = torch.randn(sum(sizes), 3)
    batch = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))

    with patch("torch_pointcloud.ops.cluster.pool.fps", wraps=pool.fps) as mock_fps:
        out = fps(src, batch, num_nodes=8, random_start=False)

    assert torch.equal(batch[out].bincount(), torch.tensor([8, 8]))
    assert torch.allclose(mock_fps.call_args.kwargs["ratio"], torch.tensor([8 / 16, 8 / 400]))


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_fps_num_nodes_with_a_single_ratio_backend_matches_per_sample_ratios() -> None:
    torch.manual_seed(0)
    sizes = [16, 400]
    src = torch.randn(sum(sizes), 3)
    batch = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    expected = torch.cat(
        [
            pool.fps(src[:16], ratio=8 / 16, random_start=False),
            pool.fps(src[16:], ratio=8 / 400, random_start=False) + 16,
        ]
    )

    with (
        patch("torch_pointcloud.ops.cluster.FPS_TAKES_SAMPLE_RATIOS", False),
        patch("torch_pointcloud.ops.cluster.pool.fps", wraps=pool.fps) as mock_fps,
    ):
        out = fps(src, batch, num_nodes=8, random_start=False)

    assert mock_fps.call_args.kwargs["ratio"] == pytest.approx(8 / 16)
    assert torch.equal(out, expected)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_fps_with_num_nodes_repeat() -> None:
    """Test fps with num_nodes using real tensors.
    Verifies that if num_nodes > number of points, the first selected node is repeated."""
    src = torch.cat(
        [
            torch.tensor([[0.0], [1.0], [10.0], [3.0], [2.0], [4.0]]),
            torch.tensor([[0.0], [4.0], [1.0]]),
        ]
    )
    batch = torch.cat([torch.zeros(6), torch.ones(3)]).long()

    out = fps(src, batch=batch, num_nodes=5, random_start=False)

    assert out.shape == (10,)
    assert torch.equal(out[:5], torch.tensor([0, 2, 5, 4, 1]))
    assert torch.equal(out[5:], torch.tensor([6, 7, 8, 6, 6]))


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_group_shapes_and_overloads() -> None:
    """group densifies a variable-length packed batch into a regular $(B, G, k, 3)$ tensor; the
    return_indices overload adds the flat neighbor index without changing center / neighborhood."""
    torch.manual_seed(0)
    # two scenes of DIFFERENT sizes in one packed batch
    pos = torch.cat([torch.randn(1024, 3), torch.randn(2048, 3)])
    batch = torch.cat([torch.zeros(1024), torch.ones(2048)]).long()

    neighborhood, center = group(pos, batch, num_groups=64, group_size=32)
    assert neighborhood.shape == (2, 64, 32, 3)
    assert center.shape == (2, 64, 3)

    neighborhood_idx, center_idx, idx = group(pos, batch, num_groups=64, group_size=32, return_indices=True)
    assert idx.shape == (2 * 64 * 32,)
    assert torch.equal(center, center_idx)
    assert torch.equal(neighborhood, neighborhood_idx)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_group_recenters_on_its_centers() -> None:
    """Each neighborhood is recentered on its center, which is its own nearest neighbor, so every
    group contains an exactly-zero relative position."""
    torch.manual_seed(0)
    pos = torch.randn(512, 3)
    batch = torch.zeros(512, dtype=torch.long)

    neighborhood, _ = group(pos, batch, num_groups=32, group_size=16)
    has_self = (neighborhood.abs().sum(dim=-1) == 0).any(dim=-1)
    assert bool(has_self.all())


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_group_idx_indexes_packed_input() -> None:
    """The returned idx is the flat neighbor index into the packed input: gathering pos at idx and
    recentering reproduces the neighborhood exactly (two scenes of different sizes)."""
    torch.manual_seed(0)
    pos = torch.cat([torch.randn(800, 3), torch.randn(900, 3)])
    batch = torch.cat([torch.zeros(800), torch.ones(900)]).long()

    neighborhood, center, idx = group(pos, batch, num_groups=40, group_size=16, return_indices=True)
    gathered = pos[idx].view(2, 40, 16, 3) - center.unsqueeze(2)
    assert torch.equal(gathered, neighborhood)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_group_scene_smaller_than_num_group() -> None:
    """A scene with fewer points than num_groups still densifies (FPS repeats points), so the packed
    $(B, G, k, 3)$ shape holds even for degenerate scenes mixed with normal ones."""
    torch.manual_seed(0)
    pos = torch.cat([torch.randn(40, 3), torch.randn(1024, 3)])
    batch = torch.cat([torch.zeros(40), torch.ones(1024)]).long()

    neighborhood, center = group(pos, batch, num_groups=64, group_size=8)
    assert neighborhood.shape == (2, 64, 8, 3)
    assert center.shape == (2, 64, 3)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_group_scene_smaller_than_group_size_raises() -> None:
    """A scene with fewer points than group_size cannot yield full k-NN neighborhoods, so group
    raises a clear ValueError instead of a reshape RuntimeError."""
    torch.manual_seed(0)
    pos = torch.cat([torch.randn(20, 3), torch.randn(1024, 3)])
    batch = torch.cat([torch.zeros(20), torch.ones(1024)]).long()

    with pytest.raises(ValueError, match="group_size"):
        group(pos, batch, num_groups=64, group_size=32)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_group_deterministic_without_random_start() -> None:
    """random_start=False makes the grouping reproducible run-to-run."""
    torch.manual_seed(0)
    pos = torch.randn(1024, 3)
    batch = torch.zeros(1024, dtype=torch.long)

    first = group(pos, batch, num_groups=64, group_size=32, random_start=False)
    second = group(pos, batch, num_groups=64, group_size=32, random_start=False)
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])


@patch("torch_pointcloud.ops.cluster.knn")
@patch("torch_pointcloud.ops.cluster.fps")
def test_group_calls_fps_and_knn_with_correct_params(mock_fps: Mock, mock_knn: Mock) -> None:
    """group delegates to the internal fps / knn: fps gets the cloud, the batch, num_nodes=num_groups
    and the threaded random_start; knn gets the cloud, the FPS centers, group_size and the matching
    per-sample batch indices. fps / knn are mocked, so no pyg-lib is needed."""
    pos = torch.randn(8, 3)
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    idx_center = torch.tensor([0, 1, 4, 5])
    row = torch.arange(4).repeat_interleave(3)
    col = torch.tensor([0, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 7])
    mock_fps.return_value = idx_center
    mock_knn.return_value = (row, col)

    neighborhood, center, idx = group(pos, batch, num_groups=2, group_size=3, random_start=True, return_indices=True)

    mock_fps.assert_called_once()
    fps_args, fps_kwargs = mock_fps.call_args
    assert fps_args[0] is pos
    assert fps_args[1] is batch
    assert fps_kwargs["num_nodes"] == 2
    assert fps_kwargs["random_start"] is True

    mock_knn.assert_called_once()
    knn_args, knn_kwargs = mock_knn.call_args
    assert knn_args[0] is pos
    assert torch.equal(knn_args[1], pos[idx_center])
    assert knn_args[2] == 3
    assert knn_kwargs["batch_x"] is batch
    assert torch.equal(knn_kwargs["batch_y"], batch[idx_center])

    assert neighborhood.shape == (2, 2, 3, 3)
    assert center.shape == (2, 2, 3)
    assert idx.shape == (12,)


def test_knn_unsorted_batch_raises() -> None:
    pos = torch.randn(6, 3)
    batch = torch.tensor([0, 1, 0, 1, 0, 1])
    with pytest.raises(ValueError, match="`batch_x` must be sorted"):
        knn(pos, pos, k=2, batch_x=batch, batch_y=torch.zeros(6, dtype=torch.long))
    with pytest.raises(ValueError, match="`batch_y` must be sorted"):
        knn(pos, pos, k=2, batch_x=torch.zeros(6, dtype=torch.long), batch_y=batch)


def test_knn_graph_unsorted_batch_raises() -> None:
    pos = torch.randn(6, 3)
    batch = torch.tensor([0, 1, 0, 1, 0, 1])
    with pytest.raises(ValueError, match="`batch` must be sorted"):
        knn_graph(pos, k=2, batch=batch)


def test_fps_unsorted_batch_raises() -> None:
    pos = torch.randn(6, 3)
    batch = torch.tensor([0, 1, 0, 1, 0, 1])
    with pytest.raises(ValueError, match="`batch` must be sorted"):
        fps(pos, batch, num_nodes=2)
    with pytest.raises(ValueError, match="`batch` must be sorted"):
        fps(pos, batch, ratio=0.5)


def test_knn_interpolate_unsorted_batch_raises() -> None:
    x, pos = torch.randn(6, 2), torch.randn(6, 3)
    batch = torch.tensor([0, 1, 0, 1, 0, 1])
    with pytest.raises(ValueError, match="`batch_x` must be sorted"):
        knn_interpolate(x, pos, pos, batch_x=batch, batch_y=torch.zeros(6, dtype=torch.long), k=1)
    with pytest.raises(ValueError, match="`batch_y` must be sorted"):
        knn_interpolate(x, pos, pos, batch_x=torch.zeros(6, dtype=torch.long), batch_y=batch, k=1)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
@pytest.mark.parametrize("weighting", [pytest.param("squared", id="squared"), pytest.param("inverse", id="inverse")])
@pytest.mark.parametrize(
    "dtype", [pytest.param(torch.float16, id="float16"), pytest.param(torch.bfloat16, id="bfloat16")]
)
def test_knn_interpolate_half_precision_is_finite(dtype: torch.dtype, weighting: Literal["squared", "inverse"]) -> None:
    torch.manual_seed(0)
    x, pos = torch.randn(20, 4), torch.rand(20, 3)
    out = knn_interpolate(x.to(dtype), pos.to(dtype), pos.to(dtype), k=3, weighting=weighting)

    assert out.dtype == dtype
    assert torch.allclose(out.float(), x, atol=5e-2)


def test_radius_unsorted_batch_raises() -> None:
    pos = torch.randn(6, 3)
    batch = torch.tensor([0, 1, 0, 1, 0, 1])
    with pytest.raises(ValueError, match="`batch_x` must be sorted"):
        radius(pos, pos, r=1.0, batch_x=batch, batch_y=torch.zeros(6, dtype=torch.long))


def test_radius_graph_unsorted_batch_raises() -> None:
    pos = torch.randn(6, 3)
    batch = torch.tensor([0, 1, 0, 1, 0, 1])
    with pytest.raises(ValueError, match="`batch` must be sorted"):
        radius_graph(pos, r=1.0, batch=batch)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_radius_graph_keeps_edges_inside_each_sample() -> None:
    torch.manual_seed(0)
    pos = torch.rand(40, 3)
    batch = torch.arange(40) // 20
    edge_index = radius_graph(pos, r=0.5, batch=batch, loop=True, max_num_neighbors=64)

    assert torch.equal(batch[edge_index[0]], batch[edge_index[1]])
    distance = (pos[edge_index[0]] - pos[edge_index[1]]).norm(dim=1)
    expected = (torch.cdist(pos, pos) <= 0.5) & (batch[:, None] == batch[None, :])
    assert bool((distance <= 0.5).all())
    assert edge_index.size(1) == int(expected.sum())


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
@pytest.mark.parametrize("dtype", [pytest.param(torch.int32, id="int32"), pytest.param(torch.int64, id="int64")])
@pytest.mark.parametrize(
    "search",
    [
        pytest.param(lambda pos, batch: knn(pos, pos, 4, batch, batch), id="knn"),
        pytest.param(lambda pos, batch: knn_graph(pos, 4, batch), id="knn_graph"),
        pytest.param(lambda pos, batch: torch.stack(radius(pos, pos, 0.5, batch, batch)), id="radius"),
        pytest.param(lambda pos, batch: torch.stack(radius(pos, pos, 0.5, batch, batch, sort=True)), id="radius-sort"),
        pytest.param(lambda pos, batch: radius_graph(pos, 0.5, batch), id="radius_graph"),
        pytest.param(lambda pos, batch: fps(pos, batch, num_nodes=8, random_start=False), id="fps"),
    ],
)
def test_cluster_ops_take_the_columns_of_a_table(
    search: Callable[[Tensor, Tensor], Tensor], dtype: torch.dtype
) -> None:
    table = torch.rand(60, 7, generator=torch.Generator().manual_seed(0))
    indices = torch.stack([torch.arange(60) // 20, torch.arange(60), torch.arange(60)], dim=1).to(dtype)
    pos, batch = table[:, :3], indices[:, 0]
    assert torch.equal(search(pos, batch), search(pos.contiguous(), batch.long().contiguous()))


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
@pytest.mark.parametrize(
    ("scenes_x", "scenes_y"),
    [pytest.param([0, 1], [0], id="no-query-in-the-last"), pytest.param([0], [0, 1], id="no-source-in-the-last")],
)
def test_neighbor_search_with_a_sample_on_one_side_only(scenes_x: List[int], scenes_y: List[int]) -> None:
    pos = torch.rand(10, 3, generator=torch.Generator().manual_seed(0))
    x, batch_x = pos.repeat(len(scenes_x), 1), torch.tensor(scenes_x).repeat_interleave(10)
    y, batch_y = pos.repeat(len(scenes_y), 1), torch.tensor(scenes_y).repeat_interleave(10)

    assert _edge_set(knn(x, y, 3, batch_x, batch_y)) == _edge_set(knn(pos, pos, 3))
    for sort in (False, True):
        edges = torch.stack(radius(x, y, 0.5, batch_x, batch_y, sort=sort))
        assert _edge_set(edges) == _edge_set(torch.stack(radius(pos, pos, 0.5)))


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
@pytest.mark.parametrize("sort", [pytest.param(False, id="plain"), pytest.param(True, id="sort")])
def test_radius_drops_the_points_at_exactly_the_radius(sort: bool) -> None:
    pos = torch.cartesian_prod(torch.arange(3.0), torch.arange(3.0), torch.arange(3.0))
    row, col = radius(pos, pos, r=1.0, sort=sort)
    assert torch.equal(row, torch.arange(27)) and torch.equal(col, row)


@pytest.mark.parametrize(
    "search",
    [
        pytest.param(lambda x, y: knn(x, y, 2), id="knn"),
        pytest.param(lambda x, y: torch.stack(radius(x, y, 1.0)), id="radius"),
        pytest.param(lambda x, y: torch.stack(radius(x, y, 1.0, sort=True)), id="radius-sort"),
        pytest.param(lambda x, y: knn_graph(x[: len(y)], 2), id="knn_graph"),
        pytest.param(lambda x, y: radius_graph(x[: len(y)], 1.0), id="radius_graph"),
    ],
)
def test_neighbor_search_without_points_returns_no_edge(search: Callable[[Tensor, Tensor], Tensor]) -> None:
    pos, empty = torch.rand(5, 3), torch.zeros(0, 3)
    assert search(empty, pos).shape == search(pos, empty).shape == (2, 0)


def test_fps_without_points_raises() -> None:
    with pytest.raises(ValueError, match="at least one point"):
        fps(torch.zeros(0, 3), num_nodes=2)


@pytest.mark.parametrize(
    "search",
    [
        pytest.param(lambda pos, batch: knn(pos, pos, 4, batch, batch), id="knn"),
        pytest.param(lambda pos, batch: knn_graph(pos, 4, batch), id="knn_graph"),
        pytest.param(lambda pos, batch: radius(pos, pos, 0.5, batch, batch), id="radius"),
        pytest.param(lambda pos, batch: radius_graph(pos, 0.5, batch), id="radius_graph"),
    ],
)
def test_neighbor_search_batch_length_mismatch_raises(search: Callable[[Tensor, Tensor], Tensor]) -> None:
    with pytest.raises(ValueError, match="one index per point; got 9 indices for 6 points"):
        search(torch.rand(6, 3), torch.zeros(9, dtype=torch.long))


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
@pytest.mark.parametrize(
    "search,dtype",
    [
        pytest.param(lambda pos, batch: knn(pos, pos, 16, batch, batch), torch.bfloat16, id="knn-bfloat16"),
        pytest.param(lambda pos, batch: knn_graph(pos, 16, batch), torch.bfloat16, id="knn_graph-bfloat16"),
        pytest.param(
            lambda pos, batch: torch.stack(radius(pos, pos, 0.2, batch, batch, max_num_neighbors=512)),
            torch.bfloat16,
            id="radius-bfloat16",
        ),
        pytest.param(
            lambda pos, batch: fps(pos, batch, ratio=0.25, random_start=False), torch.bfloat16, id="fps-bfloat16"
        ),
        pytest.param(
            lambda pos, batch: fps(pos, batch, ratio=0.25, random_start=False), torch.float16, id="fps-float16"
        ),
    ],
)
def test_neighbor_search_takes_half_precision_positions(
    search: Callable[[Tensor, Tensor], Tensor], dtype: torch.dtype
) -> None:
    pos = torch.rand(4096, 3, generator=torch.Generator().manual_seed(0)).to("cuda", dtype)
    batch = torch.arange(4, device="cuda").repeat_interleave(1024)
    assert torch.equal(search(pos, batch), search(pos.float(), batch))


def test_cluster_ops_reject_padded_input() -> None:
    """A padded $(B, N, D)$ tensor must raise a packed-layout error, not fail deep inside the kernel."""
    padded = torch.randn(2, 8, 3)
    batch = torch.zeros(16, dtype=torch.long)
    with pytest.raises(ValueError, match="packed 2D tensor"):
        knn(padded, padded, k=2)
    with pytest.raises(ValueError, match="packed 2D tensor"):
        knn_graph(padded, k=2)
    with pytest.raises(ValueError, match="packed 2D tensor"):
        fps(padded, batch, num_nodes=4)
    with pytest.raises(ValueError, match="packed 2D tensor"):
        radius(padded, padded, r=1.0)


def test_fps_empty_sample_raises() -> None:
    """A `batch` whose id range skips a sample (e.g. 1-based ids, or a cloud emptied by a mask) must raise a
    contiguity error instead of failing deep inside the kernel."""
    pos = torch.randn(8, 3)
    with pytest.raises(ValueError, match="no points for sample 0"):
        fps(pos, torch.ones(8, dtype=torch.long), num_nodes=2)
    with pytest.raises(ValueError, match="no points for sample 1"):
        fps(pos, torch.tensor([0, 0, 0, 0, 2, 2, 2, 2]), ratio=0.5)


def test_fps_src_batch_length_mismatch_raises() -> None:
    """A `src` / `batch` length mismatch must raise a ValueError naming both lengths, on the `ratio` path
    too, instead of a bare AssertionError deep inside the kernel."""
    src = torch.randn(100, 3)
    batch = torch.zeros(90, dtype=torch.long)
    with pytest.raises(ValueError, match="one index per point; got 90 indices for 100 points"):
        fps(src, batch=batch, ratio=0.5)
    with pytest.raises(ValueError, match="one index per point; got 90 indices for 100 points"):
        fps(src, batch=batch, num_nodes=10)


def _edge_set(edge_index: Tensor) -> set:
    return set(map(tuple, edge_index.t().tolist()))


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_radius_returns_tuple_in_both_paths() -> None:
    torch.manual_seed(0)
    x = torch.randn(12, 3)
    batch = torch.repeat_interleave(torch.arange(2), 6)

    out_plain = radius(x, x, r=10.0, batch_x=batch, batch_y=batch, max_num_neighbors=4)
    out_sorted = radius(x, x, r=10.0, batch_x=batch, batch_y=batch, max_num_neighbors=4, sort=True)
    assert isinstance(out_plain, tuple) and len(out_plain) == 2
    assert isinstance(out_sorted, tuple) and len(out_sorted) == 2


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_radius_sort_cuda_matches_cpu_selection() -> None:
    """The CUDA kernel's first-found neighbors are the smallest source indices, so the sorted path can skip its sort."""
    torch.manual_seed(0)
    x = torch.rand(4000, 3)
    y = x[:256]
    batch_x = torch.cat([torch.zeros(2000), torch.ones(2000)]).long()
    batch_y = torch.cat([torch.zeros(128), torch.ones(128)]).long()
    row_cpu, col_cpu = radius(x, y, r=0.15, batch_x=batch_x, batch_y=batch_y, max_num_neighbors=8, sort=True)
    row_gpu, col_gpu = radius(
        x.cuda(), y.cuda(), r=0.15, batch_x=batch_x.cuda(), batch_y=batch_y.cuda(), max_num_neighbors=8, sort=True
    )
    assert (torch.bincount(row_cpu, minlength=256) == 8).any()
    key_cpu = torch.unique(row_cpu * 4000 + col_cpu)
    key_gpu = torch.unique(row_gpu.cpu() * 4000 + col_gpu.cpu())
    assert torch.equal(key_cpu, key_gpu)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_radius_sort_keeps_smallest_source_indices() -> None:
    # All 6 sources fall inside every ball; with k=3 and sort=True the 3 smallest
    # per-batch source indices are kept for every query.
    x = torch.zeros(6, 3)
    batch = torch.repeat_interleave(torch.arange(2), 3)
    row, col = radius(x, x, r=1.0, batch_x=batch, batch_y=batch, max_num_neighbors=3, sort=True)
    for q in range(6):
        picked = sorted(col[row == q].tolist())
        expected = [0, 1, 2] if q < 3 else [3, 4, 5]
        assert picked == expected


def test_dense_neighbors_grouped_edges() -> None:
    edge_index = torch.tensor([[3, 5, 0, 1, 2], [0, 0, 1, 1, 1]])
    table, slot = dense_neighbors(edge_index, num_sources=6, num_targets=3)
    assert table.tolist() == [[3, 5, 6], [0, 1, 2], [6, 6, 6]]
    assert slot.tolist() == [0, 1, 0, 1, 2]
    table, slot = dense_neighbors(edge_index, num_sources=6, num_targets=3, max_num_neighbors=4)
    assert table.shape == (3, 4) and slot.tolist() == [0, 1, 0, 1, 2]


def test_dense_neighbors_unsorted_edges_keep_edge_order_per_target() -> None:
    edge_index = torch.tensor([[0, 3, 1, 5, 2], [1, 0, 1, 0, 1]])
    table, slot = dense_neighbors(edge_index, num_sources=6, num_targets=2)
    assert table.tolist() == [[3, 5, 6], [0, 1, 2]]
    assert slot.tolist() == [0, 0, 1, 1, 2]
    values = torch.arange(5.0)
    filled = torch.zeros(2, 3).index_put_((edge_index[1], slot), values)
    assert filled.tolist() == [[1.0, 3.0, 0.0], [0.0, 2.0, 4.0]]


def test_gather_neighbors_pads_with_zeros() -> None:
    x = torch.arange(6, dtype=torch.float).view(3, 2)
    out = gather_neighbors(x, torch.tensor([[2, 3], [0, 1]]))
    assert out.tolist() == [[[4.0, 5.0], [0.0, 0.0]], [[0.0, 1.0], [2.0, 3.0]]]


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_knn_table_closest_first_within_each_sample() -> None:
    torch.manual_seed(0)
    pos = torch.randn(40, 3)
    batch = torch.arange(2).repeat_interleave(20)
    table = knn_table(pos, pos, 5, batch_x=batch, batch_y=batch)
    assert table.shape == (40, 5)
    assert torch.equal(table[:, 0], torch.arange(40))
    assert torch.equal(batch[table], batch.unsqueeze(1).expand(-1, 5))
    distances = (pos[table] - pos.unsqueeze(1)).norm(dim=-1)
    assert bool((distances[:, 1:] >= distances[:, :-1]).all())
    expected = torch.cdist(pos[:20], pos[:20]).topk(5, largest=False).values
    assert torch.allclose(distances[:20], expected, atol=1e-6)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_knn_table_sample_smaller_than_k_raises() -> None:
    pos = torch.randn(10, 3)
    batch = torch.tensor([0] * 7 + [1] * 3)
    with pytest.raises(ValueError, match="at least `k`"):
        knn_table(pos, pos, 4, batch_x=batch, batch_y=batch)


def _depth_first_regions(pos: Tensor, r: float, k: int, min_size: int) -> Tensor:
    """Region growing as a depth-first walk over the first `k` points within `r` of every point."""
    distances = torch.cdist(pos, pos)
    links = [torch.nonzero(distances[i] <= r).squeeze(1)[:k].tolist() for i in range(len(pos))]
    visited = [False] * len(pos)
    label = torch.full((len(pos),), -1, dtype=torch.long)
    count = 0
    for seed in range(len(pos)):
        if visited[seed]:
            continue
        stack, members = [seed], []
        visited[seed] = True
        while stack:
            i = stack.pop()
            members.append(i)
            for j in links[i]:
                if not visited[j]:
                    visited[j] = True
                    stack.append(j)
        if len(members) >= min_size:
            label[members] = count
            count += 1
    return label


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
@pytest.mark.parametrize("max_num_neighbors", [pytest.param(4, id="capped"), pytest.param(64, id="uncapped")])
def test_region_grow_matches_a_depth_first_walk(max_num_neighbors: int) -> None:
    """Capped links are directed, so a region is what a walk from its first point reaches."""
    pos = torch.rand(300, 3, generator=torch.Generator().manual_seed(0)) * 3
    expected = _depth_first_regions(pos, 0.3, max_num_neighbors, 4)
    out = region_grow(pos, 0.3, max_num_neighbors=max_num_neighbors, min_cluster_size=4)
    assert torch.equal(out, expected)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_region_grow_keeps_scenes_apart() -> None:
    pos = torch.tensor([[0.0, 0.0], [0.1, 0.0], [0.0, 0.0], [0.1, 0.0], [0.2, 0.0]])
    out = region_grow(pos, 0.15, torch.tensor([0, 0, 1, 1, 1]), min_cluster_size=3)
    assert out.tolist() == [-1, -1, 0, 0, 0]


def test_region_grow_empty() -> None:
    assert region_grow(torch.zeros(0, 3), 0.3).shape == (0,)


def test_mean_shift_separates_blobs_and_scenes() -> None:
    generator = torch.Generator().manual_seed(0)
    centres = torch.tensor([[0.0, 0.0], [5.0, 5.0], [0.0, 5.0]])
    x = centres.repeat_interleave(20, dim=0) + 0.1 * torch.randn(60, 2, generator=generator)
    batch = torch.tensor([0] * 40 + [1] * 20)
    out = mean_shift(x, 1.0, batch, bin_seeding=True)
    # two equally strong modes rank by their coordinates, the larger first
    assert out.tolist() == [1] * 20 + [0] * 20 + [2] * 20


def test_mean_shift_labels_no_cluster_without_a_reached_seed() -> None:
    """A cell centre can lie farther than the bandwidth from every point of its cell, where sklearn raises."""
    out = mean_shift(torch.full((2, 5), 0.49), 1.0, bin_seeding=True)
    assert out.tolist() == [-1, -1]


def test_mean_shift_matches_sklearn() -> None:
    sklearn_cluster = pytest.importorskip("sklearn.cluster")
    generator = torch.Generator().manual_seed(1)
    for bin_seeding in (False, True):
        centres = torch.randn(6, 5, generator=generator) * 2
        x = centres[torch.randint(0, 6, (400,), generator=generator)] + 0.25 * torch.randn(400, 5, generator=generator)
        expected = sklearn_cluster.MeanShift(bandwidth=0.6, bin_seeding=bin_seeding).fit(x.numpy()).labels_
        assert mean_shift(x, 0.6, bin_seeding=bin_seeding).tolist() == expected.tolist()


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_radius_knn_matches_brute_force_within_each_sample() -> None:
    torch.manual_seed(0)
    x, y = torch.rand(60, 3), torch.rand(40, 3)
    batch_x = torch.arange(2).repeat_interleave(30)
    batch_y = torch.arange(2).repeat_interleave(20)
    query, neighbor = radius_knn(x, y, r=0.3, k=4, batch_x=batch_x, batch_y=batch_y, batch_size=2)

    distances = torch.cdist(y, x)
    distances[batch_y.unsqueeze(1) != batch_x.unsqueeze(0)] = float("inf")
    nearest = distances.topk(4, dim=1, largest=False)
    expected = {(i, int(j)) for i in range(40) for d, j in zip(nearest.values[i], nearest.indices[i]) if d < 0.3}
    assert set(zip(query.tolist(), neighbor.tolist())) == expected
    assert 0 < len(expected) < 40 * 4


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_radius_knn_lists_the_neighbors_of_a_query_closest_first() -> None:
    torch.manual_seed(0)
    x = torch.rand(50, 3)
    query, neighbor = radius_knn(x, x, r=0.5, k=5)
    distances = (x[query] - x[neighbor]).norm(dim=1)
    same_query = query[1:] == query[:-1]
    assert bool((distances[1:] >= distances[:-1])[same_query].all())
    first = torch.cat([torch.tensor([True]), ~same_query])
    assert torch.equal(neighbor[first], torch.arange(50))


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_radius_knn_without_a_neighbor_in_the_ball_returns_no_edge() -> None:
    x = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    y = torch.tensor([[0.0, 0.1, 0.0], [5.0, 5.0, 5.0]])
    neighbors = radius_knn(x, y, r=0.5, k=2)
    assert neighbors.tolist() == [[0], [0]]


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_grid_cluster_groups_the_points_of_a_cell_within_each_sample() -> None:
    torch.manual_seed(0)
    pos = torch.rand(400, 3) * 2.0 - 1.0
    batch = torch.arange(2).repeat_interleave(200)
    cluster, index = grid_cluster(pos, 0.25, batch=batch, batch_size=2)

    cells = torch.floor(pos.double() / 0.25).long()
    keys = {tuple(key) for key in torch.cat([batch.unsqueeze(1), cells], dim=1).tolist()}
    assert cluster.shape == (400,) and index.shape == (len(keys),)
    assert int(cluster.max()) + 1 == len(keys)
    same_cluster = cluster.unsqueeze(1) == cluster.unsqueeze(0)
    same_cell = (cells.unsqueeze(1) == cells.unsqueeze(0)).all(dim=2) & (batch.unsqueeze(1) == batch.unsqueeze(0))
    assert torch.equal(same_cluster, same_cell)
    assert torch.equal(cluster[index], torch.arange(len(keys)))
    assert bool((batch[index][1:] >= batch[index][:-1]).all())


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_grid_cluster_counts_each_sample_from_its_own_corner() -> None:
    torch.manual_seed(0)
    pos = torch.rand(100, 3)
    shifted = torch.cat([pos, pos + torch.tensor([10.0, -20.0, 30.0])])
    batch = torch.arange(2).repeat_interleave(100)
    alone, _ = grid_cluster(pos, 0.5)
    cluster, _ = grid_cluster(shifted, 0.5, batch=batch)
    assert torch.equal(cluster[:100], alone)
    assert torch.equal(cluster[100:] - cluster[100:].min(), alone)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_grid_cluster_puts_boundary_coordinates_on_the_side_of_the_reference_arithmetic() -> None:
    torch.manual_seed(0)
    # Millimetre coordinates: many lie on a boundary of a 5 cm grid, where the rounding decides the cell.
    pos = torch.randint(-3000, 3000, (5000, 3)).float() / 1000.0
    cluster, _ = grid_cluster(pos, 0.05)

    size = torch.tensor(0.05)
    corner = torch.floor(pos.min(dim=0).values * (1.0 / size)) * size
    cells = torch.floor((pos - corner) / size).long()
    _, expected = torch.unique(cells, dim=0, return_inverse=True)
    same_cluster = cluster[:1000].unsqueeze(1) == cluster.unsqueeze(0)
    same_cell = expected[:1000].unsqueeze(1) == expected.unsqueeze(0)
    assert torch.equal(same_cluster, same_cell)
    assert int(cluster.max()) == int(expected.max())


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="the cells are compared between the CPU and CUDA")
def test_grid_cluster_gives_the_same_cells_on_cuda() -> None:
    torch.manual_seed(0)
    pos = torch.randint(-3000, 3000, (5000, 3)).float() / 1000.0
    batch = torch.arange(2).repeat_interleave(2500)
    cluster, _ = grid_cluster(pos, 0.05, batch=batch, batch_size=2)
    cluster_cuda, _ = grid_cluster(pos.cuda(), 0.05, batch=batch.cuda(), batch_size=2)
    assert torch.equal(cluster, cluster_cuda.cpu())
