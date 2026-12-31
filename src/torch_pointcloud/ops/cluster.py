"""Neighbor search and grouping: kNN, FPS, radius queries, local grids, decimation, and kNN interpolation."""

from typing import List, Literal, Optional, Tuple, Union, overload

import torch
import torch_geometric.nn.pool as pool
import torch_geometric.typing
from torch import Tensor
from torch_geometric.nn.pool.consecutive import consecutive_cluster
from torch_geometric.utils import scatter

from torch_pointcloud.utils.conversion import ensure_option
from torch_pointcloud.utils.types import OptTensor

# The torch-cluster kernel samples every cloud at its own ratio, the pyg-lib kernel takes one ratio for the batch.
FPS_TAKES_SAMPLE_RATIOS = not hasattr(torch_geometric.typing, "WITH_FPS")


# torch-geometric 2.8 takes int64 batches only and reads a strided tensor, such as a column of a table, as if it were
# contiguous: the two functions return the tensor its kernels need.
def _ensure_sorted_batch(batch: OptTensor, name: str, num_points: int) -> OptTensor:
    if batch is None:
        return None
    if batch.numel() != num_points:
        raise ValueError(
            f"`{name}` must hold one index per point; got {batch.numel()} indices for {num_points} points."
        )
    if batch.numel() > 1 and bool((batch[1:] < batch[:-1]).any()):
        raise ValueError(f"`{name}` must be sorted in non-decreasing order.")
    return batch.long().contiguous()


def _ensure_packed_2d(src: Tensor, name: str) -> Tensor:
    if src.dim() != 2:
        raise ValueError(
            f"`{name}` must be a packed 2D tensor of shape (N, D); got shape {tuple(src.shape)}. Point clouds "
            "are never padded to (B, N, D): concatenate the clouds along the first dimension and pass a "
            "`batch` index of shape (N,) instead."
        )
    # On CUDA, the kernels reject `bfloat16` or miss neighbors in it, and round the distances of `float16`.
    if src.dtype in (torch.float16, torch.bfloat16):
        src = src.float()
    return src.contiguous()


def _common_batch_size(batch_x: OptTensor, batch_y: OptTensor) -> Optional[int]:
    """The number of samples of two sorted batches, either of which may hold no point of the last ones."""
    if batch_x is None or batch_y is None:
        return None
    return int(torch.maximum(batch_x[-1], batch_y[-1])) + 1


def knn(
    x: Tensor,
    y: Tensor,
    k: int,
    batch_x: OptTensor = None,
    batch_y: OptTensor = None,
    cosine: bool = False,
    num_workers: int = 1,
    batch_size: Optional[int] = None,
) -> Tensor:
    r"""Find the $k$ nearest neighbors in $x$ for each point in $y$.

    A wrapper around `torch_geometric.nn.pool.knn` that checks its inputs.

    Important:
        If provided, the `batch_x` and `batch_y` tensors must be sorted in non-decreasing order; unsorted batches
        raise a `ValueError`.

    Note:
        When a point of $y$ coincides with a point of $x$ (e.g. `knn(pos, pos, k)`), the query point
        itself counts among the $k$ neighbors, matching `torch_geometric.nn.pool.knn`.

    Args:
        x: The source tensor to find the nearest neighbors of shape $(N, *)$.
        y: The target tensor to find the nearest neighbors of shape $(M, *)$.
        k: The number of nearest neighbors to find.
        batch_x: The batch tensor of the source tensor of shape $(N,)$.
        batch_y: The batch tensor of the target tensor of shape $(M,)$.
        cosine: Whether to use cosine distance.
        num_workers: The number of workers to use for the computation.
        batch_size: The batch size to use for the computation.

    Returns:
        The nearest neighbors of shape $(2, M \cdot k)$.
    """
    x, y = _ensure_packed_2d(x, "x"), _ensure_packed_2d(y, "y")
    batch_x = _ensure_sorted_batch(batch_x, "batch_x", x.size(0))
    batch_y = _ensure_sorted_batch(batch_y, "batch_y", y.size(0))
    if x.size(0) == 0 or y.size(0) == 0:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)

    if batch_size is None:
        batch_size = _common_batch_size(batch_x, batch_y)
    return pool.knn(
        x=x,
        y=y,
        k=k,
        batch_x=batch_x,
        batch_y=batch_y,
        cosine=cosine,
        num_workers=num_workers,
        batch_size=batch_size,
    )


def radius_knn(
    x: Tensor,
    y: Tensor,
    r: float,
    k: int,
    batch_x: OptTensor = None,
    batch_y: OptTensor = None,
    batch_size: Optional[int] = None,
) -> Tensor:
    r"""Find the neighbors in $x$ of each point in $y$ that are among its $k$ nearest and closer than $r$.

    `radius` keeps any `max_num_neighbors` points of a ball; this keeps the nearest ones.

    Important:
        If provided, the `batch_x` and `batch_y` tensors must be sorted in non-decreasing order; unsorted batches
        raise a `ValueError`.

    Args:
        x: The source tensor to find the neighbors in, of shape $(N, D)$.
        y: The query tensor of shape $(M, D)$.
        r: The radius of the ball around each query.
        k: The maximum number of neighbors of each query.
        batch_x: The batch tensor of the source tensor of shape $(N,)$.
        batch_y: The batch tensor of the query tensor of shape $(M,)$.
        batch_size: The number of samples in the batch.

    Returns:
        The neighbors of shape $(2, E)$ with $E \le M \cdot k$, laid out as `knn` returns them: the index of the
        query in $y$, then the index of its neighbor in $x$, closest first.

    Shape:
        - Input: $(N, D)$ sources and $(M, D)$ queries.
        - Output: $(2, E)$.

    Example:
        ```python
        import torch
        from torch_pointcloud.ops.cluster import radius_knn

        pos = torch.rand(200, 3)
        batch = torch.arange(2).repeat_interleave(100)
        query, neighbor = radius_knn(pos, pos, r=0.2, k=16, batch_x=batch, batch_y=batch)
        print(query.shape, neighbor.shape)
        ```
    """
    row, col = knn(x, y, k, batch_x=batch_x, batch_y=batch_y, batch_size=batch_size)
    within = torch.linalg.norm(y[row] - x[col], dim=-1) < r
    return torch.stack([row[within], col[within]], dim=0)


def knn_graph(
    x: Tensor,
    k: int,
    batch: OptTensor = None,
    loop: bool = False,
    flow: str = "source_to_target",
    cosine: bool = False,
    num_workers: int = 1,
    batch_size: Optional[int] = None,
) -> Tensor:
    r"""Compute the kNN graph of $x$.

    A wrapper around `torch_geometric.nn.pool.knn_graph` that checks its inputs.

    Important:
        If provided, the `batch` tensor must be sorted in non-decreasing order; an unsorted batch raises a
        `ValueError`.

    Args:
        x: The input tensor of shape $(N, *)$.
        k: The number of nearest neighbors to find. When `loop=False`, the
            self-edge is excluded from the result.
        batch: The batch tensor of shape $(N,)$.
        loop: Whether to include self-edges.
        flow: Either `"source_to_target"` (PyG default, `edge_index = (src, dst)`
            where `src` is the neighbor and `dst` is the central point) or `"target_to_source"`.
        cosine: Whether to use cosine distance.
        num_workers: The number of workers to use for the computation.
        batch_size: The batch size to use for the computation.

    Returns:
        Edge index of shape $(2, k \cdot N)$.
    """
    x = _ensure_packed_2d(x, "x")
    batch = _ensure_sorted_batch(batch, "batch", x.size(0))
    if x.size(0) == 0:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)

    return pool.knn_graph(
        x=x,
        k=k,
        batch=batch,
        loop=loop,
        flow=flow,
        cosine=cosine,
        num_workers=num_workers,
        batch_size=batch_size,
    )


def knn_table(x: Tensor, y: Tensor, k: int, batch_x: OptTensor = None, batch_y: OptTensor = None) -> Tensor:
    r"""The $k$ nearest neighbors in $x$ of every point of $y$ as a $(M, k)$ index table, closest first.

    Wraps `knn`. In `knn_table(pos, pos, k)`, every point heads its own row unless other points share its position:
    the order among equal distances is unspecified.

    Args:
        x: Source positions, shape $(N, d)$.
        y: Query positions, shape $(M, d)$.
        k: Number of neighbors; every sample of $x$ must hold at least $k$ points.
        batch_x: Batch index of $x$, shape $(N,)$, sorted.
        batch_y: Batch index of $y$, shape $(M,)$, sorted.

    Returns:
        The $(M, k)$ table of source indices, sorted by distance to the query.

    Shape:
        Input: $(N, d)$ and $(M, d)$
        Output: $(M, k)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.cluster import knn_table
        >>> pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        >>> knn_table(pos, pos, k=2).tolist()  # doctest: +SKIP
        [[0, 1], [1, 0], [2, 1]]

        ```
    """
    _, col = knn(x, y, k, batch_x=batch_x, batch_y=batch_y)
    if col.numel() != y.size(0) * k:
        raise ValueError(f"`knn_table` needs at least `k` ({k}) points in every sample of `x`.")

    table = col.view(-1, k)
    # Closest first within every row, whatever order the search returned them in.
    distances = ((x[table] - y.unsqueeze(1)) ** 2).sum(-1)
    return torch.gather(table, 1, distances.argsort(dim=1, stable=True))


def fps(
    src: Tensor,
    batch: Optional[Tensor] = None,
    ratio: Optional[Union[Tensor, float]] = None,
    num_nodes: Optional[Union[Tensor, float]] = None,
    random_start: bool = True,
    batch_size: Optional[int] = None,
    ptr: Optional[Union[Tensor, List[int]]] = None,
) -> Tensor:
    r"""A sampling algorithm from the paper :arxiv: [PointNet++: Deep Hierarchical Feature
    Learning on Point Sets in a Metric Space](https://arxiv.org/abs/1706.02413)
    by Qi et al., which iteratively samples the most distant point with regard
    to the rest points.

    This function wraps `torch_geometric.nn.pool.fps` and supports sampling a fixed number of nodes per sample
    with the `num_nodes` argument.

    Important:
        If provided, the `batch` tensor must be sorted in non-decreasing order; an unsorted batch raises a
        `ValueError`.

    Args:
        src: The source tensor to sample from of shape $(N, *)$.
        batch: The batch tensor to sample from of shape $(N,)$.
        ratio: The sampling ratio.
        num_nodes: The number of nodes to sample. When a sample holds fewer than `num_nodes` points, indices
            repeat (sampling with replacement, matching the reference CUDA FPS), so the output always holds
            `num_nodes` indices per sample and downstream shapes stay stable. With torch-geometric 2.8, whose kernel
            takes one ratio for the batch, a cloud much larger than the smallest one of its batch is slow to sample.
        random_start: Whether to start the sampling randomly.
        batch_size: The batch size.
        ptr: The pointer tensor to sample from.

    Returns:
        The sampled indices of shape $(M,)$.

    Examples:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.cluster import fps
        >>> src = torch.randn(100, 3)
        >>> batch = torch.cat([torch.zeros(50), torch.ones(50)]).long()
        >>> idx = fps(src, batch, num_nodes=10)  # doctest: +SKIP
        >>> print(idx.shape)  # doctest: +SKIP
        torch.Size([10])

        ```
    """
    if ratio is None and num_nodes is None:
        raise ValueError("Either `ratio` or `num_nodes` must be provided.")

    if ratio is not None and num_nodes is not None:
        raise ValueError("Only one of `ratio` or `num_nodes` can be provided.")

    src = _ensure_packed_2d(src, "src")
    batch = _ensure_sorted_batch(batch, "batch", src.size(0))
    if src.size(0) == 0:
        raise ValueError("`src` must hold at least one point to sample.")

    if batch is not None:
        sample_counts = batch.bincount()
        if bool((sample_counts == 0).any()):
            empty = int((sample_counts == 0).nonzero()[0].item())
            raise ValueError(
                f"`batch` has no points for sample {empty}: batch ids must be contiguous integers 0..B-1 with "
                "at least one point per sample."
            )

    if ptr is not None:
        ptr = torch.as_tensor(ptr, dtype=torch.long, device=src.device)
        if batch_size is None:
            batch_size = ptr.numel() - 1
        batch = torch.repeat_interleave(torch.arange(ptr.numel() - 1, device=src.device), ptr[1:] - ptr[:-1])

    if ratio is not None and not (isinstance(ratio, Tensor) and ratio.numel() > 1):
        return pool.fps(src, batch, ratio=float(ratio), random_start=random_start, batch_size=batch_size)

    if batch is not None:
        if batch_size is None:
            batch_size = int(batch.max()) + 1
        node_counts = batch.bincount(minlength=batch_size)
        ptr = torch.cat([torch.zeros(1, dtype=torch.long, device=src.device), node_counts.cumsum(0)])
    else:
        node_counts = torch.tensor([src.size(0)], device=src.device)
        batch_size = 1
        ptr = torch.tensor([0, src.size(0)], device=src.device)

    if isinstance(ratio, Tensor):
        req_nodes = (node_counts.to(ratio.dtype) * ratio.to(src.device)).ceil().long()
    elif isinstance(num_nodes, (int, float)):
        req_nodes = torch.full((batch_size,), int(num_nodes), dtype=torch.long, device=src.device)
    else:
        req_nodes = torch.as_tensor(num_nodes, dtype=torch.long, device=src.device)
        if req_nodes.ndim == 0:
            req_nodes = req_nodes.expand(batch_size)
        elif req_nodes.size(0) != batch_size:
            raise ValueError(f"Size of `num_nodes` ({req_nodes.size(0)}) must match batch size ({batch_size}).")

    # FPS is greedy: the first `req_nodes` indices of a sample are the ones an exact count returns.
    sample_ratio = req_nodes.double() / node_counts.clamp(min=1).double()
    if FPS_TAKES_SAMPLE_RATIOS:
        idx = pool.fps(src, batch, ratio=sample_ratio.float(), random_start=random_start, batch_size=batch_size)
    else:
        max_ratio = sample_ratio.max().item()
        idx = pool.fps(src, batch, ratio=max_ratio, random_start=random_start, batch_size=batch_size)

    sampled_batch = torch.searchsorted(ptr, idx, right=True) - 1
    sampled_counts = sampled_batch.bincount(minlength=batch_size)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long, device=src.device), sampled_counts.cumsum(0)])

    local_rank = torch.arange(idx.numel(), device=src.device) - offsets[sampled_batch]
    mask = local_rank < req_nodes[sampled_batch]
    return idx[mask]


def grid_cluster(
    pos: Tensor,
    size: float,
    batch: OptTensor = None,
    batch_size: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    r"""Group the points of each sample by cell of a grid of step `size`.

    The grid of a sample starts at its minimum corner rounded down to a multiple of `size`, and the cell of a point
    is its offset from that corner divided by `size`, as in the KPConv grid subsampling. A coordinate on a cell
    boundary falls on the same side on the CPU and on CUDA.

    Args:
        pos: The point coordinates of shape $(N, D)$.
        size: The step of the grid.
        batch: The batch tensor of shape $(N,)$.
        batch_size: The number of samples in the batch.

    Returns:
        The cell of every point of shape $(N,)$, numbered from $0$ in the order of the samples, and the index of one
        point of each cell of shape $(C,)$.

    Shape:
        - Input: $(N, D)$.
        - Output: $(N,)$ and $(C,)$, with $C$ the number of occupied cells.

    Example:
        ```python
        import torch
        from torch_geometric.utils import scatter
        from torch_pointcloud.ops.cluster import grid_cluster

        pos = torch.rand(1000, 3)
        batch = torch.arange(2).repeat_interleave(500)
        cluster, index = grid_cluster(pos, size=0.1, batch=batch)
        barycenters = scatter(pos, cluster, dim=0, reduce="mean")
        print(barycenters.shape, batch[index].shape)
        ```
    """
    if batch is None:
        batch = torch.zeros(pos.size(0), dtype=torch.long, device=pos.device)

    minimum = scatter(pos, batch, dim=0, dim_size=batch_size, reduce="min")
    corner = torch.floor(minimum * (1.0 / size)) * size
    cells = pool.voxel_grid(pos - corner[batch], size=size, batch=batch, start=0.0)
    return consecutive_cluster(cells)


def local_grid(src: Tensor, size: float, batch: Tensor | None = None) -> Tensor:
    r"""Applies local grid quantization to the source tensor as explained in the paper
    [TorchSparse++: Efficient Point Cloud Engine](https://openaccess.thecvf.com/content/CVPR2023W/WAD/papers/Tang_TorchSparse_Efficient_Point_Cloud_Engine_CVPRW_2023_paper.pdf)
    by Tang et al., which quantizes the source tensor to a local grid.

    Note:
        If a batch tensor is provided, the quantization is applied to each sample separately, so the grid of every
        sample starts at its own minimum cell.

    Args:
        src: The source tensor to quantize of shape $(N, *)$.
        size: The quantization size.
        batch: The associated batch tensor of shape $(N,)$.

    Returns:
        The quantized source tensor of shape $(N, *)$.

    Examples:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.cluster import local_grid
        >>> src = torch.randn(100, 3)
        >>> batch = torch.cat([torch.zeros(50), torch.ones(50)]).long()
        >>> src_grid = local_grid(src, size=1.0, batch=batch)  # doctest: +SKIP

        ```
    """

    src_quantized = torch.div(src, size, rounding_mode="floor").long()

    # If the batch is not provided we compute the global shift the source tensor to the origin (faster)
    # Otherwise we compute the local shifts for each graph contained in the batch (slower)
    if batch is None:
        src_min, _ = src_quantized.min(0)
    else:
        src_min = scatter(src_quantized, batch, dim=0, reduce="min")
        src_min = src_min[batch]

    return src_quantized - src_min


def radius(
    x: Tensor,
    y: Tensor,
    r: float,
    batch_x: OptTensor = None,
    batch_y: OptTensor = None,
    max_num_neighbors: int = 32,
    sort: bool = False,
) -> tuple[Tensor, Tensor]:
    r"""`torch_geometric.nn.pool.radius` wrapper with an optional sort-by-source-index tie-breaker.

    With `sort=False` (default) this just delegates to `torch_geometric.nn.pool.radius` and
    returns edges in kernel-traversal order. With `sort=True`, when more than
    `max_num_neighbors` source points lie inside a ball, the $k$ smallest source
    indices are kept (PointNet++'s reference `query_ball_point` behavior). Weights
    trained with this selection rule need `sort=True` to reproduce their accuracy.

    Important:
        If provided, the `batch_x` and `batch_y` tensors must be sorted in non-decreasing order
        (`torch_geometric.nn.pool.radius` requires it); unsorted batches raise a `ValueError`.

    Args:
        x: Source positions, shape $(N_x, d)$.
        y: Query positions, shape $(N_y, d)$.
        r: Ball radius. A point at exactly this distance is outside the ball.
        batch_x: Batch index for $x$, shape $(N_x,)$. `None` for a single batch.
        batch_y: Batch index for $y$, shape $(N_y,)$. `None` for a single batch.
        max_num_neighbors: Max neighbors $k$ kept per query.
        sort: Sort in-ball source indices ascending and keep the first $k$.

    Returns:
        `(row, col)` edges. `row` is the query index, `col` is the source index.
        Centroids with no in-ball neighbors emit zero edges; pooling leaves those
        rows at the reduction identity.
    """
    x, y = _ensure_packed_2d(x, "x"), _ensure_packed_2d(y, "y")
    batch_x = _ensure_sorted_batch(batch_x, "batch_x", x.size(0))
    batch_y = _ensure_sorted_batch(batch_y, "batch_y", y.size(0))
    if x.size(0) == 0 or y.size(0) == 0:
        empty = torch.empty(0, dtype=torch.long, device=x.device)
        return empty, empty

    # The CUDA kernel scans the sources of every query in index order and keeps the first `max_num_neighbors` it
    # finds, which is the sorted selection. The CPU kernel does not: the sort takes every point of the ball.
    sort = sort and not x.is_cuda
    row, col = pool.radius(
        x,
        y,
        r,
        batch_x,
        batch_y,
        max_num_neighbors=x.size(0) if sort else max_num_neighbors,
        batch_size=_common_batch_size(batch_x, batch_y),
    )
    if sort:
        order = (row * x.size(0) + col).argsort()
        row, col = row[order], col[order]
        rank = torch.arange(row.numel(), device=row.device) - torch.searchsorted(row, row)
        keep = rank < max_num_neighbors
        row, col = row[keep], col[keep]
    return row, col


def radius_graph(
    x: Tensor,
    r: float,
    batch: OptTensor = None,
    loop: bool = False,
    max_num_neighbors: int = 32,
    flow: str = "source_to_target",
) -> Tensor:
    r"""Compute the graph connecting every point of $x$ to the points within distance $r$.

    A wrapper around `torch_geometric.nn.pool.radius_graph` that checks its inputs.

    Important:
        If provided, the `batch` tensor must be sorted in non-decreasing order; an unsorted batch raises a
        `ValueError`.

    Args:
        x: The input tensor of shape $(N, D)$.
        r: The radius of the ball query.
        batch: The batch tensor of shape $(N,)$.
        loop: Whether to include self-edges.
        max_num_neighbors: The maximum number of neighbors kept for each point.
        flow: Either `"source_to_target"` (`edge_index = (src, dst)` where `src` is the neighbor and `dst` is the
            central point) or `"target_to_source"`.

    Returns:
        Edge index of shape $(2, E)$.
    """
    x = _ensure_packed_2d(x, "x")
    batch = _ensure_sorted_batch(batch, "batch", x.size(0))
    if x.size(0) == 0:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)

    return pool.radius_graph(x, r, batch, loop=loop, max_num_neighbors=max_num_neighbors, flow=flow)


@overload
def group(
    pos: Tensor,
    batch: Tensor,
    num_groups: int,
    group_size: int,
    random_start: bool = ...,
    *,
    return_indices: Literal[False] = ...,
) -> Tuple[Tensor, Tensor]: ...


@overload
def group(
    pos: Tensor,
    batch: Tensor,
    num_groups: int,
    group_size: int,
    random_start: bool = ...,
    *,
    return_indices: Literal[True],
) -> Tuple[Tensor, Tensor, Tensor]: ...


def group(
    pos: Tensor,
    batch: Tensor,
    num_groups: int,
    group_size: int,
    random_start: bool = False,
    *,
    return_indices: bool = False,
) -> Union[Tuple[Tensor, Tensor], Tuple[Tensor, Tensor, Tensor]]:
    r"""Partition a packed point cloud into local groups with FPS centers and a $k$-NN neighborhood.

    Farthest point sampling selects `num_groups` centers per sample, then $k$-NN gathers the
    `group_size` nearest neighbors of each center, and each neighborhood is recentered on its center.
    Because `num_groups` is fixed per sample, the packed result densifies to a regular $(B, G, k, 3)$
    batch without padding.

    Args:
        pos: Packed point coordinates of shape $(N, 3)$.
        batch: Per-point batch index of shape $(N,)$.
        num_groups: Number of groups (FPS centers) $G$ per sample.
        group_size: Number of neighbors $k$ per group.
        random_start: Whether to start farthest point sampling from a random point.
        return_indices: If `True`, also return the flat neighbor index into the packed input.

    Returns:
        `(neighborhood, center)`, or `(neighborhood, center, idx)` when `return_indices` is `True`.
        `neighborhood` has shape $(B, G, k, 3)$ recentered on each center, `center` has shape
        $(B, G, 3)$, and `idx` has shape $(B \cdot G \cdot k,)$ indexing the packed input.

    Shape:
        - Input: $(N, 3)$ and $(N,)$.
        - Output: $(B, G, k, 3)$ and $(B, G, 3)$ (plus $(B \cdot G \cdot k,)$ when `return_indices`).

    Example:
        ```python
        import torch
        from torch_pointcloud.ops.cluster import group

        pos = torch.randn(2048, 3)
        batch = torch.cat([torch.zeros(1024), torch.ones(1024)]).long()
        neighborhood, center = group(pos, batch, num_groups=64, group_size=32)
        print(neighborhood.shape, center.shape)
        ```
    """
    batch_size = int(batch.max().item()) + 1
    # Fewer points than `num_groups` is fine (fps repeats indices), but knn cannot return more
    # neighbors than a sample has points, which would break the dense (B, G, k, 3) reshape.
    min_points = int(batch.bincount(minlength=batch_size).min())
    if min_points < group_size:
        raise ValueError(
            f"`group` requires at least `group_size` ({group_size}) points per sample to gather `num_groups` "
            f"({num_groups}) full k-NN neighborhoods, but the smallest sample has {min_points} points."
        )

    idx_center = fps(pos, batch, num_nodes=num_groups, random_start=random_start)
    center = pos[idx_center]
    batch_center = batch[idx_center]

    col = knn_table(pos, center, group_size, batch_x=batch, batch_y=batch_center).reshape(-1)

    neighborhood = pos[col].view(batch_size, num_groups, group_size, 3)
    center = center.view(batch_size, num_groups, 3)
    neighborhood = neighborhood - center.unsqueeze(2)

    if return_indices:
        return neighborhood, center, col.view(batch_size * num_groups, group_size).reshape(-1)
    return neighborhood, center


def knn_interpolate(
    x: Tensor,
    pos_x: Tensor,
    pos_y: Tensor,
    batch_x: OptTensor = None,
    batch_y: OptTensor = None,
    k: int = 3,
    num_workers: int = 1,
    weighting: Literal["squared", "inverse"] = "squared",
    eps: float = 1e-16,
) -> Tensor:
    r"""k-NN interpolation with inverse-distance weighting.

    From :arxiv: [PointNet++: Deep Hierarchical Feature Learning on Point Sets in a
    Metric Space](https://arxiv.org/abs/1706.02413).

    For each point $y$ with position $\mathbf{p}(y)$, its
    interpolated features $\mathbf{f}(y)$ are given by

    $$
        \mathbf{f}(y) = \frac{\sum_{i=1}^k w(x_i) \mathbf{f}(x_i)}{\sum_{i=1}^k
        w(x_i)}
    $$

    where $\{ x_1, \ldots, x_k \}$ are the $k$ nearest points to $y$ and
    the weights $w(x_i)$ depend on the chosen `weighting` scheme:

    - `"squared"` (default, `torch_geometric` convention):
      $w(x_i) = 1 / d(\mathbf{p}(y), \mathbf{p}(x_i))^2$
    - `"inverse"` (PointNet++ `three_interpolation` convention):
      $w(x_i) = 1 / d(\mathbf{p}(y), \mathbf{p}(x_i))$

    Important:
        If provided, the `batch_x` and `batch_y` tensors must be sorted in non-decreasing order; unsorted batches
        raise a `ValueError`.

    Note:
        Adapted from the `torch_geometric` package.

    Args:
        x: Node feature matrix $\mathbf{X} \in \mathbb{R}^{N \times F}$.
        pos_x: Node position matrix $\in \mathbb{R}^{N \times d}$.
        pos_y: Upsampled node position matrix $\in \mathbb{R}^{M \times d}$.
        batch_x: Batch vector $\mathbf{b_x} \in \{ 0, \ldots, B-1 \}^N$,
            assigning each node from $\mathbf{X}$ to a specific example.
        batch_y: Batch vector $\mathbf{b_y} \in \{ 0, \ldots, B-1 \}^M$,
            assigning each node from $\mathbf{Y}$ to a specific example.
        k: Number of neighbors.
        num_workers: Number of workers for computation. Has no effect when
            `batch_x` or `batch_y` is not `None`, or the input lies on GPU.
        weighting: Weighting scheme for neighbors. `"squared"` for $1/d^2$
            weights (`torch_geometric` default) or `"inverse"` for $1/d$
            weights (PointNet++ convention).
        eps: Small value to avoid division by zero.

    Returns:
        Interpolated features $\in \mathbb{R}^{M \times F}$.
    """
    weighting = ensure_option(weighting, ("squared", "inverse"), name="weighting")

    with torch.no_grad():
        assign_index = knn(pos_x, pos_y, k, batch_x=batch_x, batch_y=batch_y, num_workers=num_workers)
        y_idx, x_idx = assign_index[0], assign_index[1]
        diff = pos_x[x_idx] - pos_y[y_idx]
        squared_distance = (diff * diff).sum(dim=-1, keepdim=True)

        # `eps` underflows to zero in half precision
        if squared_distance.dtype in (torch.float16, torch.bfloat16):
            squared_distance = squared_distance.float()

        if weighting == "squared":
            weights = 1.0 / (squared_distance + eps)
        else:
            dist = squared_distance.sqrt()
            weights = 1.0 / (dist + eps)

    y = scatter(x[x_idx] * weights, y_idx, dim=0, dim_size=pos_y.size(0), reduce="sum")
    y = y / scatter(weights, y_idx, dim=0, dim_size=pos_y.size(0), reduce="sum")
    return y.to(x.dtype)


@torch.no_grad()
def dense_neighbors(
    edge_index: Tensor,
    num_sources: int,
    num_targets: int,
    max_num_neighbors: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    r"""Pad a `[source, target]` edge list into a dense $(N_t, k)$ neighbor table.

    $k$ is the largest target degree unless `max_num_neighbors` is given (the cap of the search that produced the
    edges, which skips the device read). Rows are filled in edge order and padded with the shadow index
    `num_sources`, so `gather_neighbors` needs no mask. The second output is the slot of every edge in its target's
    row, so per-edge values scatter into the table as `values_table[target, slot] = values`. Edges grouped by target,
    which `knn` and `radius` return, are consumed as they are; any other order is sorted first.

    Args:
        edge_index: Edges as `[source, target]`, shape $(2, E)$.
        num_sources: Number of source points $N_s$, the shadow index of the padding.
        num_targets: Number of target points $N_t$.
        max_num_neighbors: Row width $k$; must be at least the largest target degree.

    Returns:
        The $(N_t, k)$ table of source indices and the $(E,)$ slot of every edge.

    Shape:
        Input: $(2, E)$
        Output: $(N_t, k)$ and $(E,)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.cluster import dense_neighbors
        >>> edge_index = torch.tensor([[3, 5, 0, 1, 2], [0, 0, 1, 1, 1]])
        >>> table, slot = dense_neighbors(edge_index, num_sources=6, num_targets=2)
        >>> table.tolist(), slot.tolist()
        ([[3, 5, 6], [0, 1, 2]], [0, 1, 0, 1, 2])

        ```
    """
    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError(f"`edge_index` must have shape (2, E), got {tuple(edge_index.shape)}.")

    source, target = edge_index
    counts = torch.bincount(target, minlength=num_targets)
    k = int(counts.max()) if max_num_neighbors is None and counts.numel() else (max_num_neighbors or 0)

    grouped = target.numel() < 2 or bool((target[1:] >= target[:-1]).all())
    order = None
    if not grouped:
        order = torch.argsort(target, stable=True)
        source, target = source[order], target[order]

    ptr = torch.cumsum(counts, dim=0) - counts
    slot = torch.arange(target.numel(), device=target.device) - ptr[target]
    table = torch.full((num_targets, k), num_sources, dtype=torch.long, device=target.device)
    table[target, slot] = source
    if order is not None:
        slot = torch.empty_like(slot).scatter_(0, order, slot)
    return table, slot


def gather_neighbors(x: Tensor, table: Tensor) -> Tensor:
    r"""Gather source features along a `dense_neighbors` table, zero where the table is padded.

    Args:
        x: Source features, shape $(N_s, C)$.
        table: Neighbor table, shape $(N_t, k)$, padded with the shadow index $N_s$.

    Returns:
        The neighbor features, shape $(N_t, k, C)$.

    Shape:
        Input: $(N_s, C)$ and $(N_t, k)$
        Output: $(N_t, k, C)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.cluster import gather_neighbors
        >>> x = torch.arange(6, dtype=torch.float).view(3, 2)
        >>> gather_neighbors(x, torch.tensor([[2, 3], [0, 1]])).tolist()
        [[[4.0, 5.0], [0.0, 0.0]], [[0.0, 1.0], [2.0, 3.0]]]

        ```
    """
    # `index_select` rather than `x[table]`: the backward of advanced indexing sorts the indices and walks every run
    # of duplicates serially, and the padding slots are one such run; the `index_add_` backward of `index_select`
    # accumulates atomically instead.
    padded = torch.cat([x, x.new_zeros(1, x.size(1))], dim=0)
    return padded.index_select(0, table.reshape(-1)).view(table.size(0), table.size(1), x.size(1))


# inspired by: https://github.com/torch-points3d/torch-points-kernels/blob/v0.7.0/torch_points_kernels/cluster.py#L48
@torch.no_grad()
def region_grow(
    pos: Tensor,
    r: float,
    batch: OptTensor = None,
    *,
    max_num_neighbors: int = 32,
    min_cluster_size: int = 1,
) -> Tensor:
    r"""Cluster points by growing regions from seeds taken in index order.

    Every point links to the first `max_num_neighbors` points of its scene, in index order, that lie closer than `r`
    to it. A region grows from every point not yet assigned, in index order, by following the links of its members, so
    a point joins the region of the smallest-index point from which a chain of links reaches it. The links are
    directed: a point whose ball holds more than `max_num_neighbors` points links to some of its neighbors only.
    Regions with fewer than `min_cluster_size` points are dropped.

    Important:
        If provided, the `batch` tensor must be sorted in non-decreasing order.

    Args:
        pos: Point positions, shape $(N, D)$.
        r: Link radius.
        batch: Scene index of every point, shape $(N,)$. `None` treats the points as one scene.
        max_num_neighbors: Number of links $k$ of a point.
        min_cluster_size: Smallest region kept.

    Returns:
        The region of every point, shape $(N,)$ long: regions are numbered consecutively in the order of their first
        point, $-1$ marks the points of dropped regions.

    Shape:
        - pos: $(N, D)$
        - batch: $(N,)$
        - output: $(N,)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.cluster import region_grow
        >>> pos = torch.tensor([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [5.0, 0.0], [9.0, 0.0], [9.5, 0.0]])
        >>> region_grow(pos, 0.6, min_cluster_size=2).tolist()  # doctest: +SKIP
        [0, 0, 0, -1, 1, 1]

        ```
    """
    pos = _ensure_packed_2d(pos, "pos")
    num_points = pos.size(0)
    if num_points == 0:
        return torch.empty(0, dtype=torch.long, device=pos.device)

    query, neighbor = radius(pos, pos, r, batch, batch, max_num_neighbors=max_num_neighbors, sort=True)
    # Every point takes the smallest index that reaches it: the labels flow along the links until they settle, and
    # each step also jumps to the label of the label, a point reaching the current one.
    label = torch.arange(num_points, device=pos.device)
    while True:
        update = label.scatter_reduce(0, neighbor, label[query], reduce="amin")
        update = torch.minimum(update, update[update])
        if torch.equal(update, label):
            break
        label = update

    _, inverse, counts = torch.unique(label, return_inverse=True, return_counts=True)
    kept = counts >= min_cluster_size
    index = torch.cumsum(kept, dim=0) - 1
    return torch.where(kept[inverse], index[inverse], -1)


def _pairwise_distances(x: Tensor, y: Tensor) -> Tensor:
    """Euclidean distances $(N, M)$ without the matrix-product shortcut of `torch.cdist`, which rounds them."""
    return torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")


def _mean_shift_scene(x: Tensor, bandwidth: float, bin_seeding: bool, min_bin_freq: int, max_iter: int) -> Tensor:
    """Mean shift of one scene's points $(N, D)$; see `mean_shift`. Returns the mode of every point, $-1$ if none."""
    seeds = x
    if bin_seeding:
        bins, counts = torch.unique(torch.round(x / bandwidth), dim=0, return_counts=True)
        bins = bins[counts >= min_bin_freq]
        if bins.size(0) != x.size(0):
            seeds = bins * bandwidth

    # Distances in float64 and centres in the dtype of the points, as sklearn's tree query over float32 points.
    points = x.double()
    centres = seeds.clone()
    strength = torch.zeros(seeds.size(0), dtype=torch.long, device=x.device)
    active = torch.arange(seeds.size(0), device=x.device)
    for _ in range(max_iter + 1):
        within = _pairwise_distances(centres[active].double(), points) <= bandwidth
        count = within.sum(dim=1)
        shifted = (within.double() @ points / count.clamp(min=1).unsqueeze(1)).to(x.dtype)
        moved = torch.linalg.vector_norm(shifted - centres[active], dim=1)
        centres[active], strength[active] = shifted, count
        active = active[(count > 0) & (moved > 1e-3 * bandwidth)]
        if active.numel() == 0:
            break

    found = strength > 0
    if not bool(found.any()):
        return torch.full((x.size(0),), -1, dtype=torch.long, device=x.device)

    # The distinct centres, strongest first, ties by the larger coordinates: each keeps the weaker ones within the
    # bandwidth out.
    ranked = torch.unique(torch.cat([strength[found].double().unsqueeze(1), centres[found]], dim=1), dim=0).flip(0)
    modes = ranked[:, 1:]
    near = (_pairwise_distances(modes, modes) <= bandwidth).cpu()
    kept = torch.ones(modes.size(0), dtype=torch.bool)
    for i in range(modes.size(0)):
        if kept[i]:
            kept[near[i]] = False
            kept[i] = True
    return _pairwise_distances(points, modes[kept.to(x.device)]).argmin(dim=1)


# inspired by: https://github.com/scikit-learn/scikit-learn/blob/1.2.2/sklearn/cluster/_mean_shift.py#L263
@torch.no_grad()
def mean_shift(
    x: Tensor,
    bandwidth: float,
    batch: OptTensor = None,
    *,
    bin_seeding: bool = False,
    min_bin_freq: int = 1,
    max_iter: int = 300,
) -> Tensor:
    r"""Cluster points by mean shift with a flat kernel, scene by scene.

    The algorithm of `sklearn.cluster.MeanShift`: every seed moves to the mean of the points within `bandwidth` of
    it until it moves by at most $10^{-3} \cdot \text{bandwidth}$ (or for `max_iter` steps). The seeds are the points
    themselves, or with `bin_seeding` the centres of the occupied cells of a grid of side `bandwidth` holding at least
    `min_bin_freq` points (the points again when every point has its own cell). The converged seeds are ranked by the
    number of points they reached, and each keeps the weaker ones within `bandwidth` out; every point then joins its
    nearest remaining mode.

    Distances are computed in float64, as sklearn's tree queries do. A scene where no seed reaches a point has no
    cluster. Every step holds the distances from the moving seeds to the points of their scene: about $9 S N$ bytes
    for $S$ seeds over $N$ points, $9 N^2$ when every point seeds (1.3 GB at $N = 12\,000$). Pass `bin_seeding`
    on larger scenes.

    Args:
        x: Point features to cluster, shape $(N, D)$.
        bandwidth: Radius of the flat kernel.
        batch: Scene index of every point, shape $(N,)$. `None` treats the points as one scene.
        bin_seeding: Seed from the occupied grid cells instead of every point.
        min_bin_freq: Fewest points of a cell that seeds.
        max_iter: Largest number of steps of a seed.

    Returns:
        The cluster of every point, shape $(N,)$ long: clusters are numbered consecutively scene by scene, strongest
        mode first, $-1$ marks the points of a scene without cluster.

    Shape:
        - x: $(N, D)$
        - batch: $(N,)$
        - output: $(N,)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.cluster import mean_shift
        >>> x = torch.tensor([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [3.0, 3.0], [3.1, 3.0]])
        >>> mean_shift(x, bandwidth=0.5).tolist()
        [0, 0, 0, 1, 1]

        ```
    """
    x = _ensure_packed_2d(x, "x")
    batch = _ensure_sorted_batch(batch, "batch", x.size(0))
    if batch is None:
        batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

    labels = torch.full((x.size(0),), -1, dtype=torch.long, device=x.device)
    sizes = torch.bincount(batch).tolist() if batch.numel() else []
    offset, start = 0, 0
    for size in sizes:
        if size:
            label = _mean_shift_scene(x[start : start + size], bandwidth, bin_seeding, min_bin_freq, max_iter)
            # Modes no point is nearest to leave gaps in the numbering; close them.
            clustered = label >= 0
            _, label[clustered] = torch.unique(label[clustered], return_inverse=True)
            labels[start : start + size] = torch.where(clustered, label + offset, -1)
            offset += int(label.max()) + 1 if bool(clustered.any()) else 0
        start += size
    return labels
