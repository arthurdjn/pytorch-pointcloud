"""Grid cells, dense and sparse voxelization, FNV voxel hashing, coordinate lookup, the first point and the majority
label per voxel, voxel patches and devoxelization."""

import functools
from typing import TYPE_CHECKING, Literal, Optional, Sequence, Tuple, Union, overload

import torch
from torch import IntTensor, Tensor
from torch_geometric.nn.pool import voxel_grid
from torch_geometric.nn.pool.consecutive import consecutive_cluster
from torch_geometric.utils import scatter

from torch_pointcloud.utils.conversion import convert_to_spconv_tensor
from torch_pointcloud.utils.imports import _SPCONV_GITHUB_URL, optional_import

if TYPE_CHECKING:
    from spconv.pytorch import SparseConvTensor
    from spconv.pytorch.utils import PointToVoxel
else:
    PointToVoxel, _ = optional_import("spconv.pytorch.utils", "PointToVoxel", url=_SPCONV_GITHUB_URL)


def dense_voxelize(x: Tensor, pos: Tensor, batch: Tensor, resolution: int, reduce: str = "mean") -> Tensor:
    r"""Pool packed point features into a dense voxel grid, one grid per point cloud.

    Args:
        x: Packed point features $(N, C)$.
        pos: Packed grid coordinates $(N, 3)$, clamped to $[0, \text{resolution} - 1)$.
        batch: Per-point batch index $(N,)$.
        resolution: Number of voxels $R$ per axis.
        reduce: Scatter reduction applied to the points of a voxel (e.g. `mean`, `max`).

    Returns:
        The voxel grid $(B, C, R, R, R)$, zero where a voxel holds no point.
    """
    R = resolution
    if pos.shape[1] != 3:
        raise ValueError(f"Position tensor must be 3D, but got a {pos.shape[1]}-D tensor.")

    _, C = x.shape
    B = batch.max().item() + 1

    # Ensure coordinates are integers and within bounds
    pos_grid = pos.long().clamp(0, R - 1)

    # Create unique voxel indices for clustering
    # Each voxel gets a unique ID based on (batch, x, y, z)
    linear_voxel_idx = pos_grid[:, 2] * (R * R) + pos_grid[:, 1] * R + pos_grid[:, 0]  # z*R² + y*R + x
    batch_offset = batch * (R * R * R)
    voxel_idx = linear_voxel_idx + batch_offset
    # Use scatter to pool features
    max_voxel_idx = B * R * R * R
    x_pooled = scatter(x, voxel_idx, dim=0, reduce=reduce, dim_size=max_voxel_idx)
    x_pooled = x_pooled.view(B, R, R, R, C)  # (B, z, y, x, C)
    return x_pooled.permute(0, 4, 3, 2, 1)  # (B, C, x, y, z)


# Adapted from: https://github.com/mit-han-lab/pvcnn/blob/master/modules/functional/src/interpolate/trilinear_devox.cu
def trilinear_dense_devoxelize(x_voxel: Tensor, pos: Tensor, batch: Tensor, resolution: int) -> Tensor:
    r"""Interpolate a dense voxel grid back to packed point features, trilinearly.

    Args:
        x_voxel: Voxel grid $(B, C, R, R, R)$.
        pos: Packed grid coordinates $(N, 3)$, clamped to $[0, \text{resolution} - 1)$.
        batch: Per-point batch index $(N,)$.
        resolution: Number of voxels $R$ per axis. Must match the grid.

    Returns:
        The interpolated point features $(N, C)$.
    """
    device = pos.device
    N, _ = pos.shape
    B, C, R, R1, R2 = x_voxel.shape

    if resolution != R or resolution != R1 or resolution != R2:
        raise ValueError(
            f"Resolution {resolution} must be equal to the voxel grid resolution. "
            f"Got ({R}, {R1}, {R2}) but expected ({resolution}, {resolution}, {resolution})."
        )
    if pos.shape[1] != 3:
        raise ValueError(f"Position tensor must be 3D, but got a {pos.shape[1]}-D tensor.")

    # Ensure coordinates are within bounds [0, R-1]
    pos_clamped = pos.clamp(0, R - 1)

    # Compute floor coordinates and fractional parts
    pos_floor = torch.floor(pos_clamped)
    pos_frac = pos_clamped - pos_floor

    # Convert to integer coordinates
    pos_lo = pos_floor.long()  # (N, 3)
    pos_hi = torch.minimum(pos_lo + 1, torch.tensor(R - 1, device=device))  # (N, 3)

    # Compute interpolation weights for each dimension
    d_0 = pos_frac  # (N, 3) - distance from lower corner
    d_1 = 1.0 - d_0  # (N, 3) - distance from upper corner

    # Create corner offsets representing all binary combinations
    corner_offsets = torch.tensor(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
            [1, 0, 0],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
        ],
        device=device,
    )  # (8, 3)

    corner_offsets = corner_offsets.unsqueeze(0).expand(N, -1, -1)  # (N, 8, 3)
    pos_lo_expanded = pos_lo.unsqueeze(1).expand(-1, 8, -1)  # (N, 8, 3)
    pos_hi_expanded = pos_hi.unsqueeze(1).expand(-1, 8, -1)  # (N, 8, 3)
    corners = torch.where(corner_offsets == 0, pos_lo_expanded, pos_hi_expanded)  # (N, 8, 3)

    # Compute weights for each corner
    d_0_expanded = d_0.unsqueeze(1).expand(-1, 8, -1)  # (N, 8, 3)
    d_1_expanded = d_1.unsqueeze(1).expand(-1, 8, -1)  # (N, 8, 3)
    weights_3d = torch.where(corner_offsets == 0, d_1_expanded, d_0_expanded)  # (N, 8, 3)

    # Compute trilinear weights (product across 3 dimensions)
    weights = weights_3d.prod(dim=2)  # (N, 8)

    batch_expanded = batch.unsqueeze(1).expand(-1, 8)  # (N, 8)
    linear_indices = corners[:, :, 2] * (R * R) + corners[:, :, 1] * R + corners[:, :, 0]  # (N, 8)
    global_indices = linear_indices + batch_expanded * (R * R * R)  # (N, 8)

    x_voxel_reordered = x_voxel.permute(0, 4, 3, 2, 1)  # (B, C, x, y, z) -> (B, z, y, x, C)
    x_voxel_flat = x_voxel_reordered.reshape(B * R * R * R, C)  # (B*R*R*R, C)

    # Gather features for all corners
    gathered_features = x_voxel_flat[global_indices.view(-1)]  # (N*8, C)
    gathered_features = gathered_features.view(N, 8, C)

    # Apply trilinear interpolation: weighted sum over 8 neighbors
    weights_expanded = weights.unsqueeze(2)  # (N, 8, 1)
    x_out = (gathered_features * weights_expanded).sum(dim=1)  # (N, C)

    return x_out


def lookup_coordinates(coordinates: Tensor, query: Tensor) -> Tensor:
    r"""Row of `coordinates` equal to each row of `query`, or $-1$ where there is none.

    Rows are integer coordinates of any width, e.g. the `[batch, x, y, z]` indices of a sparse voxel tensor. Both
    sets are ranked on one mixed-radix key, so a lookup is a sort and a binary search, without host synchronization.

    Args:
        coordinates: Integer coordinates with unique rows, $(N, D)$.
        query: Integer coordinates to look up, $(Q, D)$.

    Returns:
        The row of `coordinates` matching each query row, $-1$ when absent, as a long tensor $(Q,)$.

    Shape:
        - coordinates: $(N, D)$
        - query: $(Q, D)$
        - output: $(Q,)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.voxelization import lookup_coordinates
        >>> coordinates = torch.tensor([[0, 1, 2], [0, 0, 0], [1, 1, 2]])
        >>> lookup_coordinates(coordinates, torch.tensor([[1, 1, 2], [0, 5, 5], [0, 0, 0]]))
        tensor([ 2, -1,  1])

        ```
    """
    if coordinates.shape[1] != query.shape[1]:
        raise ValueError(
            f"query and coordinates must have the same width, got {query.shape[1]} and {coordinates.shape[1]}."
        )

    if query.shape[0] == 0 or coordinates.shape[0] == 0:
        return torch.full((query.shape[0],), -1, dtype=torch.long, device=query.device)

    query, coordinates = query.long(), coordinates.long()
    low = torch.minimum(query.min(0).values, coordinates.min(0).values)
    extent = torch.maximum(query.max(0).values, coordinates.max(0).values) - low + 1
    radix = torch.cat([extent.flip(0).cumprod(0).flip(0)[1:], extent.new_ones(1)])
    query_key = ((query - low) * radix).sum(1)
    key = ((coordinates - low) * radix).sum(1)

    sorted_key, order = key.sort()
    position = torch.searchsorted(sorted_key, query_key).clamp(max=key.numel() - 1)
    found = sorted_key[position] == query_key
    return torch.where(found, order[position], torch.full_like(position, -1))


def trilinear_sparse_devoxelize(
    x_voxel: Tensor,
    pos_voxel: Tensor,
    batch_voxel: Tensor,
    pos: Tensor,
    batch: Tensor,
    *,
    normalize: bool = False,
    eps: float = 1e-8,
) -> Tensor:
    r"""Interpolate sparse voxel features at continuous grid positions, trilinearly.

    A position $p$ reads the $8$ voxels around it, $\lfloor p \rfloor + \{0, 1\}^3$, each weighted by
    $\prod_d (1 - |p_d - c_d|)$. A voxel absent from `pos_voxel` contributes nothing. Without `normalize` the weights
    of the others are kept as they are; with it they are divided by their sum, so the result is a weighted mean of the
    occupied corners. Either way a position on a voxel reads that voxel and a position with no occupied corner reads
    zeros. To read a grid of stride $s$ at full-resolution coordinates, pass $p / s$.

    Args:
        x_voxel: Voxel features $(V, C)$.
        pos_voxel: Integer voxel coordinates $(V, 3)$, unique within a scene.
        batch_voxel: Per-voxel batch index $(V,)$.
        pos: Query positions in voxel units $(N, 3)$.
        batch: Per-query batch index $(N,)$.
        normalize: Divide the weights of the occupied corners by their sum.
        eps: Added to the sum of the weights before dividing, with `normalize`.

    Returns:
        The interpolated features $(N, C)$.

    Shape:
        - x_voxel: $(V, C)$
        - pos_voxel: $(V, 3)$
        - batch_voxel: $(V,)$
        - pos: $(N, 3)$
        - batch: $(N,)$
        - output: $(N, C)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.voxelization import trilinear_sparse_devoxelize
        >>> x_voxel = torch.tensor([[1.0], [3.0]])
        >>> pos_voxel = torch.tensor([[0, 0, 0], [1, 0, 0]])
        >>> batch_voxel = torch.zeros(2, dtype=torch.long)
        >>> pos = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
        >>> batch = torch.zeros(2, dtype=torch.long)
        >>> trilinear_sparse_devoxelize(x_voxel, pos_voxel, batch_voxel, pos, batch)
        tensor([[2.0000],
                [0.5000]])
        >>> trilinear_sparse_devoxelize(x_voxel, pos_voxel, batch_voxel, pos, batch, normalize=True)
        tensor([[2.],
                [1.]])

        ```
    """
    if pos_voxel.shape[0] == 0 or pos.shape[0] == 0:
        return x_voxel.new_zeros(pos.shape[0], x_voxel.shape[1])

    lower = torch.floor(pos)
    # Half-precision weights would round `eps` to zero and turn a position with no occupied corner into 0 / 0.
    frac = (pos - lower).to(torch.promote_types(pos.dtype, torch.float32))
    corner_offsets = torch.tensor(
        [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)],
        device=pos.device,
    )  # (8, 3)
    corners = lower.long().unsqueeze(1) + corner_offsets  # (N, 8, 3)
    weights = torch.where(corner_offsets.bool(), frac.unsqueeze(1), 1.0 - frac.unsqueeze(1)).prod(2)  # (N, 8)

    query = torch.cat([batch.view(-1, 1, 1).expand(-1, 8, 1), corners], dim=2).view(-1, 4)
    voxels = torch.cat([batch_voxel.view(-1, 1), pos_voxel.long()], dim=1)
    index = lookup_coordinates(voxels, query).view(-1, 8)

    gathered = x_voxel[index.clamp(min=0)]  # (N, 8, C)
    weights = weights * (index >= 0)
    if normalize:
        weights = weights / (weights.sum(dim=1, keepdim=True) + eps)
    return (gathered * weights.unsqueeze(2).to(x_voxel.dtype)).sum(1)


def grid_cells(
    pos: Tensor,
    size: Union[float, Tensor],
    start: Optional[Tensor] = None,
    rounding: Literal["floor", "nearest", "ceil"] = "floor",
    dtype: torch.dtype = torch.long,
) -> Tensor:
    r"""Integer cell of every position in a regular grid, the same on CPU and on CUDA.

    A position $p$ lies in the cell $\lfloor (p - \text{start}) / \text{size} \rfloor$. The quotient is a true
    division on both devices, so a position on a cell boundary gets the same cell on both. It is computed in the type
    of $p - \text{start}$, in single precision for half-precision and integer positions (integers are exact up to
    $2^{24}$), and `size` is cast to that type.

    Args:
        pos: Positions, $(*, D)$.
        size: Positive cell edge length in the units of `pos`: one number, or a tensor $(D,)$ with one length per
            axis.
        start: Corner of cell zero, $(D,)$ or broadcastable to `pos`. `None` is the origin of `pos`.
        rounding: How the quotient becomes an integer: `floor` (the default), `nearest`, which rounds halves to
            even and gives the cells centred on the multiples of `size`, or `ceil`, the number of cells it takes to
            reach the position from `start`.
        dtype: Type of the returned cells. A floating point type keeps the rounded quotients as they are.

    Returns:
        The cell of every position as a tensor $(*, D)$ of type `dtype`, negative below `start`.

    Raises:
        ValueError: If `rounding` is not `floor`, `nearest` or `ceil`, or if `size` is a number that is not positive.

    Shape:
        - pos: $(*, D)$
        - output: $(*, D)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.voxelization import grid_cells
        >>> pos = torch.tensor([[0.2, 1.4], [0.6, -0.3], [1.9, 0.1]])
        >>> grid_cells(pos, size=0.5)
        tensor([[ 0,  2],
                [ 1, -1],
                [ 3,  0]])
        >>> grid_cells(pos, size=0.5, start=pos.min(dim=0).values)
        tensor([[0, 3],
                [0, 0],
                [3, 0]])

        ```
    """
    if rounding not in ("floor", "nearest", "ceil"):
        raise ValueError(f"Invalid rounding: {rounding!r}. Expected 'floor', 'nearest' or 'ceil'.")

    if not isinstance(size, Tensor) and not size > 0:
        raise ValueError(f"Invalid size: {size}. Expected a positive number.")

    # Half-precision positions would round points into the neighbouring cell.
    if pos.is_floating_point():
        pos = pos.to(torch.promote_types(pos.dtype, torch.float32))
    if start is not None:
        pos = pos - start
    # Integer positions are shifted as integers, which a float holds exactly only up to 2^24.
    pos = pos.to(torch.promote_types(pos.dtype, torch.float32))
    # Dividing by a tensor gives the same cells on every device: by a Python number, CUDA multiplies by the inverse.
    if isinstance(size, Tensor):
        step = size.to(dtype=pos.dtype, device=pos.device)
    else:
        step = torch.full((), size, dtype=pos.dtype, device=pos.device)
    quotient = pos / step
    if rounding == "nearest":
        return quotient.round_().to(dtype)

    if rounding == "ceil":
        return quotient.ceil_().to(dtype)
    return quotient.floor_().to(dtype)


@overload
def sparse_voxelize(
    x: Tensor,
    pos: Tensor,
    batch: Tensor,
    voxel_size: float,
    reduce: str = "mean",
    return_inverse: Literal[False] = False,
    *,
    origin: Literal["min", "grid"] = ...,
) -> Tuple[Tensor, IntTensor, Tensor]: ...


@overload
def sparse_voxelize(
    x: Tensor,
    pos: Tensor,
    batch: Tensor,
    voxel_size: float,
    reduce: str = "mean",
    return_inverse: Literal[True] = ...,
    *,
    origin: Literal["min", "grid"] = ...,
) -> Tuple[Tensor, IntTensor, Tensor, Tensor]: ...


def sparse_voxelize(
    x: Tensor,
    pos: Tensor,
    batch: Tensor,
    voxel_size: float,
    reduce: str = "mean",
    return_inverse: bool = False,
    *,
    origin: Literal["min", "grid"] = "min",
) -> Tuple[Tensor, ...]:
    r"""Pool packed point features into sparse voxels of a regular grid.

    With `origin="min"` the grid starts at the minimum of the points and the voxel coordinates count from it. With
    `origin="grid"` the voxels are the cells $\lfloor p / \text{voxel\_size} \rfloor$ of the grid through the origin of
    `pos`, and those cells, negative ones included, are the voxel coordinates.

    Args:
        x: Packed point features $(N, C)$.
        pos: Packed point coordinates $(N, 3)$.
        batch: Per-point batch index $(N,)$.
        voxel_size: Edge length of a voxel, in the units of `pos`.
        reduce: Scatter reduction applied to the points of a voxel (e.g. `mean`, `max`), or `first` to keep the first
            point of a voxel in input order.
        return_inverse: Also return the per-point voxel index, to broadcast voxel values back to the points.
        origin: Where the grid starts, `min` or `grid`.

    Returns:
        The voxel features $(V, C)$, their integer coordinates $(V, 3)$ and batch index $(V,)$, plus the
        per-point voxel index $(N,)$ when `return_inverse` is `True`.
    """
    # Ensure the position is float
    pos = pos.float()
    if origin == "grid":
        cells = torch.cat([batch.view(-1, 1), grid_cells(pos, voxel_size)], dim=1)
        voxels, cluster = torch.unique(cells, dim=0, return_inverse=True)
        pos_voxel, batch_voxel = voxels[:, 1:].int(), voxels[:, 0]
    else:
        # The points are grouped by the integer cells the voxel coordinates are read from, so that no two voxels
        # share their coordinates. The cells stay floats, which the kernel groups faster than 64-bit integers.
        cells = grid_cells(pos, voxel_size, start=pos.min(0)[0], dtype=pos.dtype)
        cluster = voxel_grid(cells, batch=batch, size=1.0, start=0.0)
        cluster, perm = consecutive_cluster(cluster)
        pos_voxel = cells.index_select(0, perm).int()
        batch_voxel = batch[perm]

    if reduce == "first":
        x_voxel = x[first_permutation(cluster, len(batch_voxel))]
    else:
        x_voxel = scatter(x, cluster, dim=0, reduce=reduce)

    if return_inverse:
        return x_voxel, pos_voxel, batch_voxel, cluster
    return x_voxel, pos_voxel, batch_voxel


@functools.lru_cache(maxsize=8)
def _point_to_voxel_generator(
    voxel_size: Tuple[float, ...],
    point_cloud_range: Tuple[float, ...],
    num_point_features: int,
    max_num_points: int,
    max_num_voxels: int,
    device: str,
) -> "PointToVoxel":
    """Build (and cache) a `spconv` hard-voxel generator for a given config and device."""
    return PointToVoxel(
        vsize_xyz=list(voxel_size),
        coors_range_xyz=list(point_cloud_range),
        num_point_features=num_point_features,
        max_num_voxels=max_num_voxels,
        max_num_points_per_voxel=max_num_points,
        device=torch.device(device),
    )


def hard_voxelize(
    points: Tensor,
    batch: Tensor,
    voxel_size: Sequence[float],
    point_cloud_range: Sequence[float],
    max_num_points: int,
    max_num_voxels: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    r"""Hard voxelization of a packed batch of point clouds (`spconv` voxel generator).

    Reproduces the `transform_points_to_voxels` step of voxel detectors (PointPillars, SECOND):
    each scene is voxelized independently (at most `max_num_points` points per voxel and
    `max_num_voxels` voxels per scene), then the per-scene voxels are concatenated with a leading
    batch index. Points outside `point_cloud_range` are dropped by the generator.

    Args:
        points: Packed point features $(N, C)$ with the first three columns the $xyz$ coordinates.
        batch: Per-point batch index $(N,)$.
        voxel_size: Voxel size $(v_x, v_y, v_z)$.
        point_cloud_range: Range $(x_\min, y_\min, z_\min, x_\max, y_\max, z_\max)$.
        max_num_points: Maximum number of points kept per voxel.
        max_num_voxels: Maximum number of voxels kept per scene.

    Returns:
        A tuple `(voxels, voxel_indices, num_points)` where `voxels` is $(V, \text{max\_num\_points}, C)$,
        `voxel_indices` is $(V, 4)$ with columns $(\text{batch}, z, y, x)$ and `num_points` is $(V,)$.
    """
    batch_size = int(batch.max().item()) + 1 if batch.numel() else 0
    if batch_size == 0:
        voxels = points.new_zeros((0, max_num_points, points.shape[1]))
        voxel_indices = torch.zeros((0, 4), dtype=torch.int32, device=points.device)
        num_points = torch.zeros((0,), dtype=torch.int32, device=points.device)
        return voxels, voxel_indices, num_points

    generator = _point_to_voxel_generator(
        tuple(voxel_size),
        tuple(point_cloud_range),
        int(points.shape[1]),
        max_num_points,
        max_num_voxels,
        str(points.device),
    )

    voxels_list, voxel_indices_list, num_points_list = [], [], []
    for b in range(batch_size):
        scene = points[batch == b].contiguous()
        voxels, voxel_indices, num_points = generator(scene)
        batch_col = torch.full((voxel_indices.shape[0], 1), b, dtype=voxel_indices.dtype, device=voxel_indices.device)
        voxels_list.append(voxels)
        voxel_indices_list.append(torch.cat([batch_col, voxel_indices], dim=1))
        num_points_list.append(num_points)

    return torch.cat(voxels_list, dim=0), torch.cat(voxel_indices_list, dim=0), torch.cat(num_points_list, dim=0)


def dynamic_voxelize(
    points: Tensor,
    batch: Tensor,
    voxel_size: Sequence[float],
    point_cloud_range: Sequence[float],
) -> Tuple[Tensor, Tensor, Tensor]:
    r"""Dynamic voxelization of a packed batch of point clouds: every occupied voxel averages all its points.

    Unlike `hard_voxelize` there is no cap on the points per voxel or on the voxels per scene, so the result is a
    function of the point set alone. Points outside `point_cloud_range` are dropped. Voxels come out sorted by
    their linear $(\text{batch}, z, y, x)$ index.

    Args:
        points: Packed point features $(N, C)$ with the first three columns the $xyz$ coordinates.
        batch: Per-point batch index $(N,)$.
        voxel_size: Voxel size $(v_x, v_y, v_z)$.
        point_cloud_range: Range $(x_\min, y_\min, z_\min, x_\max, y_\max, z_\max)$.

    Returns:
        A tuple `(voxels, voxel_indices, num_points)` where `voxels` is the per-voxel mean of the point features
        $(V, C)$, `voxel_indices` is $(V, 4)$ with columns $(\text{batch}, z, y, x)$ and `num_points` is $(V,)$.

    Shape:
        - points: $(N, C)$
        - batch: $(N,)$
        - voxels: $(V, C)$
        - voxel_indices: $(V, 4)$
        - num_points: $(V,)$, the points of every voxel

    Example:
        ```python
        import torch
        from torch_pointcloud.ops.voxelization import dynamic_voxelize

        points = torch.tensor([[0.2, 0.2, 0.2, 1.0], [0.4, 0.2, 0.2, 3.0], [0.8, 0.8, 0.8, 5.0]])
        batch = torch.zeros(3, dtype=torch.long)
        voxels, voxel_indices, num_points = dynamic_voxelize(points, batch, (0.5, 0.5, 0.5), (0, 0, 0, 1, 1, 1))
        print(voxels.shape, voxel_indices.tolist(), num_points.tolist())
        ```
    """
    # Half-precision coordinates would round points into the neighbouring voxel.
    pos = points[:, :3].to(torch.promote_types(points.dtype, torch.float32))
    size = pos.new_tensor(list(voxel_size))
    low = pos.new_tensor(list(point_cloud_range[:3]))
    grid_size = torch.round((pos.new_tensor(list(point_cloud_range[3:])) - low) / size).long()
    coords = torch.floor((pos - low) / size).long()
    inside = ((coords >= 0) & (coords < grid_size)).all(dim=1)
    coords, points, batch = coords[inside], points[inside], batch[inside]

    nx, ny, nz = grid_size.tolist()
    linear = ((batch * nz + coords[:, 2]) * ny + coords[:, 1]) * nx + coords[:, 0]
    unique, inverse, counts = torch.unique(linear, return_inverse=True, return_counts=True)
    voxels = scatter(points, inverse, dim=0, dim_size=unique.numel(), reduce="mean")
    voxel_indices = torch.stack(
        [
            unique // (nx * ny * nz),
            unique // (nx * ny) % nz,
            unique // nx % ny,
            unique % nx,
        ],
        dim=1,
    ).int()
    return voxels, voxel_indices, counts.int()


def fnv_hash(coordinates: Tensor) -> Tensor:
    r"""FNV 64-bit hash of each row of integer coordinates.

    The hash starts at the FNV offset basis and takes the coordinates of a row in turn: it is multiplied by the FNV
    prime modulo $2^{64}$, then XORed with the coordinate. Equal rows get equal hashes on every device, and distinct
    rows can share one.

    Args:
        coordinates: Integer coordinates, $(N, D)$.

    Returns:
        The hash of every row as a long tensor $(N,)$, the unsigned 64-bit hash read as a signed integer.

    Shape:
        - coordinates: $(N, D)$
        - output: $(N,)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.voxelization import fnv_hash
        >>> fnv_hash(torch.tensor([[0, 0, 0], [1, 2, 3], [0, 0, 0]]))
        tensor([-2788552698171019337, -2789511472310630101, -2788552698171019337])

        ```
    """
    # The offset basis read as a signed integer: signed products wrap modulo 2^64 with the bits of unsigned ones.
    offset_basis = 14695981039346656037 - 2**64
    hashed = torch.full((coordinates.shape[0],), offset_basis, dtype=torch.long, device=coordinates.device)
    for column in coordinates.unbind(dim=1):
        hashed.mul_(1099511628211).bitwise_xor_(column)
    return hashed


@overload
def voxel_grid_fnv(
    pos: Tensor,
    size: float,
    start: Optional[Tensor] = None,
    *,
    return_inverse: Literal[False] = False,
    return_counts: Literal[False] = False,
) -> Tensor: ...


@overload
def voxel_grid_fnv(
    pos: Tensor,
    size: float,
    start: Optional[Tensor] = None,
    *,
    return_inverse: Literal[True],
    return_counts: Literal[False] = False,
) -> Tuple[Tensor, Tensor]: ...


@overload
def voxel_grid_fnv(
    pos: Tensor,
    size: float,
    start: Optional[Tensor] = None,
    *,
    return_inverse: Literal[False] = False,
    return_counts: Literal[True],
) -> Tuple[Tensor, Tensor]: ...


@overload
def voxel_grid_fnv(
    pos: Tensor,
    size: float,
    start: Optional[Tensor] = None,
    *,
    return_inverse: Literal[True],
    return_counts: Literal[True],
) -> Tuple[Tensor, Tensor, Tensor]: ...


def voxel_grid_fnv(
    pos: Tensor,
    size: float,
    start: Optional[Tensor] = None,
    *,
    return_inverse: bool = False,
    return_counts: bool = False,
) -> Union[Tensor, Tuple[Tensor, ...]]:
    r"""FNV-1a 64-bit hash of integer voxel-grid coordinates. $(N, D) \to (N,)$.

    Args:
        pos: Point positions of shape $(N, D)$.
        size: Voxel side length in the same units as `pos`.
        start: Optional voxel-grid origin. When `None`, the grid origin is implicit via the
            internal `pos_grid -= pos_grid.min(0)` shift.
        return_inverse: If `True`, also return the per-point consecutive voxel index in $[0, V)$,
            following the semantics of `torch.unique(..., return_inverse=True)`.
        return_counts: If `True`, also return the per-voxel point count of shape $(V,)$.

    Returns:
        `hashed` of shape $(N,)$ when both flags are `False`. With `return_inverse=True` adds
        `inverse` of shape $(N,)$; with `return_counts=True` adds `count` of shape $(V,)$; both
        flags enabled returns `(hashed, inverse, count)`.
    """
    pos_grid = grid_cells(pos, size, start=start, dtype=torch.int32)
    pos_grid -= pos_grid.min(0).values

    hashed_tensor = fnv_hash(pos_grid)
    if not return_inverse and not return_counts:
        return hashed_tensor

    inverse, _ = consecutive_cluster(hashed_tensor)
    if return_inverse and return_counts:
        return hashed_tensor, inverse, torch.bincount(inverse)

    if return_inverse:
        return hashed_tensor, inverse
    return hashed_tensor, torch.bincount(inverse)


def first_permutation(cluster: Tensor, num_clusters: Optional[int] = None) -> Tensor:
    r"""Index of the first occurrence of each cluster id in a consecutive cluster tensor.

    The permutation returned by `consecutive_cluster` picks a backend-dependent representative per
    cluster (the last occurrence on CPU, a nondeterministic one on CUDA). This helper always picks
    the first occurrence, so `tensor[first_permutation(cluster)]` is deterministic across devices.

    Args:
        cluster: Consecutive cluster indices of shape $(N,)$ with values in $[0, V)$.
        num_clusters: Number of clusters $V$. Inferred as `cluster.max() + 1` when `None`.

    Returns:
        Long tensor of shape $(V,)$ holding, per cluster id, the smallest index in `cluster` with that id.

    Example:
        ```pycon
        >>> cluster = torch.tensor([1, 0, 1, 2, 0])
        >>> first_permutation(cluster)
        tensor([1, 0, 3])

        ```
    """
    n = cluster.numel()
    if num_clusters is None:
        num_clusters = int(cluster.max().item()) + 1 if n > 0 else 0
    perm = torch.arange(n, device=cluster.device)
    first = torch.full((num_clusters,), n, dtype=torch.long, device=cluster.device)
    return first.scatter_reduce_(0, cluster, perm, reduce="amin")


def voxelize_to_spconv_tensor(
    x: Tensor,
    pos: Tensor,
    batch: Tensor,
    voxel_size: float,
    alignment: int = 1,
) -> Tuple["SparseConvTensor", Tensor]:
    r"""Voxelize packed points into a `spconv.SparseConvTensor`, the first point of a voxel giving its features.

    The voxels are those of `sparse_voxelize` with `reduce="first"` and `origin="grid"`, the cells
    $\lfloor p / \text{voxel\_size} \rfloor$ of the grid through the origin of `pos`. Their indices are shifted by
    `origin`, a multiple of `alignment` chosen so that `alignment` empty voxels border the
    occupied ones on every side: strided layers of total stride up to `alignment` then group the same voxels as on
    the unshifted grid, and transposed ones never step outside the spatial shape.

    Args:
        x: Point features $(N, C)$.
        pos: Point positions $(N, 3)$.
        batch: Per-point batch index $(N,)$.
        voxel_size: Voxel edge length, in the units of `pos`.
        alignment: Multiple of the index shift, and voxel margin around the occupied voxels.

    Returns:
        The sparse tensor, with `[batch, i, j, k]` indices and a spatial shape that is a multiple of `alignment`, and
        the integer `origin` $(3,)$: voxel $v$ holds the points of cell $v + \text{origin}$.

    Raises:
        ValueError: If `pos` holds no point.

    Shape:
        - x: $(N, C)$
        - pos: $(N, 3)$
        - batch: $(N,)$
        - origin: $(3,)$

    Example:
        ```python
        import torch
        from torch_pointcloud.ops.voxelization import voxelize_to_spconv_tensor

        pos = torch.tensor([[0.01, 0.0, 0.0], [0.02, 0.0, 0.0], [-0.5, 0.2, 0.1]])
        sparse, origin = voxelize_to_spconv_tensor(torch.rand(3, 3), pos, torch.zeros(3, dtype=torch.long), 0.1, 4)
        sparse.indices  # 2 voxels
        origin  # tensor([-12, -4, -4])
        ```
    """
    if pos.shape[0] == 0:
        raise ValueError("Cannot voxelize an empty point cloud: pos has no points.")

    x_voxel, grid_voxel, batch_voxel = sparse_voxelize(x, pos, batch, voxel_size, reduce="first", origin="grid")
    cells = grid_voxel.long()

    origin = torch.div(cells.min(0).values, alignment, rounding_mode="floor") * alignment - alignment
    pos_voxel = cells - origin
    spatial_shape = torch.div(pos_voxel.max(0).values + 2 * alignment, alignment, rounding_mode="floor") * alignment
    sparse = convert_to_spconv_tensor(x_voxel, pos_voxel, batch_voxel, spatial_shape=spatial_shape.tolist())
    return sparse, origin


def majority_label(
    labels: Tensor,
    cluster: Tensor,
    num_classes: int,
    num_clusters: Optional[int] = None,
    ignore_index: Optional[int] = None,
) -> Tensor:
    r"""Most frequent label of each cluster, e.g. the label of each voxel from the labels of its points.

    Ties go to the lowest class index. With `ignore_index`, the labels equal to it vote as an extra class ranked after
    the others: a cluster where they are the most frequent gets `ignore_index`. A cluster without points gets
    `ignore_index`, or class $0$ when `ignore_index` is `None`.

    Args:
        labels: Per-point labels in $[0, C)$, or equal to `ignore_index`.
        cluster: Cluster index of each point, with values in $[0, V)$.
        num_classes: Number of classes $C$.
        num_clusters: Number of clusters $V$. Inferred as `cluster.max() + 1` when `None`.
        ignore_index: Label of the points without a class, or `None` when every label is in $[0, C)$.

    Returns:
        The label of each cluster.

    Shape:
        - `labels`, `cluster`: $(N,)$
        - Output: $(V,)$

    Example:
        ```pycon
        >>> labels = torch.tensor([2, 2, 0, 255, 255, 1])
        >>> cluster = torch.tensor([0, 0, 0, 1, 1, 1])
        >>> majority_label(labels, cluster, num_classes=3, ignore_index=255)
        tensor([  2, 255])

        ```
    """
    if num_clusters is None:
        num_clusters = int(cluster.max().item()) + 1 if cluster.numel() > 0 else 0
    votes = labels.long()
    num_votes = num_classes
    if ignore_index is not None:
        votes = votes.masked_fill(labels == ignore_index, num_classes)
        num_votes = num_classes + 1

    if bool(((votes < 0) | (votes >= num_votes)).any()):
        raise ValueError(
            f"`labels` must be in [0, {num_classes}) or equal to `ignore_index`, "
            f"got range [{int(labels.min())}, {int(labels.max())}]."
        )

    counts = scatter(
        torch.ones_like(votes),
        cluster * num_votes + votes,
        dim=0,
        dim_size=num_clusters * num_votes,
        reduce="sum",
    ).view(num_clusters, num_votes)
    majority = counts.argmax(dim=1)
    if ignore_index is None:
        return majority
    return majority.masked_fill((majority == num_classes) | (counts.sum(dim=1) == 0), ignore_index)


def voxel_patch_partition(pos_grid: Tensor, batch: Tensor, patch_size: int) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""Group the voxels of a packed batch into non-overlapping cubic patches of $K^3$ voxels.

    The voxel at integer coordinates $v$ of sample $b$ belongs to the patch $\lfloor v / K \rfloor$ of that sample, at
    the position $(v_x \bmod K) K^2 + (v_y \bmod K) K + (v_z \bmod K)$ inside it. Patches are sorted by sample, then by
    coordinates, so the patches of one sample are contiguous.

    Args:
        pos_grid: Integer voxel coordinates of shape $(N, 3)$.
        batch: Batch index of every voxel, shape $(N,)$.
        patch_size: Patch side $K$, in voxels.

    Returns:
        A tuple `(patch_grid, patch_batch, inverse, offset)`: the integer coordinates $(P, 3)$ and the batch index
        $(P,)$ of every patch, then the patch of every voxel $(N,)$ and its position inside that patch, in
        $[0, K^3)$, shape $(N,)$.

    Example:
        ```pycon
        >>> pos_grid = torch.tensor([[0, 0, 0], [1, 2, 3], [4, 0, 0], [0, 0, 0]])
        >>> batch = torch.tensor([0, 0, 0, 1])
        >>> patch_grid, patch_batch, inverse, offset = voxel_patch_partition(pos_grid, batch, patch_size=4)
        >>> patch_grid
        tensor([[0, 0, 0],
                [1, 0, 0],
                [0, 0, 0]])
        >>> patch_batch
        tensor([0, 0, 1])
        >>> inverse
        tensor([0, 0, 1, 2])
        >>> offset
        tensor([ 0, 27,  0,  0])

        ```
    """
    if patch_size < 1:
        raise ValueError(f"`patch_size` must be >= 1, got {patch_size}.")

    keys = torch.cat([batch.unsqueeze(1), torch.div(pos_grid, patch_size, rounding_mode="floor")], dim=1)
    patches, inverse = torch.unique(keys, dim=0, sorted=True, return_inverse=True)
    local = torch.remainder(pos_grid, patch_size)
    offset = (local[:, 0] * patch_size + local[:, 1]) * patch_size + local[:, 2]
    return patches[:, 1:], patches[:, 0], inverse, offset
