"""Transforms that voxelize the points or pad them to a voxel grid."""

from typing import Any, Dict, Literal, Optional, Sequence, Tuple, Union, get_args, overload

import torch
from torch import Tensor
from torch_geometric.utils import scatter

from torch_pointcloud.ops.voxelization import dynamic_voxelize, first_permutation, fnv_hash, hard_voxelize
from torch_pointcloud.utils.conversion import ensure_tuple, ensure_tuple_size
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.random import Randomizable, generator_device
from torch_pointcloud.utils.types import KeyCollection, ValueCollection

from .base import DictTransform

PadMode = Literal["below", "above", "all"]

PadFill = Literal["cycle", "replicate", "random"]


VoxelMethod = Literal["fnv", "grid"]
"""Allowed values for `Voxelize.method` (voxel-id hashing scheme)."""

VoxelOrigin = Literal["grid", "min"]
"""Allowed values for `Voxelize.origin` (where the voxel grid starts)."""

VoxelReduce = Literal["mean", "min", "max", "sum", "first"]
"""Allowed values for `Voxelize.reduce` (per-key per-voxel reduction)."""

VoxelPosReduce = Literal["mean", "min", "max", "sum", "first", "grid"]
"""Allowed values for `Voxelize.pos_reduce` (per-voxel reduction for positions; `"grid"` keeps integer voxel coords)."""


__all__ = [
    "DivisiblePad",
    "DynamicVoxelize",
    "HardVoxelize",
    "Voxelize",
]


@overload
def divisible_pad(
    batch: Tensor,
    k: int,
    mode: PadMode = "all",
    pad_fill: PadFill = "cycle",
    return_inverse: Literal[False] = False,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor]: ...


@overload
def divisible_pad(
    batch: Tensor,
    k: int,
    mode: PadMode = "all",
    pad_fill: PadFill = "cycle",
    return_inverse: Literal[True] = ...,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor, Tensor]: ...


@torch.no_grad()
def divisible_pad(
    batch: Tensor,
    k: int,
    mode: PadMode = "all",
    pad_fill: PadFill = "cycle",
    return_inverse: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Union[Tuple[Tensor, Tensor], Tuple[Tensor, Tensor, Tensor]]:
    """Pad the batch indices of a tensor to make them divisible by a given integer.

    Consider a batch with three samples of sizes 2, 7, and 4, and `k=4`:

    ```text
    batch:  [0 0 | 1 1 1 1 1 1 1 | 2 2 2 2]
    size:     2          7            4
    ```

    **Mode** controls *which* batches get padded (`·` = padded slot):

    ```text
    mode="all"    [0 0 · · | 1 1 1 1 1 1 1 · | 2 2 2 2]
                     2→4          7→8             4 (ok)

    mode="below"  [0 0 · · | 1 1 1 1 1 1 1 | 2 2 2 2]
                     2→4  ↑        7 (≥k)       4 (ok)
                    only <k

    mode="above"  [0 0 | 1 1 1 1 1 1 1 · | 2 2 2 2]
                    2        7→8  ↑           4 (ok)
                  (<k)      only ≥k
    ```

    **Pad fill** controls *how* padded slots are filled.  Given batch 1
    with 7 elements (`A B C D E F G`) and `k=4`:

    ```text
    Original patches:  [A B C D] [E F G ·]
                        patch₀    patch₁ (incomplete)

    pad_fill="cycle"      → [A B C D] [E F G A]
      Cycles from the start                  ↑ wraps to A

    pad_fill="replicate"  → [A B C D] [E F G D]
      Copies from previous patch             ↑ same position as D
      at same offset

    pad_fill="random"     → [A B C D] [E F G ?]
      Random sample from the batch           ↑ uniform over {A..G}
    ```

    When `batch_size < k` there is no previous patch, so `"replicate"`
    falls back to `"cycle"`:

    ```text
    batch 0 (size 2, k=4):  [A B · ·]
    pad_fill="cycle"      → [A B A B]
    pad_fill="replicate"  → [A B A B]   (same, no prior patch)
    pad_fill="random"     → [A B ? ?]
    ```

    Args:
        batch: The batch indices of the tensor. Rows of the same batch must be contiguous (grouped, as
            produced by packed-batch collation); the batch values themselves may be non-consecutive.
            Interleaved orderings (e.g. `[0, 1, 0, 1]`) are not supported and silently mix samples.
        k: The integer to make the batch indices divisible by.
        mode: The mode to use for padding.
            - `"below"`: Pad only batches with fewer than `k` elements.
            - `"above"`: Pad only batches with `k` or more elements.
            - `"all"`: Pad all batches to be divisible by `k`.
        pad_fill: Strategy for filling padding slots.
            - `"cycle"`: Cycle through original indices from the start of
              the batch (`indices[0], indices[1], ...`).
            - `"replicate"`: Copy indices from the previous patch at the
              same relative offset.  When the last group of `k` elements is
              incomplete, the missing positions are filled with the
              corresponding positions from the preceding full group.  Falls
              back to `"cycle"` when there is no preceding group (i.e. the
              batch has fewer than `k` elements).
            - `"random"`: Sample padded indices uniformly with replacement from
              within the batch's original indices. Consumes `generator` if given.
        return_inverse: Whether to return the inverse of the padded indices.
        generator: Optional `torch.Generator` for reproducibility (used only by
            `pad_fill="random"`).

    Returns:
        Returns a tuple of `(indices, padded_batch)`.
        If `return_inverse` is `True`, returns `(indices, inverse_indices, padded_batch)`.
    """
    if mode not in get_args(PadMode):
        raise ValueError(f"Unknown mode: {mode!r}. Expected one of {get_args(PadMode)}.")

    if pad_fill not in get_args(PadFill):
        raise ValueError(f"Unknown pad_fill: {pad_fill!r}. Expected one of {get_args(PadFill)}.")

    device = batch.device
    # Runs rather than `bincount`, so non-consecutive and non-ascending batch values work
    unique_batches, counts = torch.unique_consecutive(batch, return_counts=True)
    remainder = counts % k
    if mode == "all":
        padded = remainder > 0
    elif mode == "below":
        padded = (counts < k) & (remainder > 0)
    else:
        padded = (counts >= k) & (remainder > 0)
    padding = torch.where(padded, k - remainder, torch.zeros_like(remainder))
    new_sizes = counts + padding
    start = torch.cumsum(counts, dim=0) - counts
    new_start = torch.cumsum(new_sizes, dim=0) - new_sizes
    total = int(new_sizes.sum())

    # Every padded slot: its batch, its position inside the padded batch, and the batch's size and first row.
    group = torch.repeat_interleave(torch.arange(counts.numel(), device=device), new_sizes, output_size=total)
    position = torch.arange(total, device=device) - new_start[group]
    size, first = counts[group], start[group]
    if pad_fill == "random":
        draw_device = generator_device(generator, device)
        draw = torch.rand(total, generator=generator, device=draw_device).to(device)
        source = first + torch.minimum((draw * size).long(), size - 1)
    else:
        source = first + position % size
        if pad_fill == "replicate":
            # The slot one patch earlier is a real row whenever the batch holds more than one patch.
            source = torch.where(size > k, first + position - k, source)

    indices = torch.where(position < size, first + position, source)
    padded_batch = unique_batches[group]

    if return_inverse:
        row_group = torch.repeat_interleave(
            torch.arange(counts.numel(), device=device), counts, output_size=batch.numel()
        )
        inverse_indices = new_start[row_group] + torch.arange(batch.numel(), device=device) - start[row_group]
        return indices, inverse_indices, padded_batch
    return indices, padded_batch


class DivisiblePad(DictTransform, Randomizable):
    r"""Pad per-point tensors so each batch is divisible by `num_samples`.

    Thin dict wrapper around `divisible_pad`; see its docstring for the full
    behavior of each `pad_fill` strategy (`"cycle"`, `"replicate"`, `"random"`).
    The tensor at `ref_key` defines the packed count $n$ and the device. If a
    batch index tensor lives at `batch_key`, padding is done per-batch; otherwise
    a single zero batch is synthesized. Every tensor in the dict whose first dim
    equals $n$ (positions, features, labels, ...) is re-indexed by the same
    gather map, so per-point correspondence is preserved.

    When `dst_inverse_key` is set, the transform also records a source-to-padded
    index map under that dict key: a 1-D long tensor of length $n$ with values
    in $[0, n_\text{padded})$ giving the canonical padded row for each source
    row. If the key already holds a prior inverse map (from an earlier
    invertible transform), the new map composes with it via gather, so the
    stored tensor always maps from the outermost source space to the current
    predictor space. Consumers such as `SlidingWindowInferer` read this key
    once and gather predictions back to the source rows.

    === "Object"

        ![DivisiblePad on an object](../../assets/transforms/divisible_pad.png)

    === "Scene"

        ![DivisiblePad on a room](../../assets/transforms/divisible_pad_scene.png)

    Args:
        num_samples: Target chunk size $k$ for divisibility.
        pad_fill: Fill strategy passed through to `divisible_pad`.
        ref_key: Key whose tensor defines $n$ and the device.
        batch_key: Key for an optional batch index tensor. When present in the
            data, padding runs per-batch; otherwise a single zero batch is
            synthesized for the whole scene.
        seed: Seed for the random padding (only used when `pad_fill="random"`);
            `None` draws from the global generator (see `Randomizable`).
        dst_inverse_key: Key for the source-to-padded row map (see the module docs on sampling keys); composes
            with any prior value at the same key. `None` (the default) disables it.
        allow_missing_keys: If `True`, return the data unchanged when `ref_key`
            is missing instead of raising.

    Example:
        ```python
        from torch_pointcloud.transforms import DivisiblePad

        # Pad a 5000-point block to 8192 (= 2 * 4096) before sliding-window
        # sub-chunking. Random fill duplicates points uniformly at random.
        transform = DivisiblePad(num_samples=4096, pad_fill="random")
        ```
    """

    def __init__(
        self,
        num_samples: int,
        pad_fill: PadFill = "cycle",
        ref_key: str = DataKeys.POS,
        batch_key: str = DataKeys.BATCH,
        seed: Optional[int] = None,
        dst_inverse_key: Optional[str] = None,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys=ref_key, allow_missing_keys=allow_missing_keys)
        self.num_samples = num_samples
        self.pad_fill = pad_fill
        self.ref_key = ref_key
        self.batch_key = batch_key
        self.set_random_state(seed)
        self.dst_inverse_key = dst_inverse_key

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        if self.ref_key not in d:
            if self.allow_missing_keys:
                return d

            raise KeyError(f"`DivisiblePad` requires {self.ref_key!r} in data.")

        ref = d[self.ref_key]
        if not torch.is_tensor(ref):
            raise TypeError(f"Expected tensor at {self.ref_key!r}, got {type(ref).__name__}.")

        n = int(ref.size(0))
        if n == 0:
            return d

        if self.batch_key in d and torch.is_tensor(d[self.batch_key]):
            batch = d[self.batch_key]
        else:
            batch = torch.zeros(n, dtype=torch.long, device=ref.device)
        indices, inverse_indices, padded_batch = divisible_pad(
            batch,
            k=self.num_samples,
            mode="all",
            pad_fill=self.pad_fill,
            return_inverse=True,
            generator=self.R,
        )
        prior = d.get(self.dst_inverse_key) if self.dst_inverse_key is not None else None
        for key, value in d.items():
            if key == self.dst_inverse_key:
                continue

            if torch.is_tensor(value) and value.ndim > 0 and value.size(0) == n:
                d[key] = value[indices]
        d[self.batch_key] = padded_batch
        if self.dst_inverse_key is not None:
            d[self.dst_inverse_key] = inverse_indices if prior is None else inverse_indices[prior]
        return d


class HardVoxelize(DictTransform):
    r"""Hard-voxelize a single scene into the per-voxel point stack consumed by voxel detectors.

    Moves the point-to-voxel step of voxel detectors (PointPillars, SECOND) out of the
    model and into the data pipeline, mirroring how `BuildOctree` produces an octree for OctFormer.
    The model then receives already-voxelized input and focuses on the network math.

    Reads `pos_key` (and optionally `feature_key`), runs
    `hard_voxelize` on the single sample (the
    batch index is all zeros), and adds three keys while keeping `pos` / `x`:

    - `dst_voxel_key`: the per-voxel point stack.
    - `dst_pos_voxel_key`: integer voxel grid indices $(z, y, x)$ (the single-sample batch column is dropped;
      the per-voxel scene index is synthesized at collation).
    - `dst_num_points_key`: the per-voxel point counts.

    === "Object"

        ![HardVoxelize on an object](../../assets/transforms/hard_voxelize.png)

    === "Scene"

        ![HardVoxelize on a room](../../assets/transforms/hard_voxelize_scene.png)

    Args:
        pos_key: Key holding the point positions $(N, 3)$.
        voxel_size: Voxel size $(v_x, v_y, v_z)$.
        point_cloud_range: Range $(x_\min, y_\min, z_\min, x_\max, y_\max, z_\max)$.
        max_num_points: Maximum number of points kept per voxel.
        max_num_voxels: Maximum number of voxels kept per scene.
        feature_key: Optional key holding extra point features $(N, C)$ concatenated after $xyz$.
        dst_voxel_key: Output key for the per-voxel point stack.
        dst_pos_voxel_key: Output key for the integer voxel grid indices.
        dst_num_points_key: Output key for the per-voxel point counts.
        allow_missing_keys: If `True`, voxelize the positions alone when `feature_key` is missing, instead of
            raising. `pos_key` is always required.

    Shape:
        - `dst_voxel_key`: $(V, \text{max\_num\_points}, 3 + C)$.
        - `dst_pos_voxel_key`: $(V, 3)$ with columns $(z, y, x)$.
        - `dst_num_points_key`: $(V,)$.

    Example:
        ```python
        import torch
        import torch_pointcloud.transforms as T

        data = {"pos": torch.rand(1000, 3) * 50.0, "x": torch.rand(1000, 1)}
        transform = T.HardVoxelize(
            pos_key="pos",
            feature_key="x",
            voxel_size=(0.16, 0.16, 4.0),
            point_cloud_range=(0.0, -39.68, -3.0, 69.12, 39.68, 1.0),
            max_num_points=32,
            max_num_voxels=40000,
        )
        data = transform(data)
        print(data["voxel"].shape, data["pos_voxel"].shape, data["voxel_num_points"].shape)
        ```
    """

    def __init__(
        self,
        pos_key: str,
        voxel_size: Sequence[float],
        point_cloud_range: Sequence[float],
        max_num_points: int,
        max_num_voxels: int,
        feature_key: Optional[str] = None,
        dst_voxel_key: str = DataKeys.VOXEL,
        dst_pos_voxel_key: str = DataKeys.POS_VOXEL,
        dst_num_points_key: str = DataKeys.VOXEL_NUM_POINTS,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys=pos_key, allow_missing_keys=allow_missing_keys)
        self.pos_key = pos_key
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range
        self.max_num_points = max_num_points
        self.max_num_voxels = max_num_voxels
        self.feature_key = feature_key
        self.dst_voxel_key = dst_voxel_key
        self.dst_pos_voxel_key = dst_pos_voxel_key
        self.dst_num_points_key = dst_num_points_key

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        pos = d[self.pos_key]
        feature_key = self.feature_key
        if feature_key not in d and self.allow_missing_keys:
            feature_key = None
        feat = d[feature_key] if feature_key is not None else None
        points = pos if feat is None else torch.cat([pos, feat], dim=1)
        batch = pos.new_zeros(points.shape[0], dtype=torch.long)
        voxels, voxel_indices, num_points = hard_voxelize(
            points,
            batch,
            self.voxel_size,
            self.point_cloud_range,
            self.max_num_points,
            self.max_num_voxels,
        )
        d[self.dst_voxel_key] = voxels
        d[self.dst_pos_voxel_key] = voxel_indices[:, 1:]
        d[self.dst_num_points_key] = num_points
        return d


class DynamicVoxelize(DictTransform):
    r"""Dynamically voxelize a single scene into one mean point per occupied voxel.

    The dynamic counterpart of `HardVoxelize`: every voxel keeps the mean of all its points instead of a capped,
    padded stack, so the result does not depend on the point order or on a voxel budget. The output uses the same
    keys and layout as `HardVoxelize` with a single point per voxel (the mean), which is what the mean voxel
    encoders of the voxel detectors consume. Unlike `Voxelize`, which keeps one representative point per voxel of
    a grid set by the cloud itself, the grid here is the fixed one of `point_cloud_range`, so the indices address
    the spatial shape of a detector.

    Args:
        pos_key: Key holding the point positions $(N, 3)$.
        voxel_size: Voxel size $(v_x, v_y, v_z)$.
        point_cloud_range: Range $(x_\min, y_\min, z_\min, x_\max, y_\max, z_\max)$.
        feature_key: Optional key holding extra point features $(N, C)$ concatenated after $xyz$.
        dst_voxel_key: Output key for the per-voxel mean point.
        dst_pos_voxel_key: Output key for the integer voxel grid indices.
        dst_num_points_key: Output key for the per-voxel point counts: one for every voxel on purpose, since the
            voxel already holds the mean and a mean voxel encoder divides by this count.
        allow_missing_keys: If `True`, voxelize the positions alone when `feature_key` is missing, instead of
            raising. `pos_key` is always required.

    Shape:
        - `dst_voxel_key`: $(V, 1, 3 + C)$.
        - `dst_pos_voxel_key`: $(V, 3)$ with columns $(z, y, x)$.
        - `dst_num_points_key`: $(V,)$, all ones.

    Example:
        ```python
        import torch
        import torch_pointcloud.transforms as T
        low, high = torch.tensor([0.0, -40.0, -3.0]), torch.tensor([70.4, 40.0, 1.0])
        data = {"pos": low + torch.rand(1000, 3) * (high - low), "x": torch.rand(1000, 1)}
        transform = T.DynamicVoxelize(
            pos_key="pos",
            feature_key="x",
            voxel_size=(0.05, 0.05, 0.1),
            point_cloud_range=(0.0, -40.0, -3.0, 70.4, 40.0, 1.0),
        )
        data = transform(data)
        print(data["voxel"].shape, data["pos_voxel"].shape, data["voxel_num_points"].shape)
        ```
    """

    def __init__(
        self,
        pos_key: str,
        voxel_size: Sequence[float],
        point_cloud_range: Sequence[float],
        feature_key: Optional[str] = None,
        dst_voxel_key: str = DataKeys.VOXEL,
        dst_pos_voxel_key: str = DataKeys.POS_VOXEL,
        dst_num_points_key: str = DataKeys.VOXEL_NUM_POINTS,
        allow_missing_keys: bool = False,
    ) -> None:
        super().__init__(keys=pos_key, allow_missing_keys=allow_missing_keys)
        self.pos_key = pos_key
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range
        self.feature_key = feature_key
        self.dst_voxel_key = dst_voxel_key
        self.dst_pos_voxel_key = dst_pos_voxel_key
        self.dst_num_points_key = dst_num_points_key

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        pos = d[self.pos_key]
        feature_key = self.feature_key
        if feature_key not in d and self.allow_missing_keys:
            feature_key = None
        feat = d[feature_key] if feature_key is not None else None
        points = pos if feat is None else torch.cat([pos, feat], dim=1)
        batch = pos.new_zeros(points.shape[0], dtype=torch.long)
        voxels, voxel_indices, num_points = dynamic_voxelize(points, batch, self.voxel_size, self.point_cloud_range)
        d[self.dst_voxel_key] = voxels.unsqueeze(1)
        d[self.dst_pos_voxel_key] = voxel_indices[:, 1:]
        d[self.dst_num_points_key] = torch.ones_like(num_points)
        return d


def _grid_cells(pos: Tensor, size: float, origin: VoxelOrigin) -> Tensor:
    """Return the integer grid cell of every point, counted from the lowest occupied cell of each axis."""
    # Half-precision positions would round points into the neighbouring cell.
    pos = pos.to(torch.promote_types(pos.dtype, torch.float32))
    # Dividing by a tensor gives the same cells on every device: by a Python number, CUDA multiplies by the inverse.
    step = torch.as_tensor(size, dtype=pos.dtype, device=pos.device)
    lowest = pos.min(dim=0).values
    if origin == "min":
        return torch.floor((pos - lowest) / step).long()

    grid_start = torch.floor(lowest / step) * step
    # Rounded in float, the start can land above the minimum, which then lies in the cell below.
    start = torch.where(grid_start > lowest, grid_start - step, grid_start)
    cells = torch.floor((pos - start) / step).long()
    # A cell index never decreases with the position: the cell of the minimum is the lowest occupied one. It is above
    # zero only when the start, rounded in float, lies a whole cell below the minimum.
    lowest_cell = torch.floor((lowest - start) / step).long()
    if lowest_cell.any():
        cells -= lowest_cell
    return cells


def _voxel_cluster(cells: Tensor, method: VoxelMethod) -> Tensor:
    """Return the consecutive voxel index of every point: the points of one grid cell share a voxel."""
    # Positions without an axis dimension have one coordinate per point.
    cells = cells.reshape(cells.shape[0], -1)
    if method == "fnv":
        # FNV hashing reproduces the voxel order of hash-based reference pipelines.
        key = fnv_hash(cells)
    else:
        # Linear index of the cell, the first axis varying fastest.
        extent = cells.max(dim=0).values + 1
        key = cells[:, 0] if cells.shape[1] > 0 else cells.new_zeros(cells.shape[0])
        for axis, radix in enumerate(extent[:-1].cumprod(0), start=1):
            key = torch.addcmul(key, cells[:, axis], radix)
    return torch.unique(key, return_inverse=True)[1]


def _reduce_voxels(tensor: Tensor, reduce: str, cluster: Tensor, perm: Tensor) -> Tensor:
    """Reduce the rows of `tensor` over each voxel; `perm` holds the representative point of each voxel."""
    if reduce == "first":
        return tensor[perm]

    # Integer min/max/sum scatter natively; the float32 round trip below corrupts values above 2^24.
    if not tensor.is_floating_point() and tensor.dtype != torch.bool and reduce != "mean":
        return scatter(tensor, cluster, dim=0, reduce=reduce)

    # Mean (and any bool reduction) needs float input; cast back so the key keeps its dtype.
    out = scatter(tensor if tensor.is_floating_point() else tensor.float(), cluster, dim=0, reduce=reduce)
    return out if tensor.is_floating_point() else out.to(tensor.dtype)


@overload
def voxelize(
    pos: Tensor,
    size: float,
    reduce: VoxelPosReduce = "mean",
    origin: VoxelOrigin = "grid",
    method: VoxelMethod = "grid",
    return_inverse: Literal[False] = False,
) -> Tensor: ...


@overload
def voxelize(
    pos: Tensor,
    size: float,
    reduce: VoxelPosReduce = "mean",
    origin: VoxelOrigin = "grid",
    method: VoxelMethod = "grid",
    return_inverse: Literal[True] = ...,
) -> Tuple[Tensor, Tensor]: ...


def voxelize(
    pos: Tensor,
    size: float,
    reduce: VoxelPosReduce = "mean",
    origin: VoxelOrigin = "grid",
    method: VoxelMethod = "grid",
    return_inverse: bool = False,
) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    r"""Voxelize a point cloud: the points of each occupied voxel of edge `size` are reduced to one point.

    The grid starts at the minimum of the points, either rounded down to a multiple of `size` (`origin="grid"`, so
    voxel boundaries do not depend on the extent of the cloud) or as is (`origin="min"`). Other per-point values are
    reduced over the same voxels with the inverse map, e.g. `scatter(x, inverse, dim=0, reduce="mean")`.

    Args:
        pos: Positions, $(N, D)$.
        size: Voxel edge length, in the units of `pos`. Must be positive.
        reduce: How the positions of a voxel are reduced: `mean`, `min`, `max`, `sum`, `first` (the first point in
            input order) or `grid` (the integer voxel coordinates, starting at zero).
        origin: Where the grid starts, `grid` or `min`.
        method: How voxel ids are computed, which fixes the output voxel order: `grid` (the default) uses the
            linear grid index, `fnv` an FNV-1a hash of the grid coordinates.
        return_inverse: Whether to also return the voxel of every point.

    Returns:
        The voxel positions, $(M, D)$, and with `return_inverse`, the voxel index of every point, $(N,)$.

    Raises:
        ValueError: If `size` is not positive, or `reduce` / `origin` / `method` is not one of its allowed values.

    Examples:
        ```pycon
        >>> import torch
        >>> import torch_pointcloud.transforms.functional as F
        >>> pos = torch.tensor([[0.1], [0.2], [0.3]])
        >>> F.voxelize(pos, size=0.25, return_inverse=True)
        (tensor([[0.1500],
                [0.3000]]), tensor([0, 0, 1]))
        >>> F.voxelize(pos, size=0.25, origin="min", return_inverse=True)
        (tensor([[0.2000]]), tensor([0, 0, 0]))

        ```
    """
    if size <= 0:
        raise ValueError(f"size must be positive; got {size}.")

    if reduce not in get_args(VoxelPosReduce):
        raise ValueError(f"Invalid reduce: {reduce!r}. Expected one of {get_args(VoxelPosReduce)}.")

    if origin not in get_args(VoxelOrigin):
        raise ValueError(f"Invalid origin: {origin!r}. Expected one of {get_args(VoxelOrigin)}.")

    if method not in get_args(VoxelMethod):
        raise ValueError(f"Invalid method: {method!r}. Expected one of {get_args(VoxelMethod)}.")

    if pos.size(0) == 0:
        voxels = pos.new_empty(pos.shape, dtype=torch.long) if reduce == "grid" else pos
        inverse = torch.empty(0, dtype=torch.long, device=pos.device)
    else:
        cells = _grid_cells(pos, size, origin)
        inverse = _voxel_cluster(cells, method)
        perm = first_permutation(inverse)
        if reduce == "grid":
            voxels = cells.index_select(0, perm)
        else:
            voxels = _reduce_voxels(pos, reduce, inverse, perm)

    if return_inverse:
        return voxels, inverse
    return voxels


class Voxelize(DictTransform, Randomizable):
    r"""Voxelize a point cloud by grid-binning and per-voxel reduction.

    Sub-samples a point cloud to one representative point per occupied voxel,
    and optionally records a source-to-voxel index map for full-resolution
    back-projection. The positions are voxelized as by `voxelize`.

    Operates on a single sample (pre-collate). With `dst_inverse_key` set, the stored
    tensor has shape $(N_\text{full},)$ with values in $[0, N_\text{voxel})$:
    for each original point $i$, the voxel it belongs to. Downstream code can
    recover full-resolution predictions with `preds_full = preds_voxel[inverse]`.

    If the key already holds a prior inverse map (e.g. from an earlier
    invertible transform), the new map composes with it via gather, so the
    stored tensor always maps from the outermost source space to the current
    predictor space.

    === "Object"

        ![Voxelize on an object](../../assets/transforms/voxelize.png)

    === "Scene"

        ![Voxelize on a room](../../assets/transforms/voxelize_scene.png)

    Args:
        pos_key: Key holding the positions to sub-sample.
        pos_reduce: How to reduce positions per voxel (`mean`/`min`/`max`/`sum`/`first`/`grid`).
        size: Voxel edge length in the same units as the positions. Must be positive.
        method: How voxel ids are computed, which fixes the output voxel order: `grid` (the default) uses the
            linear grid index, `fnv` an FNV-1a hash of the grid coordinates, as hash-based reference pipelines do.
        origin: Where the grid starts: at the minimum of the points rounded down to a multiple of `size` (`grid`,
            the default) or at the minimum itself (`min`).
        reduce: Per-key reduction for `keys`. `None` (the default) resolves per key to `mean` for
            floating-point tensors and `first` for integer tensors (e.g. `segment`). Integer keys keep
            their dtype: non-`first` reductions compute in float and cast back. The `first`
            representative is the first point of each voxel in input order, deterministic across
            devices (unless `random_first=True`).
        keys: Additional per-point keys to sub-sample (e.g. `color`, `segment`). `pos_key` is always reduced
            with `pos_reduce`, also when listed here.
        dst_inverse_key: Key for the source-to-voxel row map (see the module docs on sampling keys); composes
            with any prior value at the same key. `None` (the default) disables it.
        dst_pos_grid_key: When set, also store the integer voxel-grid coordinates under this key. Useful when a
            model needs both real-valued positions (e.g. for rotary position embedding) and integer grid
            coordinates (for serialization / sparse-conv stems); with `pos_reduce="grid"` it holds the same grid
            as `pos_key`.
        random_first: If `True`, the per-voxel representative used by `reduce="first"`
            (and the `pos`/`grid_pos` derivations) is chosen *randomly* within each
            voxel on every call. Per-voxel random sampling is a meaningful
            training augmentation; leave
            `False` (default) for deterministic validation.
        seed: Seed for the random voxel representative (`random_first`);
            `None` draws from the global generator (see `Randomizable`).
        allow_missing_keys: If `True`, return the data unchanged when `pos_key` is missing and skip absent `keys`.

    Raises:
        ValueError: If `size` is not positive, or `pos_reduce` / `method` / `origin` / any `reduce` entry is
            not one of its allowed values.
    """

    def __init__(
        self,
        pos_key: str,
        pos_reduce: VoxelPosReduce,
        size: float,
        method: VoxelMethod = "grid",
        origin: VoxelOrigin = "grid",
        reduce: Optional[ValueCollection[VoxelReduce]] = None,
        keys: Optional[KeyCollection] = None,
        dst_inverse_key: Optional[str] = None,
        dst_pos_grid_key: Optional[str] = None,
        random_first: bool = False,
        seed: Optional[int] = None,
        allow_missing_keys: bool = False,
    ) -> None:
        if size <= 0:
            raise ValueError(f"size must be positive; got {size}.")

        if pos_reduce not in get_args(VoxelPosReduce):
            raise ValueError(f"Invalid pos_reduce: {pos_reduce!r}. Expected one of {get_args(VoxelPosReduce)}.")

        if method not in get_args(VoxelMethod):
            raise ValueError(f"Invalid method: {method!r}. Expected one of {get_args(VoxelMethod)}.")

        if origin not in get_args(VoxelOrigin):
            raise ValueError(f"Invalid origin: {origin!r}. Expected one of {get_args(VoxelOrigin)}.")

        invalid = set(ensure_tuple(reduce)) - set(get_args(VoxelReduce)) - {None}
        if invalid:
            raise ValueError(f"Invalid reduce(s): {invalid}. Expected one of {get_args(VoxelReduce)}.")

        super().__init__(keys, allow_missing_keys)

        self.pos_key = pos_key
        self.pos_reduce = pos_reduce
        self.size = size
        self.reduce = ensure_tuple_size(reduce, len(self.keys))
        self.method = method
        self.origin = origin
        self.dst_inverse_key = dst_inverse_key
        self.dst_pos_grid_key = dst_pos_grid_key
        self.random_first = random_first
        self.set_random_state(seed)

    def _random_perm(self, cluster: torch.Tensor, num_clusters: int) -> torch.Tensor:
        """Pick one random representative-index per cluster (replaces the deterministic perm)."""
        sort_idx = torch.argsort(cluster, stable=True)
        counts = torch.bincount(cluster, minlength=num_clusters)
        idx_ptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
        draw_device = generator_device(self.R, cluster.device)
        rand = torch.rand(num_clusters, device=draw_device, generator=self.R).to(cluster.device)
        offsets = torch.minimum((rand * counts.float()).long(), counts - 1)
        return sort_idx[idx_ptr + offsets]

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data = dict(data)
        if self.pos_key not in data:
            if self.allow_missing_keys:
                return data

            raise KeyError(f"`Voxelize` requires {self.pos_key!r} in data.")

        pos = data[self.pos_key]

        if pos.shape[0] == 0:
            if self.pos_reduce == "grid":
                data[self.pos_key] = pos.long()
            if self.dst_inverse_key is not None:
                data[self.dst_inverse_key] = torch.empty(0, dtype=torch.long, device=pos.device)
            if self.dst_pos_grid_key is not None:
                data[self.dst_pos_grid_key] = torch.empty(0, pos.shape[-1], dtype=torch.long, device=pos.device)
            return data

        cells = _grid_cells(pos, self.size, self.origin)
        cluster = _voxel_cluster(cells, self.method)
        num_clusters = int(cluster.max().item()) + 1

        if self.random_first:
            perm = self._random_perm(cluster, num_clusters=num_clusters)
        else:
            perm = first_permutation(cluster, num_clusters=num_clusters)

        pos_grid = cells.index_select(0, perm)
        data[self.pos_key] = (
            pos_grid if self.pos_reduce == "grid" else _reduce_voxels(pos, self.pos_reduce, cluster, perm)
        )
        if self.dst_pos_grid_key is not None:
            data[self.dst_pos_grid_key] = pos_grid

        for key, reduce in self.iter_keys(data, self.reduce):
            if key == self.pos_key:
                continue

            tensor = data[key]
            if reduce is None:
                reduce = "mean" if tensor.is_floating_point() else "first"
            data[key] = _reduce_voxels(tensor, reduce, cluster, perm)

        if self.dst_inverse_key is not None:
            prior = data.get(self.dst_inverse_key)
            data[self.dst_inverse_key] = cluster if prior is None else cluster[prior]

        return data
