r"""Potential-driven sphere voting for large-scale point cloud segmentation.

The scene is covered by radius-defined spheres centered where the cloud has been seen the least, tracked by a
coarse grid of potentials; each sphere's softmax predictions are blended into the running per-point scores by
an exponential moving average until every region has been covered about `num_votes` times.
"""

import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor
from torch_geometric.utils import scatter
from tqdm import tqdm

from torch_pointcloud.ops.voxelization import voxel_grid_fnv
from torch_pointcloud.utils.data import DataKeys, collate
from torch_pointcloud.utils.types import KeyCollection

from ._utils import apply_transform, check_batch_alignment, index_select_dict, split_clouds
from .inferer import Inferer


def _next_sphere(
    pos_b: Tensor,
    coarse_pos: Tensor,
    potentials: Tensor,
    rng: Optional[torch.Generator],
    radius: float,
    jitter: float,
) -> Tuple[Tensor, Tensor]:
    """Draw the next center, raise the potentials it covers and return its point indices and the center."""
    radius_sq = radius**2
    center = coarse_pos[int(potentials.argmin().item())]
    if jitter > 0.0:
        noise = torch.randn(center.shape, generator=rng, device=center.device, dtype=center.dtype) * jitter
        center = center + noise.clamp(-radius / 2.0, radius / 2.0)

    coarse_d_sq = (coarse_pos - center).square().sum(dim=-1)
    covered = coarse_d_sq < radius_sq
    potentials[covered] += (1.0 - coarse_d_sq[covered] / radius_sq).square()
    return torch.where((pos_b - center).square().sum(dim=-1) < radius_sq)[0], center


@torch.no_grad()
def potential_sphere_segmentation_inference(
    data: Dict[str, Any],
    *,
    predictor: Callable[[Dict[str, Any]], Tensor],
    radius: float,
    num_votes: float = 10.0,
    potential_size: Optional[float] = None,
    jitter: Optional[float] = None,
    inner_ratio: float = 0.7,
    ema_smoothing: float = 0.95,
    sw_batch_size: int = 1,
    transform: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    pos_key: str = DataKeys.POS,
    batch_key: str = DataKeys.BATCH,
    inverse_key: Optional[str] = None,
    progress: bool = False,
    seed: Optional[int] = None,
    cloud_keys: KeyCollection = (),
) -> Tensor:
    r"""Potential-driven sphere voting for large-scale point cloud segmentation.

    The scene is covered by spheres of radius $r$ whose centers are chosen where the cloud has been seen the
    least: a coarse grid of *potentials* (one scalar per `potential_size` cell, initialized with a small random
    value) tracks coverage, each sphere is centered on the cell with the lowest potential (plus a Gaussian
    jitter) and raises the potentials of the cells it covers by the Tukey window $(1 - d^2 / r^2)^2$. The
    predictor runs on every sphere and its softmax probabilities are blended into the running per-point
    scores by an exponential moving average, restricted to the points within `inner_ratio` $\cdot r$ of the
    center where the sphere's context is complete. The loop stops once every cell's potential reaches
    `num_votes`, so each region has been predicted about that many times.

    This is the test protocol of :arxiv: [KPConv: Flexible and Deformable Convolution for Point Clouds](https://arxiv.org/abs/1904.08889) (Thomas et al., 2019) (radius-defined input
    spheres, `test_smooth` EMA, potential sampling), and it composes with any model that consumes a packed
    sphere: the per-sphere `transform` sees the centered sphere dict and can add the reference's stochastic
    test-time augmentation and the model's feature stack. Points that no sphere reaches keep all-zero
    scores.

    Args:
        data: Dict of per-point tensors. Must contain `pos` (shape $(N, D)$) and `batch` (shape $(N,)$);
            extra per-point tensors are sliced to the active sphere automatically.
        predictor: Callable mapping a packed sphere dict to per-point logits of shape $(M, C)$.
        radius: Sphere radius, in the units of `pos`.
        num_votes: Potential threshold ending the loop, i.e. the number of times every region is covered
            (KPConv reports its numbers at the first multiple of $10$).
        potential_size: Cell size of the coarse potential grid. Defaults to `radius / 10`.
        jitter: Standard deviation of the Gaussian jitter added to each sphere center, clipped at
            `radius / 2`. Defaults to `radius / 10`; `0` disables it.
        inner_ratio: Fraction of `radius` inside which the sphere's predictions are kept.
        ema_smoothing: EMA factor $\alpha \in [0, 1)$ of the score update
            $\text{new} = \alpha \cdot \text{old} + (1 - \alpha) \cdot \text{softmax}(\text{logits})$.
        sw_batch_size: Number of spheres packed into one predictor call. Centers are still drawn one at a
            time with the potentials updated in between, as the reference sampler does.
        transform: Optional per-sphere callable applied to the centered sphere dict before the predictor.
            The transform must keep positions centered on the sphere (the `inner_ratio` mask is evaluated on
            the transformed positions, as the reference does). If it changes the row count (pad, voxelize, ...)
            it must record a source-to-predictor index map under `inverse_key` so the inferer can gather
            predictions and the mask back to the sphere's points.
        pos_key: Dict key for the position tensor.
        batch_key: Dict key for the per-point batch index.
        inverse_key: Dict key under which a row-altering `transform` records a source-to-predictor long index
            map of shape $(N_\text{sphere},)$ with values in $[0, N_\text{predictor})$. Any scene-level value at
            this key is dropped before `transform` runs, and the map is popped before the predictor is called.
            Leave `None` when the transform preserves row count.
        progress: If `True`, show a `tqdm` progress bar per batch element.
        seed: RNG seed for the initial potentials and the center jitter. `None` draws from the global generator, so
            `torch.manual_seed` seeds the inferer together with the transforms.
        cloud_keys: Keys of per-cloud tensors of shape $(B, \ldots)$, such as a one-hot `category`. Every sphere of
            cloud $b$ gets row $b$, of shape $(1, \ldots)$, which collation concatenates once per sphere.

    Returns:
        Per-point score tensor of shape $(N, C)$: the EMA of softmax probabilities over the spheres covering
        each point; points no sphere reaches keep all-zero scores. An empty scene ($N = 0$) returns a
        $(0, 0)$ tensor: the predictor is never called, so the channel count cannot be inferred.
    """
    if pos_key not in data:
        raise KeyError(f"`data` is missing the required key {pos_key!r}.")
    if batch_key not in data:
        raise KeyError(f"`data` is missing the required key {batch_key!r}.")
    if radius <= 0.0:
        raise ValueError(f"`radius` must be > 0, got {radius}.")
    if num_votes <= 0.0:
        raise ValueError(f"`num_votes` must be > 0, got {num_votes}.")
    if potential_size is not None and potential_size <= 0.0:
        raise ValueError(f"`potential_size` must be > 0, got {potential_size}.")
    if jitter is not None and jitter < 0.0:
        raise ValueError(f"`jitter` must be >= 0, got {jitter}.")
    if not 0.0 < inner_ratio <= 1.0:
        raise ValueError(f"`inner_ratio` must be in (0, 1], got {inner_ratio}.")
    if not 0.0 <= ema_smoothing < 1.0:
        raise ValueError(f"`ema_smoothing` must be in [0, 1), got {ema_smoothing}.")
    if sw_batch_size < 1:
        raise ValueError(f"`sw_batch_size` must be >= 1, got {sw_batch_size}.")

    potential_size = potential_size if potential_size is not None else radius / 10.0
    jitter = jitter if jitter is not None else radius / 10.0

    pos = data[pos_key]
    batch = data[batch_key]
    check_batch_alignment(pos, batch, pos_key, batch_key)
    device = pos.device
    n = pos.size(0)
    inner_sq = (inner_ratio * radius) ** 2

    rng = None if seed is None else torch.Generator(device=device).manual_seed(int(seed))

    output: Optional[Tensor] = None
    for b, idx_b, data_b in split_clouds(data, cloud_keys=cloud_keys, pos_key=pos_key, batch_key=batch_key):
        n_b = int(idx_b.numel())
        pos_b = data_b[pos_key]

        _, cell = voxel_grid_fnv(pos_b, potential_size, return_inverse=True)
        coarse_pos = scatter(pos_b, cell, dim=0, reduce="mean")
        potentials = torch.rand(coarse_pos.size(0), generator=rng, device=device, dtype=pos.dtype) * 1e-3

        scores_b: Optional[Tensor] = None
        with tqdm(desc=f"batch {int(b)}", leave=False, disable=not progress) as pbar:
            while float(potentials.min().item()) < num_votes:
                spheres: List[Dict[str, Any]] = []
                sphere_idx: List[Tensor] = []
                inverse_maps: List[Optional[Tensor]] = []
                for _ in range(sw_batch_size):
                    if float(potentials.min().item()) >= num_votes:
                        break

                    idx, center = _next_sphere(pos_b, coarse_pos, potentials, rng, radius, jitter)
                    if idx.numel() < 2:
                        continue

                    sphere = index_select_dict(data_b, idx, n_b)
                    sphere[pos_key] = sphere[pos_key] - center
                    sphere, inverse_map = apply_transform(sphere, transform, pos_key=pos_key, inverse_key=inverse_key)

                    spheres.append(sphere)
                    sphere_idx.append(idx)
                    inverse_maps.append(inverse_map)

                if not spheres:
                    continue

                packed = collate(spheres, batch_from=pos_key, batch_key=batch_key)
                probs = torch.softmax(predictor(packed).to(device), dim=-1)
                if scores_b is None:
                    scores_b = torch.zeros(n_b, int(probs.size(-1)), device=device, dtype=probs.dtype)

                offset = 0
                for sphere, idx, inverse_map in zip(spheres, sphere_idx, inverse_maps):
                    count = int(sphere[pos_key].size(0))
                    sphere_probs = probs[offset : offset + count]
                    offset += count
                    inner = sphere[pos_key].square().sum(dim=-1) < inner_sq
                    if inverse_map is not None:
                        sphere_probs = sphere_probs[inverse_map]
                        inner = inner[inverse_map]
                    rows = idx[inner]
                    scores_b[rows] = ema_smoothing * scores_b[rows] + (1.0 - ema_smoothing) * (
                        sphere_probs[inner].to(scores_b.dtype)
                    )

                pbar.update(len(spheres))
                pbar.set_postfix({"min_potential": f"{float(potentials.min().item()):.2f}"})

        if scores_b is None:
            if n_b > 0:
                raise ValueError(
                    f"No sphere with at least 2 points was drawn for batch element {int(b)} (radius={radius}), so "
                    "its scores would silently stay all-zero. Increase `radius` or check the scale of `pos`."
                )

            continue

        if output is None:
            output = torch.zeros(n, int(scores_b.size(1)), device=device, dtype=scores_b.dtype)

        output[idx_b] = scores_b

    if output is None:
        if n > 0:
            raise ValueError(
                f"No sphere with at least 2 points was drawn for any batch element (radius={radius}), so the "
                "class count is unknown. Increase `radius` or check the scale of `pos`."
            )

        return pos.new_zeros((0, 0))
    return output


class PotentialSphereSegmentationInferer(Inferer[Tensor]):
    r"""Potential-driven sphere voting inferer for large-scale point cloud segmentation.

    Covers the scene with radius-defined spheres centered where a coarse potential grid is lowest and blends
    each sphere's softmax predictions into the running per-point scores by an exponential moving average,
    until every region has been covered about `num_votes` times.

    All parameters are forwarded verbatim to `potential_sphere_segmentation_inference`, except `seed`, which is
    offset by the number of calls the instance has made: repeated calls (e.g. `TTASegmentationInferer` votes)
    draw different random numbers, and a fresh instance replays the same sequence.

    Example:
        ```python
        import torch

        import torch_pointcloud as tp
        from torch_pointcloud.inferers import PotentialSphereSegmentationInferer

        model = tp.create_model("pointnet.s3dis-area5").eval()
        room = {"pos": torch.rand(4096, 3) * 3, "x": torch.rand(4096, 9), "batch": torch.zeros(4096, dtype=torch.long)}

        inferer = PotentialSphereSegmentationInferer(radius=1.5, num_votes=10.0)
        probs = inferer(room, predictor=lambda d: model(d["x"], d["pos"], d["batch"]))
        ```
    """

    def __init__(
        self,
        radius: float,
        num_votes: float = 10.0,
        potential_size: Optional[float] = None,
        jitter: Optional[float] = None,
        inner_ratio: float = 0.7,
        ema_smoothing: float = 0.95,
        sw_batch_size: int = 1,
        transform: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        pos_key: str = DataKeys.POS,
        batch_key: str = DataKeys.BATCH,
        inverse_key: Optional[str] = None,
        progress: bool = False,
        seed: Optional[int] = None,
        cloud_keys: KeyCollection = (),
    ) -> None:
        self.radius = radius
        self.num_votes = num_votes
        self.potential_size = potential_size
        self.jitter = jitter
        self.inner_ratio = inner_ratio
        self.ema_smoothing = ema_smoothing
        self.sw_batch_size = sw_batch_size
        self.transform = transform
        self.pos_key = pos_key
        self.batch_key = batch_key
        self.inverse_key = inverse_key
        self.progress = progress
        self.seed = seed
        self.cloud_keys = cloud_keys
        self._num_calls = 0

    def forward(
        self,
        data: Dict[str, Any],
        predictor: Callable[[Dict[str, Any]], Tensor],
    ) -> Tensor:
        seed = None if self.seed is None else self.seed + self._num_calls
        self._num_calls += 1
        return potential_sphere_segmentation_inference(
            data,
            predictor=predictor,
            radius=self.radius,
            num_votes=self.num_votes,
            potential_size=self.potential_size,
            jitter=self.jitter,
            inner_ratio=self.inner_ratio,
            ema_smoothing=self.ema_smoothing,
            sw_batch_size=self.sw_batch_size,
            transform=self.transform,
            pos_key=self.pos_key,
            batch_key=self.batch_key,
            inverse_key=self.inverse_key,
            progress=self.progress,
            seed=seed,
            cloud_keys=self.cloud_keys,
        )


class PotentialSphereInferer(PotentialSphereSegmentationInferer):
    """Deprecated alias of `PotentialSphereSegmentationInferer`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        warnings.warn(
            "`PotentialSphereInferer` is deprecated and will be removed in a future release; use "
            "`PotentialSphereSegmentationInferer` instead.",
            FutureWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)


def potential_sphere_inference(*args: Any, **kwargs: Any) -> Tensor:
    """Deprecated alias of `potential_sphere_segmentation_inference`."""
    warnings.warn(
        "`potential_sphere_inference` is deprecated and will be removed in a future release; use "
        "`potential_sphere_segmentation_inference` instead.",
        FutureWarning,
        stacklevel=2,
    )
    return potential_sphere_segmentation_inference(*args, **kwargs)
