"""SoftGroup soft grouping and top-down refinement for instance segmentation.

{{ paper("2203.01509") }}
"""

import math
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Sequence, Tuple, TypedDict, Union

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import MLP
from torch_geometric.utils import scatter

import torch_pointcloud.transforms as T
from torch_pointcloud.datasets.scannet import SCANNET20_CLASSES
from torch_pointcloud.models._base import InstanceSegmentationModel
from torch_pointcloud.models._registry import WeightsDict, register_model
from torch_pointcloud.models.spformer_unet import SPFormerUNetDecoder, SPFormerUNetEncoder
from torch_pointcloud.ops.cluster import region_grow
from torch_pointcloud.ops.voxelization import sparse_voxelize
from torch_pointcloud.utils.conversion import ensure_tuple, ensure_tuple_size
from torch_pointcloud.utils.data import DataKeys, offset_index
from torch_pointcloud.utils.types import InstanceSegmentation3D

if TYPE_CHECKING:
    from spconv.pytorch import SparseConvTensor


class SoftGroupOutput(TypedDict):
    r"""Raw SoftGroup output for a batch of $N$ points, $C$ proposals of $P$ (proposal, point) pairs and $K$ classes.

    Attributes:
        semantic_logits: Per-point semantic logits, shape $(N, S)$.
        offsets: Per-point offset to the center of its instance, shape $(N, 3)$.
        proposal_index: Proposal and point index of every point of a proposal, shape $(2, P)$, sorted by proposal.
        proposal_batch: Scene index of every proposal, shape $(C,)$.
        class_logits: Per-proposal class logits with a trailing no-object slot, shape $(C, K + 1)$.
        iou_scores: Per-proposal, per-class predicted mask IoU, shape $(C, K + 1)$.
        mask_logits: Per-class mask logit of every (proposal, point) pair, shape $(P, K + 1)$.
    """

    semantic_logits: Tensor
    offsets: Tensor
    proposal_index: Tensor
    proposal_batch: Tensor
    class_logits: Tensor
    iou_scores: Tensor
    mask_logits: Tensor


def proposal_grid(pos: Tensor, proposal: Tensor, num_proposals: int, size: int, scale: float) -> Tensor:
    r"""Integer coordinates of the points of every proposal in a grid of `size` cells per side, fitted to the proposal.

    A proposal is scaled to fill the grid along its longest side, at most by `scale`, and shifted to start at the
    origin, so every coordinate lies in $[0, \text{size})$. The scale filling the grid is lowered by a margin of
    $2 \cdot 10^{-4}$ times `scale`, so the grid does not depend on the unit of the positions.

    Args:
        pos: Position of every (proposal, point) pair, shape $(P, 3)$.
        proposal: Proposal of every pair, shape $(P,)$, in $[0, C)$; every proposal holds a pair.
        num_proposals: Number of proposals $C$.
        size: Number of grid cells per side.
        scale: Largest scale applied to the positions, in cells per unit.

    Returns:
        The grid coordinates of every pair, shape $(P, 3)$, long.

    Shape:
        - pos: $(P, 3)$
        - proposal: $(P,)$
        - output: $(P, 3)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.models.softgroup import proposal_grid
        >>> pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [5.0, 5.0, 5.0], [5.15, 5.0, 5.0]])
        >>> proposal_grid(pos, torch.tensor([0, 0, 1, 1]), 2, size=4, scale=10.0).tolist()
        [[0, 0, 0], [3, 1, 0], [0, 0, 0], [1, 0, 0]]

        ```
    """
    lo = scatter(pos, proposal, dim=0, dim_size=num_proposals, reduce="min")
    hi = scatter(pos, proposal, dim=0, dim_size=num_proposals, reduce="max")
    proposal_scale = (1 / ((hi - lo) / size).max(dim=1).values - 2e-4 * scale).clamp(max=scale)
    grid = pos * proposal_scale[proposal, None] - (lo * proposal_scale[:, None])[proposal]
    # Positions far from the origin round past the margin.
    return grid.long().clamp(0, size - 1)


class SoftGroupInstanceSegmentation(InstanceSegmentationModel):
    r"""SoftGroup: soft semantic grouping of shifted points, then top-down refinement of the proposals.

    Reference: :github: [thangvubk/SoftGroup](https://github.com/thangvubk/SoftGroup).
    The SPFormer sparse U-Net (`SPFormerUNetEncoder` and `SPFormerUNetDecoder`) encodes the voxels; the voxel features
    are gathered back to the points, where a semantic head and an offset head (to the center of the point's instance)
    predict. For every semantic class but the `stuff_classes`, the points whose probability of that class exceeds
    `score_threshold` (a point may join several classes, the soft grouping) are shifted by their offset and grown into
    regions by `ops.cluster.region_grow` with the link radius `radius`; regions smaller than `cluster_size_ratio`
    times the class's typical instance size (`class_num_points`) are dropped. Every remaining region is a proposal:
    its points are voxelized into a grid of `proposal_grid_size` cells per side fitted to it (`proposal_grid`), and a
    small U-Net predicts the proposal's class, a per-class mask IoU and a per-class mask logit for each of its points.

    `forward` takes the voxelized scenes (`x`, `pos_grid` and the voxel `batch`) and three per-point tensors:
    `origin_pos`, the positions of the points before voxelization in the units of `radius` (meters for the registered
    checkpoints), `inverse`, the voxel row of every point within its scene, and `batch_inverse`, the scene of every
    point. Collating with `cat_keys=[DataKeys.INVERSE]` produces `batch_inverse`.

    Args:
        in_channels: Number of input voxel feature channels.
        num_classes: Number of instance classes $K$.
        num_semantic_classes: Number of semantic classes $S$ of the point-wise head.
        channels: Per-level U-Net channel widths, deepest level last.
        depths: Residual blocks per U-Net level; an `int` is broadcast to every level.
        stem_kernel_size: Kernel size of the submanifold stem convolution.
        spatial_padding: Padding (in voxels) added to the inferred spatial shape.
        act: U-Net activation passed to `create_act`.
        act_kwargs: Extra keyword arguments for the U-Net activation.
        norm: U-Net normalization passed to `create_norm`.
        norm_kwargs: Extra keyword arguments for the U-Net and head normalizations (e.g. `eps`, `momentum`).
        refine_channels: Per-level channel widths of the proposal U-Net, `channels[0]` first.
        stuff_classes: Semantic classes never grouped into proposals (e.g. wall and floor).
        class_num_points: Typical number of points of an instance of every semantic class, $-1$ where unknown.
        cluster_size_ratio: Smallest region kept, as a fraction of `class_num_points`, or as a number of points for
            the classes of unknown size.
        score_threshold: Semantic probability above which a point is grouped for a class.
        radius: Link radius of the region growing, in the units of `origin_pos`.
        max_num_neighbors: Number of links of a point, the first points within `radius` in index order.
        min_points: Smallest number of points of a class in a scene for its regions to be grown there.
        proposal_grid_size: Number of grid cells per side of a proposal's voxelization.
        proposal_scale: Largest scale of a proposal's voxelization, in cells per unit of `origin_pos`.
        class_score_threshold: Class probability above which `decode` keeps a (proposal, class) pair.
        mask_threshold: Mask logit above which `decode` keeps a point of a proposal's mask.

    Shape:
        - Input: voxel features $(V, \text{in\_channels})$, voxel grid coordinates $(V, 3)$, voxel batch $(V,)$, point
          positions $(N, 3)$, point-to-voxel `inverse` $(N,)$ and point batch $(N,)$.
        - Output: `SoftGroupOutput`, decoded by `decode` into sparse point masks (`InstanceSegmentation3D`).
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_semantic_classes: int,
        *,
        channels: Sequence[int] = (32, 64, 96, 128, 160, 192, 224),
        depths: Union[int, Sequence[int]] = 2,
        stem_kernel_size: int = 3,
        spatial_padding: int = 96,
        act: Union[str, Callable, None] = "relu",
        act_kwargs: Optional[Dict[str, Any]] = None,
        norm: Union[str, Callable, None] = "batch_norm",
        norm_kwargs: Optional[Dict[str, Any]] = None,
        refine_channels: Sequence[int] = (32, 64),
        stuff_classes: Sequence[int] = (),
        class_num_points: Optional[Sequence[float]] = None,
        cluster_size_ratio: float = 0.05,
        score_threshold: float = 0.2,
        radius: float = 0.04,
        max_num_neighbors: int = 1000,
        min_points: int = 100,
        proposal_grid_size: int = 20,
        proposal_scale: float = 50.0,
        class_score_threshold: float = 0.001,
        mask_threshold: float = -0.5,
    ) -> None:
        if class_num_points is not None and len(class_num_points) != num_semantic_classes:
            raise ValueError(
                f"`class_num_points` must hold one value per semantic class, got {len(class_num_points)} for "
                f"{num_semantic_classes} classes."
            )

        super().__init__(in_channels=in_channels, num_classes=num_classes)
        self.num_semantic_classes = num_semantic_classes
        self.channels = ensure_tuple(channels)
        self.depths = ensure_tuple_size(depths, size=len(self.channels), extra_msg="`depths` must match `channels`.")
        self.stem_kernel_size = stem_kernel_size
        self.spatial_padding = spatial_padding
        self.act = act
        self.act_kwargs = act_kwargs
        self.norm = norm
        self.norm_kwargs = norm_kwargs
        self.refine_channels = ensure_tuple(refine_channels)
        self.stuff_classes = ensure_tuple(stuff_classes)
        self.class_num_points = ensure_tuple(class_num_points or [-1.0] * num_semantic_classes)
        self.cluster_size_ratio = cluster_size_ratio
        self.score_threshold = score_threshold
        self.radius = radius
        self.max_num_neighbors = max_num_neighbors
        self.min_points = min_points
        self.proposal_grid_size = proposal_grid_size
        self.proposal_scale = proposal_scale
        self.class_score_threshold = class_score_threshold
        self.mask_threshold = mask_threshold

        self.encoder = SPFormerUNetEncoder(
            in_channels,
            self.channels,
            self.depths,
            stem_kernel_size=stem_kernel_size,
            spatial_padding=spatial_padding,
            act=act,
            act_kwargs=act_kwargs,
            norm=norm,
            norm_kwargs=norm_kwargs,
        )
        self.decoder = SPFormerUNetDecoder(
            self.channels,
            self.depths,
            act=act,
            act_kwargs=act_kwargs,
            norm=norm,
            norm_kwargs=norm_kwargs,
        )
        width = self.num_features
        self.semantic_head = MLP([width, width, num_semantic_classes], act="relu", norm=norm, norm_kwargs=norm_kwargs)
        self.offset_head = MLP([width, width, 3], act="relu", norm=norm, norm_kwargs=norm_kwargs)
        self.refine_encoder = SPFormerUNetEncoder(
            width,
            self.refine_channels,
            self.depths[0],
            stem_kernel_size=None,
            spatial_padding=spatial_padding,
            act=act,
            act_kwargs=act_kwargs,
            norm=norm,
            norm_kwargs=norm_kwargs,
        )
        self.refine_decoder = SPFormerUNetDecoder(
            self.refine_channels,
            self.depths[0],
            act=act,
            act_kwargs=act_kwargs,
            norm=norm,
            norm_kwargs=norm_kwargs,
        )
        self.head = self.configure_head()
        self.mask_head = self.configure_mask_head()
        self.iou_head = self.configure_iou_head()

    def configure_head(self) -> nn.Module:
        """Build the proposal class head for the current `num_classes`, with the trailing no-object slot."""
        return nn.Linear(self.num_features, self.num_classes + 1)

    def configure_mask_head(self) -> nn.Module:
        """Build the per-class mask head of the proposal voxels for the current `num_classes`."""
        return MLP([self.num_features, self.num_features, self.num_classes + 1], act="relu", norm=None)

    def configure_iou_head(self) -> nn.Module:
        """Build the per-class mask IoU head of the proposals for the current `num_classes`."""
        return nn.Linear(self.num_features, self.num_classes + 1)

    @property
    def num_features(self) -> int:
        """Channel count $C$ of the point features entering the heads."""
        return self.channels[0]

    def reset_classifier(self, num_classes: int) -> None:
        """Rebuild the proposal class, mask and IoU heads for `num_classes` classes; the grouping stays."""
        if num_classes < 1:
            raise ValueError(f"An instance segmentation model needs at least one class, got num_classes={num_classes}.")

        self.num_classes = num_classes
        self.head = self.configure_head()
        self.mask_head = self.configure_mask_head()
        self.iou_head = self.configure_iou_head()

    def forward_features(
        self, x: Tensor, pos_grid: Tensor, batch: Tensor, inverse: Tensor, batch_inverse: Tensor
    ) -> Tensor:
        r"""Encode the voxels and gather their features back to the points.

        Args:
            x: Voxel features, shape $(V, C_\text{in})$.
            pos_grid: Voxel grid coordinates, shape $(V, 3)$.
            batch: Voxel batch index, shape $(V,)$.
            inverse: Voxel row of every point within its scene, shape $(N,)$.
            batch_inverse: Scene index of every point, shape $(N,)$.

        Returns:
            The point features, shape $(N, C)$.
        """
        bottleneck, skips = self.encoder(x, pos_grid, batch, return_intermediates=True)
        sparse_x: "SparseConvTensor" = self.decoder(bottleneck, skips)
        return sparse_x.features[offset_index(inverse, batch_inverse, batch)]

    def group(self, semantic_logits: Tensor, offsets: Tensor, pos: Tensor, batch: Tensor) -> Tuple[Tensor, Tensor]:
        r"""Group the shifted points of every class into proposals.

        Args:
            semantic_logits: Per-point semantic logits, shape $(N, S)$.
            offsets: Per-point offsets to the instance centers, shape $(N, 3)$.
            pos: Point positions, shape $(N, 3)$.
            batch: Scene index of every point, shape $(N,)$, sorted.

        Returns:
            The proposal and point index of every point of a proposal $(2, P)$, sorted by proposal, and the scene index
            of every proposal $(C,)$. Proposals are numbered class by class, in the order of their first point.
        """
        probs = semantic_logits.softmax(dim=-1)
        shifted = pos + offsets
        proposals, points = [], []
        num_proposals = 0
        for semantic_class in range(self.num_semantic_classes):
            if semantic_class in self.stuff_classes:
                continue

            index = (probs[:, semantic_class] > self.score_threshold).nonzero().view(-1)
            counts = torch.bincount(batch[index])
            index = index[counts[batch[index]] >= self.min_points]
            if index.numel() == 0:
                continue

            num_points = self.class_num_points[semantic_class]
            min_size = self.cluster_size_ratio * num_points if num_points > 0 else self.cluster_size_ratio
            region = region_grow(
                shifted[index],
                self.radius,
                batch[index],
                max_num_neighbors=self.max_num_neighbors,
                min_cluster_size=math.ceil(min_size),
            )
            kept = region >= 0
            proposals.append(region[kept] + num_proposals)
            points.append(index[kept])
            num_proposals += int(region.max()) + 1
        proposal_index = torch.stack([torch.cat(proposals), torch.cat(points)]) if proposals else pos.new_zeros(2, 0)
        order = torch.argsort(proposal_index[0], stable=True)
        proposal_index = proposal_index[:, order].long()
        proposal_batch = scatter(
            batch[proposal_index[1]], proposal_index[0], dim=0, dim_size=num_proposals, reduce="max"
        )
        return proposal_index, proposal_batch

    def refine(self, x: Tensor, pos: Tensor, proposal_index: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        r"""Predict the class, mask IoU and per-point mask of every proposal from its voxelized points.

        Args:
            x: Point features, shape $(N, C)$.
            pos: Point positions, shape $(N, 3)$.
            proposal_index: Proposal and point index of every point of a proposal, shape $(2, P)$.

        Returns:
            The class logits $(C, K + 1)$, the mask IoUs $(C, K + 1)$ and the mask logits of every pair $(P, K + 1)$.
        """
        proposal, point = proposal_index
        num_proposals = int(proposal.max()) + 1 if proposal.numel() else 0
        grid = proposal_grid(pos[point], proposal, num_proposals, self.proposal_grid_size, self.proposal_scale)
        features, voxel_grid, voxel_proposal, voxel = sparse_voxelize(
            x[point],
            grid,
            proposal,
            voxel_size=1.0,
            reduce="mean",
            return_inverse=True,
            origin="grid",
        )
        bottleneck, skips = self.refine_encoder(features, voxel_grid, voxel_proposal, return_intermediates=True)
        voxel_features = self.refine_decoder(bottleneck, skips).features
        pooled = scatter(voxel_features, voxel_proposal, dim=0, dim_size=num_proposals, reduce="mean")
        return self.head(pooled), self.iou_head(pooled), self.mask_head(voxel_features)[voxel]

    def forward_head(self, x: Tensor, pos: Tensor, batch: Tensor) -> SoftGroupOutput:
        r"""Predict the point semantics and offsets, group the points into proposals and refine them.

        Args:
            x: Point features, shape $(N, C)$.
            pos: Point positions, shape $(N, 3)$.
            batch: Scene index of every point, shape $(N,)$, sorted.

        Returns:
            The `SoftGroupOutput` of the batch.
        """
        semantic_logits = self.semantic_head(x)
        offsets = self.offset_head(x)
        proposal_index, proposal_batch = self.group(semantic_logits.detach(), offsets.detach(), pos, batch)
        if proposal_index.shape[1] > 0:
            class_logits, iou_scores, mask_logits = self.refine(x, pos, proposal_index)
        else:
            class_logits = iou_scores = x.new_zeros(0, self.num_classes + 1)
            mask_logits = x.new_zeros(0, self.num_classes + 1)
        return {
            "semantic_logits": semantic_logits,
            "offsets": offsets,
            "proposal_index": proposal_index,
            "proposal_batch": proposal_batch,
            "class_logits": class_logits,
            "iou_scores": iou_scores,
            "mask_logits": mask_logits,
        }

    def forward(
        self,
        x: Tensor,
        pos_grid: Tensor,
        batch: Tensor,
        origin_pos: Tensor,
        inverse: Tensor,
        batch_inverse: Tensor,
    ) -> SoftGroupOutput:
        features = self.forward_features(x, pos_grid, batch, inverse, batch_inverse)
        return self.forward_head(features, origin_pos, batch_inverse)

    @torch.no_grad()
    def decode(self, output: SoftGroupOutput) -> InstanceSegmentation3D:
        r"""Decode the raw output into one instance per (proposal, class) pair of a confident class.

        A pair is kept when its class probability exceeds `class_score_threshold`; its score is the class probability
        times the predicted mask IoU (clamped to $[0, 1]$), and its mask the points of the proposal whose mask logit
        of the class exceeds `mask_threshold`.

        Args:
            output: The `forward` output.

        Returns:
            The packed instances: `mask_index` $(2, M)$, the (instance, point) pairs of their masks over the points of
            the batch, sorted by instance, then `labels`, `scores` and `batch` $(K,)$, class by class.
        """
        proposal, point = output["proposal_index"]
        probs = output["class_logits"].softmax(dim=-1)[:, :-1]
        iou = output["iou_scores"][:, :-1].clamp(0, 1)
        kept = probs > self.class_score_threshold
        label, kept_proposal = kept.T.nonzero(as_tuple=True)
        instance_of = torch.zeros_like(kept, dtype=torch.long)
        instance_of[kept_proposal, label] = torch.arange(label.numel(), device=label.device)

        in_mask = kept[proposal] & (output["mask_logits"][:, :-1] > self.mask_threshold)
        pair, pair_label = in_mask.nonzero(as_tuple=True)
        instance = instance_of[proposal[pair], pair_label]
        order = torch.argsort(instance, stable=True)
        return {
            "mask_index": torch.stack([instance[order], point[pair][order]]),
            "labels": label,
            "scores": probs[kept_proposal, label] * iou[kept_proposal, label],
            "batch": output["proposal_batch"][kept_proposal],
        }


@register_model(
    "softgroup.scannet.thang-vu",
    task="instance-segmentation",
    input_keys=("x", "pos_grid", "batch", "origin_pos", "inverse", "batch_inverse"),
    weights=WeightsDict(
        url="hf://torch-pointcloud/softgroup.scannet.thang-vu/resolve/aff4c9012b0547789c81f51f7843ef941d2fa053/model.safetensors",
        dataset="scannet",
        metrics={"mAP": 46.06, "mAP@0.5": 67.58, "mAP@0.25": 79.41},
        classes=SCANNET20_CLASSES[2:],
        author="thang-vu",
        license="MIT",
    ),
    transform=T.Compose(
        [
            T.Relabel(keys=DataKeys.SEGMENT, labels=range(3, 21), default=-1, allow_missing_keys=True),
            T.Normalize(keys=DataKeys.COLOR, mean=[127.5, 127.5, 127.5], std=[127.5, 127.5, 127.5]),
            T.Shift(keys=DataKeys.POS, method="centroid"),
            # The authors test on scenes turned by 0.35 pi about the vertical axis, which matches their checkpoint.
            T.Rotate(keys=DataKeys.POS, angle=63.0),
            # The centered point positions, which the points are grouped on.
            T.CopyItems(keys=DataKeys.POS, dst_keys=DataKeys.ORIGIN_POS),
            T.Cat(keys=[DataKeys.COLOR, DataKeys.POS], dst_key=DataKeys.X, dim=1),
            # 2 cm voxels: the grid is the scaled positions, floored from their minimum. The labels stay per point.
            T.Scale(keys=DataKeys.POS, scale=50.0),
            T.Shift(keys=DataKeys.POS, method="min"),
            T.Voxelize(
                pos_key=DataKeys.POS,
                pos_reduce="grid",
                dst_pos_grid_key=DataKeys.POS_GRID,
                keys=DataKeys.X,
                size=1.0,
                dst_inverse_key=DataKeys.INVERSE,
            ),
        ]
    ),
    hparams=dict(
        in_channels=6,
        num_classes=18,
        num_semantic_classes=20,
        channels=[32, 64, 96, 128, 160, 192, 224],
        depths=2,
        norm_kwargs=dict(eps=1e-4, momentum=0.1),
        stuff_classes=[0, 1],
        class_num_points=[
            -1,
            -1,
            3917,
            12056,
            2303,
            8331,
            3948,
            3166,
            5629,
            11719,
            1003,
            3317,
            4912,
            10221,
            3889,
            4136,
            2120,
            945,
            3967,
            2589,
        ],
        cluster_size_ratio=0.05,
        score_threshold=0.2,
        radius=0.04,
        max_num_neighbors=1000,
        min_points=100,
        proposal_grid_size=20,
        proposal_scale=50.0,
        class_score_threshold=0.001,
        mask_threshold=-0.5,
    ),
)
def softgroup_scannet(**hparams: Any) -> SoftGroupInstanceSegmentation:
    return SoftGroupInstanceSegmentation(**hparams)
