"""Shared type aliases, `TypedDict` definitions, and enums used across the package."""

from enum import Enum
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Sequence, Tuple, TypedDict, TypeVar, Union

from torch import Tensor
from typing_extensions import NotRequired

PathLike = Union[str, Path]

T = TypeVar("T", bound=Any)

# Tuple of two elements of type T
Tuple2d = Tuple[T, T]

# Collection of single and sequential values (e.g. a float or a list of floats)
ValueCollection = Union[T, Sequence[T]]
# Collection of keys used in dict-based transforms (e.g. a string or a list of strings)
KeyCollection = ValueCollection[str]

# Optional tensor (torch.Tensor or None)
OptTensor = Union[Tensor, None]

# Pair of tensors
PairTensor = Tuple2d[Tensor]
PairOptTensor = Tuple2d[OptTensor]


class Boxes3D(TypedDict):
    r"""Packed 3D boxes with class and scene indices (e.g. detection ground truth, PyG batch layout).

    Attributes:
        boxes: Boxes $(N, 7)$ of $(c_x, c_y, c_z, d_x, d_y, d_z, \theta)$.
        labels: Per-box class, shape $(N,)$.
        batch: Per-box scene index, shape $(N,)$.
        ignore_mask: Per-box ignore mask, shape $(N,)$.
    """

    boxes: Tensor
    labels: Tensor
    batch: Tensor
    ignore_mask: NotRequired[Tensor]


class Detection3D(Boxes3D):
    r"""Packed 3D detections: `Boxes3D` plus a per-box confidence score (a model's `decode` output).

    Attributes:
        boxes: Boxes $(N, 7)$ of $(c_x, c_y, c_z, d_x, d_y, d_z, \theta)$.
        labels: Per-box class, shape $(N,)$.
        batch: Per-box scene index, shape $(N,)$.
        ignore_mask: Per-box ignore mask, shape $(N,)$.
        scores: Per-box confidence score, shape $(N,)$.
        class_scores: Per-box final score of every class, shape $(N, C)$, emitted by detectors whose eval protocol
            thresholds and suppresses every (box, class) pair on its own score (e.g. FCAF3D / TR3D, the anchor
            heads); `scores` is its maximum.
        class_probs: Per-box class probabilities, shape $(N, C)$, emitted by detectors whose eval protocol expands
            every kept box across all classes (e.g. VoteNet / 3DETR); `scores` is the objectness, and the score of a
            class is its product with the class probability.
        velocity: Per-box BEV velocity $(v_x, v_y)$, shape $(N, 2)$, emitted by detectors whose head
            regresses velocity (the nuScenes heads).
        level: Per-box feature-pyramid level, shape $(N,)$, emitted by the multi-level anchor heads.
    """

    scores: Tensor
    class_scores: NotRequired[Tensor]
    class_probs: NotRequired[Tensor]
    velocity: NotRequired[Tensor]
    level: NotRequired[Tensor]


class InstanceSegmentation3D(TypedDict):
    r"""Packed instance masks with class, score and scene indices (a model's `decode` output).

    The masks are sparse: `mask_index` lists the (instance, row) pairs they cover, like the `edge_index` of a graph,
    so their memory grows with the covered rows rather than with $K \times N$. The rows are the ones the model
    predicts: the points of the batch, or its voxels for voxel models fed no point map. Masks may overlap, and a
    merged prediction is the case where no row appears twice. `torch.zeros(K, N, dtype=torch.bool)` with
    `index_put_(tuple(mask_index), torch.tensor(True))` gives the dense masks.

    Attributes:
        mask_index: Instance and row index of every covered row, shape $(2, M)$, each pair once; each instance
            covers rows of its own scene only.
        labels: Per-instance class, shape $(K,)$.
        scores: Per-instance confidence score, shape $(K,)$.
        batch: Per-instance scene index, shape $(K,)$.
        ignore_mask: Per-instance ignore mask, shape $(K,)$: `instance_matches` leaves these instances out.
        semantic_logits: Per-row semantic logits, shape $(N, C)$, for models that also classify every row.
    """

    mask_index: Tensor
    labels: Tensor
    scores: Tensor
    batch: Tensor
    ignore_mask: NotRequired[Tensor]
    semantic_logits: NotRequired[Tensor]


class Registration3D(TypedDict):
    r"""Packed rigid registration results of a batch of point cloud pairs (a registration model's `decode` output).

    The correspondence fields are set by the models that match points; a model that regresses the transform
    returns `transform` alone.

    Attributes:
        transform: Estimated transform of each source onto its reference, shape $(B, 4, 4)$.
        src_pos: Source point of each correspondence, shape $(K, 3)$.
        ref_pos: Reference point of each correspondence, shape $(K, 3)$.
        scores: Confidence of each correspondence, shape $(K,)$.
        batch: Per-correspondence pair index, shape $(K,)$.
    """

    transform: Tensor
    src_pos: NotRequired[Tensor]
    ref_pos: NotRequired[Tensor]
    scores: NotRequired[Tensor]
    batch: NotRequired[Tensor]


class FeaturesDict(TypedDict):
    r"""Features of one encoder stage on a packed point cloud, as returned in the `return_intermediates` list.

    Attributes:
        x: Stage features, shape $(N_s, C_s)$.
        batch: Per-point batch index, shape $(N_s,)$.
        pos: Positions of the stage's points, shape $(N_s, 3)$.
        pos_grid: Integer grid coordinates of the stage's voxels, shape $(N_s, 3)$.
    """

    x: Tensor
    batch: Tensor
    pos: NotRequired[Tensor]
    pos_grid: NotRequired[Tensor]


class PooledFeaturesDict(FeaturesDict):
    r"""`FeaturesDict` of a stage pooled by clustering, keeping the map into the next coarser stage.

    Attributes:
        pooling_inverse: Index of each point's cluster in the next stage, shape $(N_s,)$.
    """

    pooling_inverse: NotRequired[Tensor]


# Flow and aggregation types for message passing
FlowType = Literal["source_to_target", "target_to_source"]
AggrType = Literal["add", "mean", "max"]


class MessagePassingParams(TypedDict):
    """Keyword arguments a message-passing layer forwards to its `MessagePassing` base class."""

    aggr: NotRequired[AggrType]
    aggr_kwargs: NotRequired[Optional[Dict[str, Any]]]
    flow: NotRequired[FlowType]
    node_dim: NotRequired[int]
    decomposed_layers: NotRequired[int]


class StrEnum(str, Enum):
    """Enum whose members are plain strings, so they compare, print and hash like their value."""

    def __str__(self) -> str:
        return self.value

    def __repr__(self) -> str:
        # Members are used as dict keys next to plain strings (e.g. `collate` inserting `DataKeys.BATCH`);
        # the default `<DataKeys.BATCH: 'batch'>` repr makes such dicts print inconsistently.
        return repr(self.value)
