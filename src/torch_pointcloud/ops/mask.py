r"""Operations on instance masks: pairwise IoU, non-maximum suppression, the per-row instance ids they convert to
and from, and score decay.

Sparse masks are given by the (mask, row) pairs they cover, `mask_index` $(2, M)$ with each pair once, over the rows
of a scene or of a packed batch (points or voxels), as a model's `decode` returns them in `InstanceSegmentation3D`.
Masks of different scenes of a batch never share a row, so they never overlap. `matrix_nms` takes the dense masks
$(K, R)$ of one scene, binary or soft.
"""

from typing import Literal, Tuple

import torch
from torch import Tensor

from torch_pointcloud.utils.types import OptTensor


def mask_iou(mask_index: Tensor, num_masks: int) -> Tensor:
    r"""Intersection over union of every pair of sparse masks.

    The intersections are counted from the pairs of masks covering each row: a row covered by $c$ masks gives $c^2$
    pairs, so the cost is $\sum_r c_r^2$. That is a few times $M$ for masks that rarely overlap, such as the
    proposals of disjoint objects, and up to $K^2 N$ when most masks cover most rows, where the dense product of the
    $(K, N)$ masks is faster. The result is dense whatever the overlap: $K^2$ entries.

    Args:
        mask_index: Mask and row index of every covered row, shape $(2, M)$, each pair once.
        num_masks: Number of masks $K$.

    Returns:
        The pairwise IoU, shape $(K, K)$ float; $0$ between two empty masks.

    Shape:
        - mask_index: $(2, M)$
        - output: $(K, K)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.mask import mask_iou
        >>> mask_index = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 2]])
        >>> mask_iou(mask_index, num_masks=2).tolist()
        [[1.0, 0.3333333432674408], [0.3333333432674408, 1.0]]

        ```
    """
    order = torch.argsort(mask_index[1], stable=True)
    mask, row = mask_index[0][order], mask_index[1][order]
    _, counts = torch.unique_consecutive(row, return_counts=True)
    # Every (mask, row) entry pairs with the entries of its row: the c entries of a row give c^2 pairs.
    repeats = counts.repeat_interleave(counts)
    starts = (torch.cumsum(counts, dim=0) - counts).repeat_interleave(counts)
    left = torch.repeat_interleave(torch.arange(mask.numel(), device=mask.device), repeats)
    offset = torch.arange(left.numel(), device=mask.device) - torch.repeat_interleave(
        torch.cumsum(repeats, dim=0) - repeats,
        repeats,
    )
    right = starts[left] + offset
    pairs = torch.bincount(mask[left] * num_masks + mask[right], minlength=num_masks * num_masks)
    intersection = pairs.view(num_masks, num_masks).float()
    sizes = intersection.diagonal()
    union = sizes.unsqueeze(1) + sizes.unsqueeze(0) - intersection
    return intersection / union.clamp(min=1)


def mask_nms(mask_index: Tensor, scores: Tensor, iou_threshold: float, *, labels: OptTensor = None) -> Tensor:
    r"""Greedy non-maximum suppression of sparse masks.

    Masks are visited by decreasing score, equal scores by increasing index; each kept mask removes the remaining
    ones whose IoU with it exceeds `iou_threshold`. Masks of different scenes of a packed batch never overlap, so one
    call suppresses every scene independently. The pairwise IoU comes from `mask_iou`, cheap when few masks share a
    row.

    Args:
        mask_index: Mask and row index of every covered row, shape $(2, M)$, each pair once.
        scores: Confidence of every mask, shape $(K,)$.
        iou_threshold: IoU above which the lower-scoring mask is removed.
        labels: Optional per-mask class, shape $(K,)$; when given, only same-class masks suppress each other.

    Returns:
        The indices of the kept masks, highest score first, shape $(L,)$ long.

    Shape:
        - mask_index: $(2, M)$
        - scores: $(K,)$
        - output: $(L,)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.mask import mask_nms
        >>> mask_index = torch.tensor([[0, 0, 0, 1, 1, 2], [0, 1, 2, 0, 1, 3]])
        >>> mask_nms(mask_index, torch.tensor([0.5, 0.9, 0.7]), iou_threshold=0.5).tolist()
        [1, 2]

        ```
    """
    if scores.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)

    order = torch.argsort(scores, descending=True, stable=True).cpu()
    overlap = mask_iou(mask_index, scores.numel()) > iou_threshold
    if labels is not None:
        overlap &= labels.unsqueeze(1) == labels.unsqueeze(0)
    overlap = overlap.cpu()
    suppressed = torch.zeros(scores.numel(), dtype=torch.bool)
    keep = []
    for i in order.tolist():
        if not suppressed[i]:
            keep.append(i)
            suppressed |= overlap[i]
    return torch.tensor(keep, dtype=torch.long, device=scores.device)


def instance_to_mask(instance: Tensor) -> Tuple[Tensor, Tensor]:
    r"""Sparse masks of per-row instance ids, the inverse of `mask_to_instance`.

    Every distinct non-negative id becomes one mask, numbered by increasing id, covering the rows that carry it.

    Args:
        instance: Instance id of every row, shape $(N,)$ long; negative for the rows in no instance.

    Returns:
        A tuple `(mask_index, ids)`: the (mask, row) pairs sorted by row, shape $(2, M)$ long, and the instance id of
        every mask, shape $(K,)$ long, in increasing order.

    Shape:
        - instance: $(N,)$
        - mask_index: $(2, M)$
        - ids: $(K,)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.mask import instance_to_mask
        >>> mask_index, ids = instance_to_mask(torch.tensor([7, -1, 4, 7]))
        >>> mask_index.tolist()
        [[1, 0, 1], [0, 2, 3]]
        >>> ids.tolist()
        [4, 7]

        ```
    """
    rows = (instance >= 0).nonzero().squeeze(1)
    ids, mask = torch.unique(instance[rows], return_inverse=True)
    return torch.stack([mask, rows]), ids


def mask_to_instance(mask_index: Tensor, scores: Tensor, num_rows: int) -> Tensor:
    r"""Instance id of every row: the index of the highest-scoring mask covering it.

    Overlapping masks share their rows this way: a row covered by several masks goes to the one with the highest
    score, ties to the larger index.

    Args:
        mask_index: Mask and row index of every covered row, shape $(2, M)$, each pair once.
        scores: Confidence of every mask, shape $(K,)$.
        num_rows: Number of rows $N$.

    Returns:
        The mask index of every row, $-1$ for rows no mask covers, shape $(N,)$ long.

    Shape:
        - mask_index: $(2, M)$
        - scores: $(K,)$
        - output: $(N,)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.mask import mask_to_instance
        >>> mask_index = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 2]])
        >>> mask_to_instance(mask_index, torch.tensor([0.9, 0.4]), num_rows=4).tolist()
        [0, 0, 1, -1]

        ```
    """
    covering = torch.full((num_rows,), -1, dtype=torch.long, device=mask_index.device)
    if scores.numel() == 0:
        return covering

    order = torch.argsort(scores, stable=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(order.numel(), device=order.device)
    covering = covering.scatter_reduce(0, mask_index[1], rank[mask_index[0]], reduce="amax")
    return torch.where(covering >= 0, order[covering.clamp(min=0)], -1)


# inspired by: https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/models/layers/matrix_nms.py#L5
def matrix_nms(
    masks: Tensor,
    labels: Tensor,
    scores: Tensor,
    *,
    kernel: Literal["linear", "gaussian"] = "linear",
    sigma: float = 2.0,
) -> Tensor:
    r"""Matrix non-maximum suppression: decay the score of every mask by its overlap with the higher-scored masks
    of its class.

    The masks are ranked by score, equal scores in the input order. Mask $j$ keeps its score times
    $\min_i f(\text{IoU}_{ij}) / f(c_i)$ over the masks $i$ of its class ranked above it, where $c_i$ is the largest IoU
    of mask $i$ with a mask of its class ranked above it, and $f(x) = 1 - x$ (`linear`) or $f(x) = e^{-\sigma x^2}$
    (`gaussian`). No mask is removed; a duplicate of a higher-scored mask gets a score near zero. The masks may be
    soft: the IoU of two masks $m_i, m_j$ over $R$ rows is
    $\sum_r m_{ir} m_{jr} / (\sum_r m_{ir} + \sum_r m_{jr} - \sum_r m_{ir} m_{jr})$, and $0$ between two empty masks.
    Introduced in
    :arxiv: [SOLOv2: Dynamic and Fast Instance Segmentation](https://arxiv.org/abs/2003.10152).

    Args:
        masks: Masks over the same rows (points, superpoints or pixels), binary or probabilities, shape $(K, R)$.
        labels: Class of every mask, shape $(K,)$.
        scores: Score of every mask, shape $(K,)$.
        kernel: Decay function $f$, `linear` or `gaussian`.
        sigma: Width $\sigma$ of the `gaussian` kernel.

    Returns:
        The decayed scores, shape $(K,)$, in the input order and the dtype of `scores`. The overlaps are summed in
        at least single precision.

    Raises:
        ValueError: If `kernel` is neither `linear` nor `gaussian`.

    Shape:
        - masks: $(K, R)$
        - labels: $(K,)$
        - scores: $(K,)$
        - output: $(K,)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.mask import matrix_nms
        >>> masks = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
        >>> scores = matrix_nms(masks, torch.tensor([0, 0, 0]), torch.tensor([0.9, 0.8, 0.7]))
        >>> [round(score, 4) for score in scores.tolist()]
        [0.9, 0.2667, 0.7]

        ```
    """
    if kernel not in ("linear", "gaussian"):
        raise ValueError(f"`kernel` must be 'linear' or 'gaussian', got {kernel!r}.")

    num_masks = scores.numel()
    if num_masks == 0:
        return scores

    sorted_scores, order = torch.sort(scores, descending=True, stable=True)
    masks = masks[order].to(torch.promote_types(masks.dtype, torch.float32))
    labels = labels[order]
    area = masks.sum(dim=1).expand(num_masks, num_masks)
    # The matrix product of an autocast region runs in half precision, whatever the dtype of the masks.
    with torch.autocast(masks.device.type, enabled=False):
        intersection = masks @ masks.T
    union = area + area.T - intersection
    # Entry (i, j) of the upper triangle pairs mask j with the higher-ranked mask i of the same class.
    same_class = (labels.unsqueeze(1) == labels.unsqueeze(0)).triu(diagonal=1)
    iou = (intersection / union.clamp(min=torch.finfo(union.dtype).tiny)).triu(diagonal=1) * same_class
    compensate = iou.max(dim=0).values.expand(num_masks, num_masks).T
    if kernel == "linear":
        # A duplicate of a higher-ranked mask has nothing left to suppress with: its ratio is 0 or large, never NaN.
        decay = ((1 - iou) / (1 - compensate).clamp(min=torch.finfo(iou.dtype).tiny)).min(dim=0).values
    else:
        decay = (torch.exp(-sigma * iou**2) / torch.exp(-sigma * compensate**2)).min(dim=0).values
    return torch.empty_like(scores).scatter_(0, order, (sorted_scores * decay).to(scores.dtype))
