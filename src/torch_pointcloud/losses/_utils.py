r"""Glue between the packed ground-truth batch and the per-scene tensors the detection losses consume."""

from typing import Any, Dict, List, Tuple

import torch
from torch import Tensor

from torch_pointcloud.utils.data import DataKeys


def box_labels(data: Dict[str, Any], num_classes: int) -> Tensor:
    r"""Read the zero-based class of every ground-truth box, shape $(K,)$ (long).

    Args:
        data: Ground-truth dict carrying `DataKeys.LABEL`.
        num_classes: Number of classes $C$ of the loss.

    Returns:
        The labels, all in $0 \ldots C - 1$.

    Raises:
        ValueError: If a label is outside $0 \ldots C - 1$.
    """
    labels: Tensor = data[DataKeys.LABEL].long()
    if ((labels < 0) | (labels >= num_classes)).any():
        raise ValueError(
            f"The box labels must be in 0..{num_classes - 1}, got {labels.unique().tolist()}: drop or relabel the "
            "boxes of the other classes."
        )
    return labels


def unbatch_boxes(
    data: Dict[str, Any], batch_size: int, device: torch.device, num_classes: int
) -> Tuple[List[Tensor], List[Tensor]]:
    r"""Split the packed `box` $(K, D)$ / zero-based `label` $(K,)$ into per-scene lists by `batch_box`.

    Args:
        data: Ground-truth dict carrying `DataKeys.BOX`, `DataKeys.LABEL` and `DataKeys.BATCH_BOX`.
        batch_size: Number of scenes $B$ (a scene without boxes gets empty tensors).
        device: Device the per-scene tensors are moved to.
        num_classes: Number of classes the labels are checked against, see `box_labels`.

    Returns:
        `(boxes_per_scene, labels_per_scene)`, each a length-$B$ list.
    """
    box: Tensor = data[DataKeys.BOX]
    label = box_labels(data, num_classes)
    box_batch: Tensor = data[DataKeys.BATCH_BOX]
    boxes_per_scene: List[Tensor] = []
    labels_per_scene: List[Tensor] = []
    for b in range(batch_size):
        mask = box_batch == b
        boxes_per_scene.append(box[mask].to(device))
        labels_per_scene.append(label[mask].to(device))
    return boxes_per_scene, labels_per_scene


def scene_splits(batch: Tensor, batch_size: int) -> Tuple[Tensor, List[int]]:
    r"""Order that groups a packed tensor by scene, with the size of every group.

    Indexing a packed tensor with the returned `order` and splitting it by `counts` gives one block per
    scene, each in the packed order of its rows, after a single synchronization (the counts); a per-scene
    boolean mask would synchronize once per scene.

    Args:
        batch: Per-row scene index, shape $(N,)$.
        batch_size: Number of scenes $B$ (a scene without rows gets an empty block).

    Returns:
        `(order, counts)`: the row permutation $(N,)$ and the length-$B$ list of rows per scene.
    """
    order = torch.argsort(batch, stable=True)
    counts = torch.bincount(batch, minlength=batch_size).tolist()
    return order, counts
