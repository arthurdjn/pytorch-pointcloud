"""Abstract base classes for classification, semantic, part, instance and open-vocabulary segmentation, detection,
registration and pretraining models."""

import warnings
from abc import ABCMeta, abstractmethod
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from torch_pointcloud.utils.types import OptTensor


def pos_as_features(pos: Tensor, in_channels: int) -> Tensor:
    r"""The coordinates as the input features of a model called with `x=None`, with a `FutureWarning` if the model
    expects features.

    Args:
        pos: Point coordinates of shape $(N, D)$.
        in_channels: Number of feature channels the model expects, $0$ for a model that takes no features.

    Returns:
        `pos`, of shape $(N, D)$.

    Raises:
        ValueError: If the model expects features of another width than $D$.
    """
    if in_channels == 0:
        return pos
    if in_channels != pos.size(1):
        raise ValueError(
            f"Got `x=None` but the model expects in_channels={in_channels} features while `pos` has "
            f"{pos.size(1)} channels; pass `x` of shape (N, {in_channels})."
        )

    warnings.warn(
        f"Got `x=None` but the model expects in_channels={in_channels} features: `pos` is used in their place. This is "
        "deprecated and will be an error in a future release; pass `x`, or `x=pos` for a model of the coordinates.",
        FutureWarning,
        stacklevel=2,
    )
    return pos


class PretrainingModel(nn.Module, metaclass=ABCMeta):
    r"""Base class for self-supervised pretraining models, registered under the `"pretraining"` task.

    Pretraining models (masked autoencoders, generative pretraining) return pretext outputs from `forward`, such as
    `(pred, target)` group coordinates for a reconstruction objective, instead of logits or detections. The class only
    stores `in_channels`; each subclass defines its own `forward` signature.

    Models with a task head inherit from one of the task ABCs instead: `ClassificationModel`,
    `SemanticSegmentationModel`, `PartSegmentationModel`, `InstanceSegmentationModel`,
    `OpenVocabularySegmentationModel`, `DetectionModel` or `RegistrationModel`. The classification and semantic / part /
    open-vocabulary segmentation ABCs require the split into `forward_features` (encoder), `forward_decoder`
    (segmentation only, optional) and `forward_head` (logits or embeddings), plus `configure_head` /
    `reset_classifier` for building the head and the read-only `num_features` property for the width of the features
    entering it. Detection models split into `forward_features` (backbone), `forward_head` (raw predictions) and
    `decode` (boxes), and expose `num_features` as the backbone output width; instance segmentation and registration
    models follow the same split, with `decode` returning per-instance point masks and the rigid transform of each
    pair.

    Args:
        in_channels: Number of input feature channels.
    """

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels


class ClassificationModel(nn.Module, metaclass=ABCMeta):
    r"""Base class for point cloud classification models.

    Subclasses implement `forward_features` (encode the packed cloud), `forward_head` (pool and map to
    logits), `configure_head` and `reset_classifier`, and compose the first two in `forward`. Building a
    model with `num_classes=0` makes `configure_head` return `nn.Identity`, so `forward` returns the pooled
    features $(B, \text{num\_features})$; `forward_head(..., pre_logits=True)` returns those same features
    for any `num_classes`.

    Args:
        in_channels: Number of input feature channels.
        num_classes: Number of output classes; `0` drops the head.
    """

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

    @property
    @abstractmethod
    def num_features(self) -> int:
        r"""Width $C$ of the pooled features entering the head.

        The last dimension of `forward(...)` when `num_classes=0` and of `forward_head(..., pre_logits=True)`.
        Read-only: it is derived from the instantiated submodules.
        """

    @abstractmethod
    def configure_head(self) -> nn.Module:
        r"""Build and return the classification head for the current `num_classes` (`nn.Identity` when 0).

        Called from both `__init__` and `reset_classifier` so the two always build the same module.
        """

    @abstractmethod
    def reset_classifier(self, num_classes: int) -> None:
        r"""Replace the classification head for `num_classes` outputs (`0` drops it).

        Concrete models may accept extra keyword options (e.g. `global_pool`, `head_channels`, `dropout`).
        """

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the model on a packed point cloud.

        Canonical signature: `forward(x, pos, batch)` with features `x` $(N, C)$ (or `None`), positions
        `pos` $(N, 3)$ and batch index `batch` $(N,)$, returning logits $(B, \text{num\_classes})$, or the
        pooled features $(B, \text{num\_features})$ when `num_classes=0`.
        """

    @abstractmethod
    def forward_features(self, *args: Any, **kwargs: Any) -> Any:
        r"""Encode a packed point cloud into features for `forward_head`.

        Canonical signature: `forward_features(x, pos, batch, return_intermediates=False)`, returning the encoded
        features (often with the downsampled `pos` / `batch`). With `return_intermediates=True`, the finer encoder
        stages are appended as the last element of the return: a `List[FeaturesDict]` in fine-to-coarse order, each
        entry holding `x`, `batch` and the stage's `pos` or `pos_grid`. Models add the keys their decoder needs or use
        their own container when a stage is not a packed point set (dense tokens, voxel-point pairs).
        """

    @abstractmethod
    def forward_head(self, *args: Any, **kwargs: Any) -> Any:
        r"""Map encoded features to class logits.

        Canonical signature: `forward_head(x, batch, pre_logits=False)`, returning logits
        $(B, \text{num\_classes})$, or the pooled features $(B, \text{num\_features})$ when `pre_logits=True`.
        """


class SemanticSegmentationModel(nn.Module, metaclass=ABCMeta):
    r"""Base class for point cloud semantic segmentation models, registered under the `"semantic-segmentation"` task.

    Subclasses implement `forward_features` (encoder, keeping the skip intermediates), `forward_head`
    (per-point logits), `configure_head` and `reset_classifier`, and compose them in `forward`, usually
    through `forward_decoder` (upsampling path). Building a model with `num_classes=0` makes
    `configure_head` return `nn.Identity`, so `forward` returns the per-point features
    $(N, \text{num\_features})$; `forward_head(..., pre_logits=True)` returns those same features for any
    `num_classes`.

    Args:
        in_channels: Number of input feature channels.
        num_classes: Number of output classes; `0` drops the head.
    """

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

    @property
    @abstractmethod
    def num_features(self) -> int:
        r"""Width $C$ of the per-point features entering the head.

        The last dimension of `forward(...)` when `num_classes=0` and of `forward_head(..., pre_logits=True)`.
        Read-only: it is derived from the instantiated submodules.
        """

    @abstractmethod
    def configure_head(self) -> nn.Module:
        r"""Build and return the segmentation head for the current `num_classes` (`nn.Identity` when 0).

        Called from both `__init__` and `reset_classifier` so the two always build the same module.
        """

    @abstractmethod
    def reset_classifier(self, num_classes: int) -> None:
        r"""Replace the segmentation head for `num_classes` outputs (`0` drops it).

        Concrete models may accept extra keyword options (e.g. `global_pool`, `head_channels`, `dropout`).
        """

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the model on a packed point cloud.

        Canonical signature: `forward(x, pos, batch)` with features `x` $(N, C)$ (or `None`), positions
        `pos` $(N, 3)$ and batch index `batch` $(N,)$, returning per-point logits
        $(N, \text{num\_classes})$, or the per-point features $(N, \text{num\_features})$ when
        `num_classes=0`.
        """

    @abstractmethod
    def forward_features(self, *args: Any, **kwargs: Any) -> Any:
        r"""Encode a packed point cloud, keeping what `forward_decoder` needs for the skip connections.

        Canonical signature: `forward_features(x, pos, batch, return_intermediates=False)`, returning the encoder
        output. With `return_intermediates=True`, the finer encoder stages are appended as the last element of the
        return: a `List[FeaturesDict]` in fine-to-coarse order, each entry holding `x`, `batch` and the stage's `pos`
        or `pos_grid`. Models add the keys their decoder needs (e.g. `pooling_inverse`) or use their own container
        when a stage is not a packed point set (dense tokens, voxel-point pairs).
        """

    def forward_decoder(self, *args: Any, **kwargs: Any) -> Any:
        r"""Decode encoder features back to per-point resolution.

        Canonical signature: `forward_decoder(x, ..., intermediates)`, consuming the output of
        `forward_features` and returning per-point features $(N, C)$. Models whose encoder already emits
        per-point features (DGCNN, PointNet) have no decoder and raise `NotImplementedError`.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not implement `forward_decoder`.")

    @abstractmethod
    def forward_head(self, *args: Any, **kwargs: Any) -> Any:
        r"""Map per-point features to per-point logits.

        Canonical signature: `forward_head(x, pre_logits=False)`, returning logits $(N, \text{num\_classes})$,
        or the per-point features $(N, \text{num\_features})$ when `pre_logits=True`.
        """


class PartSegmentationModel(nn.Module, metaclass=ABCMeta):
    r"""Base class for part segmentation models, registered under the `"part-segmentation"` task.

    Part segmentation labels the parts of a single object and conditions the prediction on the object category,
    passed to `forward` as a one-hot $(B, \text{num\_categories})$.

    Subclasses implement `forward_features` (encoder, keeping the skip intermediates), `forward_head`
    (per-point logits), `configure_head` and `reset_classifier`, and compose them in `forward`, usually
    through `forward_decoder` (upsampling path). Building a model with `num_classes=0` makes
    `configure_head` return `nn.Identity`, so `forward` returns the per-point features
    $(N, \text{num\_features})$; `forward_head(..., pre_logits=True)` returns those same features for any
    `num_classes`.

    Args:
        in_channels: Number of input feature channels.
        num_classes: Number of part classes; `0` drops the head.
        num_categories: Number of object categories of the one-hot `category` input.
    """

    def __init__(self, in_channels: int, num_classes: int, num_categories: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_categories = num_categories

    def check_category(self, category: Tensor) -> None:
        r"""Check that `category` is a one-hot $(B, \text{num\_categories})$ rather than category indices.

        Raises:
            ValueError: If `category` is not two-dimensional, or if its width is not `num_categories`.
        """
        if category.dim() != 2 or category.size(1) != self.num_categories:
            raise ValueError(
                f"`category` must be one-hot of shape (B, {self.num_categories}), got shape "
                f"{tuple(category.shape)}; pass `F.one_hot(category, num_categories).float()` for category indices."
            )

    @property
    @abstractmethod
    def num_features(self) -> int:
        r"""Width $C$ of the per-point features entering the head.

        The last dimension of `forward(...)` when `num_classes=0` and of `forward_head(..., pre_logits=True)`.
        Read-only: it is derived from the instantiated submodules.
        """

    @abstractmethod
    def configure_head(self) -> nn.Module:
        r"""Build and return the segmentation head for the current `num_classes` (`nn.Identity` when 0).

        Called from both `__init__` and `reset_classifier` so the two always build the same module.
        """

    @abstractmethod
    def reset_classifier(self, num_classes: int) -> None:
        r"""Replace the segmentation head for `num_classes` outputs (`0` drops it).

        Concrete models may accept extra keyword options (e.g. `global_pool`, `head_channels`, `dropout`).
        """

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the model on a packed point cloud.

        Canonical signature: `forward(x, pos, batch, category)` with features `x` $(N, C)$ (or `None`), positions
        `pos` $(N, 3)$, batch index `batch` $(N,)$ and the one-hot object `category` $(B, \text{num\_categories})$,
        returning per-point logits
        $(N, \text{num\_classes})$, or the per-point features $(N, \text{num\_features})$ when
        `num_classes=0`.
        """

    @abstractmethod
    def forward_features(self, *args: Any, **kwargs: Any) -> Any:
        r"""Encode a packed point cloud, keeping what `forward_decoder` needs for the skip connections.

        Canonical signature: `forward_features(x, pos, batch, return_intermediates=False)`, returning the encoder
        output. With `return_intermediates=True`, the finer encoder stages are appended as the last element of the
        return: a `List[FeaturesDict]` in fine-to-coarse order, each entry holding `x`, `batch` and the stage's `pos`
        or `pos_grid`. Models add the keys their decoder needs (e.g. `pooling_inverse`) or use their own container
        when a stage is not a packed point set (dense tokens, voxel-point pairs).
        """

    def forward_decoder(self, *args: Any, **kwargs: Any) -> Any:
        r"""Decode encoder features back to per-point resolution.

        Canonical signature: `forward_decoder(x, ..., intermediates)`, consuming the output of
        `forward_features` and returning per-point features $(N, C)$. Models whose encoder already emits
        per-point features (DGCNN, PointNet) have no decoder and raise `NotImplementedError`.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not implement `forward_decoder`.")

    @abstractmethod
    def forward_head(self, *args: Any, **kwargs: Any) -> Any:
        r"""Map per-point features to per-point logits.

        Canonical signature: `forward_head(x, pre_logits=False)`, returning logits $(N, \text{num\_classes})$,
        or the per-point features $(N, \text{num\_features})$ when `pre_logits=True`.
        """


class DetectionModel(nn.Module, metaclass=ABCMeta):
    r"""Base class for 3D object detection models.

    Subclasses implement `forward_features` (the backbone), `forward_head` (backbone features to the raw
    prediction output), `decode` (raw output to packed boxes) and `num_features`, and compose the first two
    in `forward`. `decode` is raw: score thresholding and NMS belong to the evaluation postprocess, not the
    model. Detectors have no headless mode: feature maps come from `forward_features`, and `reset_classifier`
    is only available where the class count can change without touching the box branches.

    Args:
        in_channels: Number of input feature channels.
        num_classes: Number of object classes, at least 1.

    Raises:
        ValueError: If `num_classes` is below 1.
    """

    def __init__(self, in_channels: int, num_classes: int) -> None:
        if num_classes < 1:
            raise ValueError(
                f"A detector needs at least one class, got num_classes={num_classes}; detectors have no headless "
                "mode, take the backbone features from `forward_features`."
            )

        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

    @property
    @abstractmethod
    def num_features(self) -> int:
        r"""Channel count $C$ of the `forward_features` output.

        The BEV map channels, the sparse voxel feature width, or the packed point feature width, depending
        on the backbone. Read-only: it is derived from the instantiated submodules.
        """

    def reset_classifier(self, num_classes: int) -> None:
        r"""Replace the classification branch of the detection head for `num_classes` outputs.

        Models whose head is not rebuildable in isolation raise `NotImplementedError`.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not implement `reset_classifier`.")

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the model and return its raw prediction output.

        Canonical signature: `forward(x, pos, batch)` for point-based detectors (voxel detectors take
        their voxelized layout instead), returning the prediction dict consumed by the training criterion
        and by `decode`.
        """

    @abstractmethod
    def forward_features(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the backbone on the packed input.

        Canonical signature: `forward_features(x, pos, batch)` for point-based detectors (voxel detectors
        take their voxelized layout instead), returning the backbone features fed to the detection head.
        """

    @abstractmethod
    def forward_head(self, *args: Any, **kwargs: Any) -> Any:
        r"""Map backbone features to the raw prediction output.

        Canonical signature: `forward_head(features)`, returning the same prediction output as `forward`.
        Heads that need more than the backbone output take it as extra arguments (VoteNet seed indices,
        3DETR scene extents, PointRCNN ground truth in train mode).
        """

    @abstractmethod
    def decode(self, *args: Any, **kwargs: Any) -> Any:
        r"""Decode the raw `forward` output into packed boxes.

        Canonical signature: `decode(output)`, returning a `Detection3D` with `boxes` $(K, 7)$, `scores`
        $(K,)$, `labels` $(K,)$ and `batch` $(K,)$. The decode is raw: no score thresholding and no NMS.
        """


class InstanceSegmentationModel(nn.Module, metaclass=ABCMeta):
    r"""Base class for point cloud instance segmentation models, registered under the `"instance-segmentation"` task.

    Subclasses implement `forward_features` (the backbone, pooled to the units the head predicts over: points,
    voxels or superpoints), `forward_head` (backbone features to the raw prediction output), `decode` (raw output
    to per-instance point masks) and `num_features`, and compose the first two in `forward`. Like detectors,
    instance segmentation models have no headless mode: features come from `forward_features`, and
    `reset_classifier` is only available where the class count can change without touching the mask branches.

    Args:
        in_channels: Number of input feature channels.
        num_classes: Number of instance classes, at least 1 (the head predicts one extra no-object slot where it
            applies).

    Raises:
        ValueError: If `num_classes` is below 1.
    """

    def __init__(self, in_channels: int, num_classes: int) -> None:
        if num_classes < 1:
            raise ValueError(
                f"An instance segmentation model needs at least one class, got num_classes={num_classes}; these "
                "models have no headless mode, take the backbone features from `forward_features`."
            )

        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

    @property
    @abstractmethod
    def num_features(self) -> int:
        r"""Channel count $C$ of the `forward_features` output entering the head.

        Read-only: it is derived from the instantiated submodules.
        """

    def reset_classifier(self, num_classes: int) -> None:
        r"""Replace the classification branch of the head for `num_classes` outputs.

        Models whose head is not rebuildable in isolation raise `NotImplementedError`.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not implement `reset_classifier`.")

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the model and return its raw prediction output.

        The inputs depend on the model: the `input_keys` of a registered checkpoint name them in call order, and
        `select_inputs(data, input_keys)` reads them from a batch. Every model returns the prediction dict consumed by
        the training criterion and by `decode`.
        """

    @abstractmethod
    def forward_features(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the backbone on the packed input.

        Canonical signature: the inputs of `forward`, returning the features the head predicts over (per point,
        voxel or superpoint) with the index tensors that place them in the batch.
        """

    @abstractmethod
    def forward_head(self, *args: Any, **kwargs: Any) -> Any:
        r"""Map backbone features to the raw prediction output.

        Canonical signature: `forward_head(features, ...)`, returning the same prediction output as `forward`.
        """

    @abstractmethod
    def decode(self, *args: Any, **kwargs: Any) -> Any:
        r"""Decode the raw `forward` output into per-instance point masks.

        Canonical signature: `decode(output)`, returning an `InstanceSegmentation3D`: the sparse masks as the
        (instance, row) pairs `mask_index` $(2, M)$ over the rows the model predicts, each instance covering rows of
        its own scene only, with `labels` $(K,)$, `scores` $(K,)$ and `batch` $(K,)$. The rows are the points of the
        batch for point models and for voxel models fed the point-to-voxel `inverse`, and the voxels for voxel models
        fed none, whose masks reach the points through the voxelization's `inverse`, packed over the batch
        (`ops.superpoint.point_mask_index(mask_index, offset_index(inverse, batch_inverse, batch))`).
        `metrics.instance_matches(instances, instance, segment, batch=point_batch)` then scores the whole batch in
        one call. The decode is raw: no score threshold and no minimum mask size (set `ignore_mask` to drop
        instances).
        """


class OpenVocabularySegmentationModel(nn.Module, metaclass=ABCMeta):
    r"""Base class for open-vocabulary point cloud segmentation models, registered under the
    `"open-vocabulary-segmentation"` task.

    `forward` returns one unit-length embedding per point, $(N, \text{embed\_dim})$, in the space of a pretrained text
    encoder, so its product with unit text embeddings is a cosine similarity and a point is labelled by the nearest
    prompt. By default the classes are the prompts, any number of them, chosen at inference time; `num_classes` turns
    the pretrained network into a segmentation model with fixed classes, and `forward` returns their logits
    $(N, \text{num\_classes})$. Override `embed_dim` to train the projection for a text encoder of another width. The
    text encoder, its revision and the prompt template of a checkpoint are registered with its weights
    (`weights["text_model"]`, `weights["text_revision"]`, `weights["prompt_template"]`).

    Subclasses implement `forward_features` (encoder, keeping the skip intermediates), `forward_head` (the
    projection into the text space, or per-point logits), `configure_head` and `reset_classifier`, and compose them in
    `forward`, usually through `forward_decoder` (upsampling path). Building a model with `num_classes=0` makes
    `configure_head` return `nn.Identity`, so `forward` returns the per-point features $(N, \text{num\_features})$;
    `forward_head(..., pre_logits=True)` returns those same features for any `num_classes`.

    Args:
        in_channels: Number of input feature channels.
        embed_dim: Width $D$ of the text space the per-point embeddings live in; unused once `num_classes` is given.
        num_classes: Number of output classes of a linear classifier replacing the projection; `0` drops the head, and
            `None` keeps the projection.
    """

    def __init__(self, in_channels: int, embed_dim: int, num_classes: Optional[int] = None) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.num_classes = num_classes

    @property
    @abstractmethod
    def num_features(self) -> int:
        r"""Width $C$ of the per-point features entering the head.

        The last dimension of `forward(...)` when `num_classes=0` and of `forward_head(..., pre_logits=True)`.
        Read-only: it is derived from the instantiated submodules.
        """

    @abstractmethod
    def configure_head(self) -> nn.Module:
        r"""Build and return the head for the current `num_classes`: the projection into the text space when `None`, a
        linear classifier otherwise (`nn.Identity` when 0).

        Called from both `__init__` and `reset_classifier` so the two always build the same module.
        """

    @abstractmethod
    def reset_classifier(self, num_classes: int) -> None:
        r"""Replace the head by a classifier for `num_classes` outputs (`0` drops it)."""

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the model on a packed point cloud.

        Canonical signature: `forward(x, pos, batch)` with features `x` $(N, C)$ (or `None`), positions
        `pos` $(N, 3)$ and batch index `batch` $(N,)$, returning unit-length per-point embeddings
        $(N, \text{embed\_dim})$, per-point logits $(N, \text{num\_classes})$ when `num_classes` is given, or the
        per-point features $(N, \text{num\_features})$ when `num_classes=0`.
        """

    @abstractmethod
    def forward_features(self, *args: Any, **kwargs: Any) -> Any:
        r"""Encode a packed point cloud, keeping what `forward_decoder` needs for the skip connections.

        Canonical signature: `forward_features(x, pos, batch, return_intermediates=False)`, returning the encoder
        output. With `return_intermediates=True`, the finer encoder stages are appended as the last element of the
        return: a `List[FeaturesDict]` in fine-to-coarse order, each entry holding `x`, `batch` and the stage's `pos`
        or `pos_grid`.
        """

    def forward_decoder(self, *args: Any, **kwargs: Any) -> Any:
        r"""Decode encoder features back to per-point resolution.

        Canonical signature: `forward_decoder(x, ..., intermediates)`, consuming the output of
        `forward_features` and returning per-point features $(N, C)$.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not implement `forward_decoder`.")

    @abstractmethod
    def forward_head(self, *args: Any, **kwargs: Any) -> Any:
        r"""Map per-point features to unit-length embeddings in the text space, or to per-point logits.

        Canonical signature: `forward_head(x, pre_logits=False)`, returning embeddings $(N, \text{embed\_dim})$, plain
        logits $(N, \text{num\_classes})$ when `num_classes` is given, or the per-point features
        $(N, \text{num\_features})$ when `pre_logits=True`.
        """


class RegistrationModel(nn.Module, metaclass=ABCMeta):
    r"""Base class for pairwise rigid point cloud registration models.

    A registration model takes a source and a reference point cloud and estimates the rigid transform that moves the
    source into the reference frame. Subclasses implement `forward_features` (the backbone, run on both clouds packed
    by `pack_pairs`), `forward_head` (the matching: correspondences and their scores), `decode` (the transform of
    every pair) and `num_features`, and compose the first two in `forward`. Like detectors, `decode` is raw: it
    applies the model's own estimator and nothing else.

    Args:
        in_channels: Number of input feature channels.
    """

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels

    @property
    @abstractmethod
    def num_features(self) -> int:
        r"""Channel count $C$ of the point features `forward_features` returns.

        Read-only: it is derived from the instantiated submodules.
        """

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the model on a batch of point cloud pairs and return its raw matching output.

        Canonical signature: `forward(x, pos, batch, ref_x, ref_pos, ref_batch)` with the source cloud as features
        `x` $(N, C)$ (or `None`), positions `pos` $(N, 3)$ and batch index `batch` $(N,)$, and the reference cloud
        as `ref_x` $(M, C)$ (or `None`), `ref_pos` $(M, 3)$ and `ref_batch` $(M,)$: the six registered
        `input_keys`. A model that builds its matching targets in the forward takes the ground-truth `transform`
        $(B, 4, 4)$ as an extra keyword. Returns the output dict consumed by the training criterion and by `decode`.
        """

    @abstractmethod
    def forward_features(self, *args: Any, **kwargs: Any) -> Any:
        r"""Run the backbone on the packed source and reference clouds.

        Canonical signature: `forward_features(x, pos, batch, ref_x, ref_pos, ref_batch)`, returning the point
        features fed to the matching head.
        """

    @abstractmethod
    def forward_head(self, *args: Any, **kwargs: Any) -> Any:
        r"""Match the backbone features of the two clouds.

        Canonical signature: `forward_head(*features)`, taking what `forward_features` returns, with the extra
        keywords of `forward`, and returning the same output as `forward`.
        """

    def pack_pairs(
        self,
        x: OptTensor,
        pos: Tensor,
        batch: Tensor,
        ref_x: OptTensor,
        ref_pos: Tensor,
        ref_batch: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, int]:
        r"""Pack the source and reference clouds of $B$ pairs into $2B$ clouds, the sources first.

        Args:
            x: Source features of shape $(N, C)$; `None` uses a constant feature of `in_channels` ones.
            pos: Source coordinates of shape $(N, 3)$.
            batch: Pair index of every source point, shape $(N,)$, sorted.
            ref_x: Reference features of shape $(M, C)$, or `None`.
            ref_pos: Reference coordinates of shape $(M, 3)$.
            ref_batch: Pair index of every reference point, shape $(M,)$, sorted.

        Returns:
            The features and coordinates of the $N + M$ points, the index of their cloud (that of the pair for a
            source point, $B$ more for a reference point), and the number of pairs $B$.

        Raises:
            ValueError: If a pair has no source point or no reference point.
        """
        pair = torch.cat([batch, ref_batch])
        num_pairs = int(pair.max()) + 1 if pair.numel() else 0
        cloud = torch.cat([batch, ref_batch + num_pairs])
        sizes = torch.bincount(cloud, minlength=2 * num_pairs).view(2, num_pairs)
        if num_pairs == 0 or bool((sizes == 0).any()):
            raise ValueError(
                "Every pair needs source and reference points, got clouds of "
                f"{sizes[0].tolist()} source and {sizes[1].tolist()} reference points."
            )

        x = pos.new_ones(pos.size(0), self.in_channels) if x is None else x
        ref_x = ref_pos.new_ones(ref_pos.size(0), self.in_channels) if ref_x is None else ref_x
        return torch.cat([x, ref_x]), torch.cat([pos, ref_pos]), cloud, num_pairs

    @abstractmethod
    def decode(self, *args: Any, **kwargs: Any) -> Any:
        r"""Estimate the rigid transform of every pair from the raw `forward` output.

        Canonical signature: `decode(output)`, returning a `Registration3D` with `transform` $(B, 4, 4)$ and, for a
        model that matches points, the packed correspondences `src_pos` $(K, 3)$, `ref_pos` $(K, 3)$,
        `scores` $(K,)$ and `batch` $(K,)$.
        """
