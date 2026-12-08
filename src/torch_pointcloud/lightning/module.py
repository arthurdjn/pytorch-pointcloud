"""Lightning modules for classification, segmentation, and detection training."""

from typing import TYPE_CHECKING, Any, Callable, ClassVar, Dict, Literal, Optional, Sequence, Tuple, Type, Union

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from torch_pointcloud.inferers import DetectionInferer, Inferer, SegmentationInferer, SimpleInferer
from torch_pointcloud.models import create_model
from torch_pointcloud.models._registry import Task
from torch_pointcloud.ops.box3d import count_points_in_boxes, nms3d, projected_ignore_mask
from torch_pointcloud.optim import generate_param_groups
from torch_pointcloud.utils.data import DataKeys, offset_index, select_inputs
from torch_pointcloud.utils.imports import _LIGHTNING_GITHUB_URL, optional_import
from torch_pointcloud.utils.types import Boxes3D, Detection3D

if TYPE_CHECKING:
    from lightning.pytorch import LightningModule
else:
    LightningModule, _ = optional_import("lightning.pytorch", "LightningModule", url=_LIGHTNING_GITHUB_URL)


class LitModel(LightningModule):
    """Shared base for the task-specific Lightning wrappers.

    The task-specific subclasses build their model through `create_model`; this base only holds the
    built model (and its registered evaluation transform) and implements the shared train/val/test
    loop. `input_keys`, `target_key` and `scheduler_interval` are read from `self.hparams`, which the
    subclass populates via `save_hyperparameters`. Without an `optimizer` the module is evaluation-only
    (benchmark mode): `Trainer.test` works and `Trainer.fit` raises.

    Args:
        name: Registered model name; built via `create_model(name, task=...)`.
        task: Registry of the model (`"classification"`, `"semantic-segmentation"`, `"part-segmentation"`,
            `"detection"`); set by the subclass.
        optimizer: A callable that takes parameters and returns an optimizer, e.g.
            `functools.partial(torch.optim.AdamW, lr=1e-3)`.
        scheduler: An optional callable that takes an optimizer and returns a learning-rate scheduler.
        criterion: The loss module; defaults to `CrossEntropyLoss`.
        inferer: Test-time inference strategy (e.g. `TTASegmentationInferer`, `SlidingWindowSegmentationInferer`)
            run in place of the plain forward on test batches; defaults to `SimpleInferer` (one forward on the
            whole batch), so every test prediction goes through an inferer. Training and validation are
            unaffected. The inferer may return probabilities instead of logits (torchmetrics handles both), so
            no `test/loss` is logged.
        input_keys: Batch-dict keys passed positionally to the model's forward (see `select_inputs`); `None` (the
            default) uses the registered `input_keys` of the model.
        target_key: Batch-dict key for the per-cloud label.
        metric_input_keys: Batch-dict keys copied as-is into the `validation_step` / `test_step` output
            dict, alongside the predictions and targets, for metrics whose `update` consumes extra inputs
            (`MetricCallback` forwards the keys each metric declares). A listed key missing from the
            batch raises.
        scheduler_interval: Whether the scheduler steps per `"epoch"` or `"step"`.
        param_groups: Optional dict of kwargs forwarded to
            `torch_pointcloud.optim.generate_param_groups`.
        **kwargs: Forwarded to `create_model` (e.g. `pretrained=True`, or registry-hparam overrides).

    Attributes:
        inferer_families: Task families of inferers that merge the module's test predictions: `SegmentationInferer`
            for logits (the classification and segmentation modules), `DetectionInferer` for boxes
            (`LitDetectionModel`). An inferer outside the task families (`SimpleInferer`, a direct `Inferer`
            subclass) serves every module.

    Raises:
        TypeError: If `inferer` belongs to a task family outside `inferer_families`.
    """

    inferer_families: ClassVar[Tuple[Type[Inferer[Any]], ...]] = (SegmentationInferer,)

    def __init__(
        self,
        name: str,
        task: Task,
        *,
        optimizer: Optional[Callable[..., Optimizer]] = None,
        scheduler: Optional[Callable[..., Any]] = None,
        criterion: Optional[nn.Module] = None,
        inferer: Optional[Inferer[Any]] = None,
        input_keys: Optional[Sequence[str]] = None,
        target_key: str = DataKeys.LABEL,
        metric_input_keys: Sequence[str] = (),
        scheduler_interval: str = "epoch",
        param_groups: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        families = (SegmentationInferer, DetectionInferer)
        if isinstance(inferer, families) and not isinstance(inferer, self.inferer_families):
            names = " or ".join(f"`{family.__name__}`" for family in self.inferer_families)
            raise TypeError(
                f"`inferer` of {type(self).__name__} must be a {names} or an inferer outside the task families "
                f"(e.g. `SimpleInferer`), got {type(inferer).__name__}."
            )

        super().__init__()
        model, info = create_model(name, task=task, return_info=True, **kwargs)

        self.model = model
        self.transform = info["transform"]
        self.criterion: Optional[nn.Module] = criterion if criterion is not None else nn.CrossEntropyLoss()
        # Not a serializable hyperparameter, so it stays out of `save_hyperparameters` (like `criterion`).
        self.inferer: Inferer[Any] = inferer if inferer is not None else SimpleInferer()
        self._optimizer = optimizer
        self._scheduler = scheduler
        self._param_groups = param_groups

        self.save_hyperparameters(
            {
                "name": name,
                "input_keys": list(input_keys if input_keys is not None else info["input_keys"]),
                "target_key": str(target_key),
                "metric_input_keys": list(metric_input_keys),
                "scheduler_interval": scheduler_interval,
                **info["hparams"],
                **kwargs,
            }
        )

    def forward(self, batch: Dict[str, Any]) -> Union[Tensor, Dict[str, Tensor]]:
        return self.model(*select_inputs(batch, self.hparams["input_keys"]))

    def predict(self, batch: Dict[str, Any]) -> Tensor:
        """Forward the batch and return the logits tensor (the predictor handed to the inferer)."""
        logits = self.forward(batch)
        assert isinstance(logits, Tensor)
        return logits

    def step(self, batch: Dict[str, Any], stage: str) -> Dict[str, Tensor]:
        """Predict the batch, log the criterion loss, and return the logits, targets and loss."""
        logits = self.predict(batch)
        target = batch[self.hparams["target_key"]].long()

        assert self.criterion is not None
        loss = self.criterion(logits, target)
        batch_size = int(batch[DataKeys.BATCH][-1]) + 1
        self.log(f"{stage}/loss", loss, prog_bar=True, batch_size=batch_size, sync_dist=stage != "train")
        return {"preds": logits, "target": target, "loss": loss}

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> Tensor:
        """Run the shared `step` and return the loss to optimize."""
        return self.step(batch, "train")["loss"]

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, Any]:
        """Return the evaluation predictions and targets, plus the batch's `metric_input_keys`."""
        return self._attach_metric_inputs(self._eval_step(batch, "val"), batch)

    def test_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, Any]:
        """Return the inferer's predictions and targets, plus the batch's `metric_input_keys`."""
        return self._attach_metric_inputs(self._eval_step(batch, "test"), batch)

    def _eval_step(self, batch: Dict[str, Any], stage: str) -> Dict[str, Any]:
        if stage == "test":
            preds = self.inferer(batch, predictor=self.predict)
            return {"preds": preds, "target": batch[self.hparams["target_key"]].long()}

        outputs = self.step(batch, stage)
        return {"preds": outputs["preds"], "target": outputs["target"]}

    def _attach_metric_inputs(self, outputs: Dict[str, Any], batch: Dict[str, Any]) -> Dict[str, Any]:
        for key in self.hparams["metric_input_keys"]:
            if key not in batch:
                raise KeyError(
                    f"Metric input key {key!r} not found in the batch (available keys: {sorted(batch)}); "
                    "check the module's `metric_input_keys`."
                )

            outputs[key] = batch[key]
        return outputs

    def configure_optimizers(self) -> Any:
        """Build the configured optimizer (over `param_groups` when given) and its optional scheduler."""
        if self._optimizer is None:
            raise RuntimeError(
                "No `optimizer` was provided, so this module is evaluation-only (benchmark mode); "
                "pass `optimizer=` to train."
            )

        params = generate_param_groups(self, **self._param_groups) if self._param_groups else self.parameters()
        optimizer = self._optimizer(params)
        if self._scheduler is None:
            return optimizer

        scheduler = {"scheduler": self._scheduler(optimizer), "interval": self.hparams["scheduler_interval"]}
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


class LitClassificationModel(LitModel):
    """LightningModule for a point cloud classification model, built from the registry.

    Args:
        name: Registered classification model name (e.g. `pointnet2-ssg.modelnet40.xu-yan`); built via
            `create_model(name, task="classification")`.
        **kwargs: Forwarded to the base `LitModel` (e.g. `optimizer`, `scheduler`, `criterion`) and
            `create_model` (e.g. `pretrained=True`, or registry-hparam overrides).
    """

    def __init__(self, name: str, **kwargs: Any) -> None:
        super().__init__(name, task="classification", **kwargs)


class _LitSegmentationModel(LitModel):
    """Per-point training and evaluation shared by `LitSemanticSegmentationModel` and `LitPartSegmentationModel`.

    Args:
        name: Registered segmentation model name; built via `create_model(name, task=task)`.
        task: Registry of the model, `"semantic-segmentation"` or `"part-segmentation"`.
        inverse_key: Batch-dict key of the source-to-predictor row map written by the transform (`inverse`; see
            the transforms module docs on sampling keys). When set, eval predictions are broadcast to source
            resolution (`preds[batch[inverse_key]]`) and scored against `origin_target_key`; the loss stays at
            predictor resolution against `target_key`. Multi-scene batches need the key in the loader's
            `cat_keys` so the per-scene maps can be offset into the packed layout; the datamodule adds it.
        origin_target_key: Batch-dict key of the source-resolution labels scored with `inverse_key`; required
            with it.
        target_key: Batch-dict key of the per-point labels.
        **kwargs: Forwarded to the base `LitModel` (e.g. `inferer`, `optimizer`, `criterion`) and
            `create_model` (e.g. `pretrained=True`, or registry-hparam overrides).
    """

    def __init__(
        self,
        name: str,
        task: Literal["semantic-segmentation", "part-segmentation"],
        inverse_key: Optional[str] = None,
        origin_target_key: Optional[str] = None,
        target_key: str = DataKeys.SEGMENT,
        **kwargs: Any,
    ) -> None:
        if (inverse_key is None) != (origin_target_key is None):
            raise ValueError("`inverse_key` and `origin_target_key` go together; pass both or neither.")

        super().__init__(name, task=task, target_key=target_key, **kwargs)
        # Lightning serializes an `Enum` hparam by name, so a reloaded `hparams.yaml` would carry `"INVERSE"`.
        self.inverse_key = None if inverse_key is None else str(inverse_key)
        self.origin_target_key = None if origin_target_key is None else str(origin_target_key)
        self.save_hyperparameters({"inverse_key": self.inverse_key, "origin_target_key": self.origin_target_key})

    def forward(self, batch: Dict[str, Any]) -> Tensor:
        out = super().forward(batch)
        assert isinstance(out, Tensor)
        return out

    def _eval_step(self, batch: Dict[str, Any], stage: str) -> Dict[str, Any]:
        outputs = super()._eval_step(batch, stage)
        preds, target = outputs["preds"], outputs["target"]
        point_batch = batch[DataKeys.BATCH]
        if self.inverse_key is not None:
            assert self.origin_target_key is not None
            inverse = self._batched_inverse(batch)
            preds = preds[inverse]
            target = batch[self.origin_target_key].long()
            point_batch = point_batch[inverse]

        return {"preds": preds, "target": target, "batch": point_batch}

    def _batched_inverse(self, batch: Dict[str, Any]) -> Tensor:
        """Per-scene inverse maps index into their own scene's rows; offset them by the rows of the scenes
        collated before (`collate` concatenates the inverse key as-is, and its `cat_keys` scene index says
        which scene each raw point belongs to)."""
        assert self.inverse_key is not None
        inverse = batch[self.inverse_key]
        inverse_batch = batch.get(f"batch_{self.inverse_key}")
        if inverse_batch is None:
            if int(batch[DataKeys.BATCH][-1]) > 0:
                raise RuntimeError(
                    f"`inverse_key={self.inverse_key!r}` on a multi-scene batch needs the per-point scene "
                    f"index `batch_{self.inverse_key}`; add {self.inverse_key!r} to the datamodule's "
                    "`cat_keys` (or use an eval batch size of 1)."
                )

            return inverse
        return offset_index(inverse, inverse_batch, batch[DataKeys.BATCH])


class LitSemanticSegmentationModel(_LitSegmentationModel):
    """LightningModule for a point cloud semantic segmentation model, built from the registry.

    Args:
        name: Registered semantic segmentation model name; built via
            `create_model(name, task="semantic-segmentation")`.
        inverse_key: Batch-dict key of the source-to-predictor row map written by the transform (`inverse`; see
            the transforms module docs on sampling keys). When set, eval predictions are broadcast to source
            resolution (`preds[batch[inverse_key]]`) and scored against `origin_target_key`; the loss stays at
            predictor resolution against `target_key`. Multi-scene batches need the key in the loader's
            `cat_keys` so the per-scene maps can be offset into the packed layout; the datamodule adds it.
        origin_target_key: Batch-dict key of the source-resolution labels scored with `inverse_key`; required
            with it.
        target_key: Batch-dict key of the per-point labels.
        **kwargs: Forwarded to the base `LitModel` (e.g. `inferer`, `optimizer`, `criterion`) and
            `create_model` (e.g. `pretrained=True`, or registry-hparam overrides).
    """

    def __init__(
        self,
        name: str,
        inverse_key: Optional[str] = None,
        origin_target_key: Optional[str] = None,
        target_key: str = DataKeys.SEGMENT,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name,
            task="semantic-segmentation",
            inverse_key=inverse_key,
            origin_target_key=origin_target_key,
            target_key=target_key,
            **kwargs,
        )


class LitPartSegmentationModel(_LitSegmentationModel):
    """LightningModule for a part segmentation model, built from the registry.

    The model also reads the one-hot object category, which the registered `input_keys` of part segmentation models
    list (`("x", "pos", "batch", "category")`).

    Args:
        name: Registered part segmentation model name; built via `create_model(name, task="part-segmentation")`.
        inverse_key: Batch-dict key of the source-to-predictor row map written by the transform (`inverse`; see
            the transforms module docs on sampling keys). When set, eval predictions are broadcast to source
            resolution (`preds[batch[inverse_key]]`) and scored against `origin_target_key`; the loss stays at
            predictor resolution against `target_key`. Multi-scene batches need the key in the loader's
            `cat_keys` so the per-scene maps can be offset into the packed layout; the datamodule adds it.
        origin_target_key: Batch-dict key of the source-resolution labels scored with `inverse_key`; required
            with it.
        target_key: Batch-dict key of the per-point labels.
        **kwargs: Forwarded to the base `LitModel` (e.g. `inferer`, `optimizer`, `criterion`) and
            `create_model` (e.g. `pretrained=True`, or registry-hparam overrides).
    """

    def __init__(
        self,
        name: str,
        inverse_key: Optional[str] = None,
        origin_target_key: Optional[str] = None,
        target_key: str = DataKeys.SEGMENT,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name,
            task="part-segmentation",
            inverse_key=inverse_key,
            origin_target_key=origin_target_key,
            target_key=target_key,
            **kwargs,
        )


class LitDetectionModel(LitModel):
    r"""LightningModule for a 3D object detection model, built from the registry.

    Detection breaks the shared classification/segmentation loop in three places, so this subclass
    overrides them and reuses the base for everything else (model construction, `forward`, optimizer
    wiring, `training_step`):

    - the loss is either a ready-built `nn.Module` (the general case: an anchor / center / set-matching loss
      built with its geometry params) or a factory completed at build time with the
      model's head-geometry params (the `VoteNetLoss` carve-out, which reads `num_heading_bins`,
      `num_size_clusters`, `num_classes`, `mean_sizes` off the model); without a `criterion` the module is
      evaluation-only (no loss is logged, training raises);
    - `step` (training only) feeds the whole forward output and the batch to the loss, which returns a dict
      of named components (each logged), and reports the total `loss`;
    - the eval steps are metric-driven, not loss-driven: they run the model's raw `decode` (`detect`, through
      the `inferer` on test batches, e.g. a `TTADetectionInferer`), postprocess it (optional `min_points`
      filter, drop boxes below `score_threshold`, per-class 3D `nms3d` at `nms_iou` on the rotated BEV IoU
      when `nms_rotated`, and the indoor per-class expansion when `decode` emits `class_probs`), and pair
      the result with the ground truth for a `MetricCallback` (e.g. `BoxMeanAveragePrecision`,
      `BoxAveragePrecision`); any other per-box `decode` entry (e.g. the nuScenes heads' `velocity`) is
      filtered alongside the boxes and kept in the predictions dict, and when the batch carries
      `DataKeys.CALIB` / `DataKeys.IMAGE_SHAPE` (stacked per-frame $(B, 3, 4)$ / $(B, 2)$) the sub-25 px
      `projected_ignore_mask` of the surviving boxes is attached as the predictions' `ignore_mask` (the KITTI
      min-height rule); the ground-truth boxes are `DataKeys.BOX` packed as $(K, 7)$ rows
      $[c_x, c_y, c_z, d_x, d_y, d_z, \theta]$ (full extents, counter-clockwise heading $\theta$), with per-box
      classes under `label_key`. No loss is computed at validation, so a two-stage detector whose inference
      forward differs from its training forward (its eval output carries decoded proposals, not loss targets)
      validates cleanly.

    A model is swappable as long as it returns a prediction dict from `forward` and a raw `Detection3D`
    from `decode(output)`, and (for training) is paired with a `criterion(output, data)`.

    Args:
        name: Registered detection model name; built via `create_model(name, task="detection")`.
        criterion: The training loss, in one of two forms. A ready-built `nn.Module` is used as-is (the
            general case: build it with its geometry params, e.g. `AnchorHeadLoss`). A callable
            factory is completed with the model's head-geometry params, i.e. called as
            `criterion(num_heading_bins=..., num_size_clusters=..., num_classes=..., mean_sizes=...)` (the
            `VoteNetLoss` carve-out). Either way its `forward(output, data)` returns a dict whose `loss`
            entry is the total to optimize. Leave `None` to benchmark a detector whose training loss is not
            ported.
        score_threshold: Minimum score to keep a decoded box in the eval postprocess. When `decode` emits
            `class_scores`, every (box, class) pair above it is kept and suppressed per class on its own score.
        nms_iou: IoU threshold of the per-class 3D NMS in the eval postprocess.
        nms_rotated: Suppress on the exact rotated BEV IoU instead of the axis-aligned 3D IoU (see
            `nms3d`); the KITTI outdoor protocol.
        min_points: Optional minimum number of points inside a decoded box for it to be kept (the
            VoteNet / 3DETR indoor protocol uses $5$).
        label_key: Batch-dict key of the per-box ground-truth class labels (defaults to `DataKeys.LABEL`).
        ignore_mask_key: Optional batch-dict key of a per-box ignore mask forwarded to the metric with the
            ground truth (KITTI-style ignore regions).
        **kwargs: Forwarded to `create_model` and the base (e.g. `optimizer`, `scheduler`, `input_keys`,
            `inferer`). The `inferer` runs `detect` on test batches and returns raw detections in the
            coordinates of the batch, which the postprocess above filters like a single pass: a
            `DetectionInferer` or the default `SimpleInferer`.

    Raises:
        TypeError: If `inferer` is a `SegmentationInferer`.
    """

    inferer_families = (DetectionInferer,)

    def __init__(
        self,
        name: str,
        *,
        criterion: Union[nn.Module, Callable[..., nn.Module], None] = None,
        score_threshold: float = 0.05,
        nms_iou: float = 0.25,
        nms_rotated: bool = False,
        min_points: Optional[int] = None,
        label_key: str = DataKeys.LABEL,
        ignore_mask_key: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(name, task="detection", **kwargs)
        self.save_hyperparameters(
            {
                "score_threshold": score_threshold,
                "nms_iou": nms_iou,
                "nms_rotated": nms_rotated,
                "min_points": min_points,
                "label_key": label_key,
                "ignore_mask_key": ignore_mask_key,
            }
        )

        # The base registered a placeholder loss; drop it so the configured criterion can take its place,
        # including `None` or a non-Module test double.
        del self.criterion
        if criterion is None:
            self.criterion = None
        elif isinstance(criterion, nn.Module):
            self.criterion = criterion
        else:
            self.criterion = criterion(
                num_heading_bins=self.model.num_heading_bins,
                num_size_clusters=self.model.num_size_clusters,
                num_classes=self.model.num_classes,
                mean_sizes=self.model.mean_sizes,
            )

        self.score_threshold = score_threshold
        self.nms_iou = nms_iou
        self.nms_rotated = nms_rotated
        self.min_points = min_points
        self.label_key = label_key
        self.ignore_mask_key = ignore_mask_key

    def step(self, batch: Dict[str, Any], stage: str) -> Dict[str, Any]:
        """Forward the batch, log every named loss component, and return the output and the total loss."""
        output = self.forward(batch)
        if self.criterion is None:
            if stage == "train":
                raise RuntimeError(
                    "No `criterion` was provided, so this module is evaluation-only, pass `criterion=` to train it."
                )

            return {"output": output}

        losses = self.criterion(output, batch)
        batch_size = int(batch[DataKeys.BATCH][-1]) + 1
        for key, value in losses.items():
            self.log(f"{stage}/{key}", value, prog_bar=True, batch_size=batch_size, sync_dist=stage != "train")

        return {"output": output, "loss": losses["loss"]}

    def detect(self, batch: Dict[str, Any]) -> Detection3D:
        """Forward the batch and decode the raw detections (the predictor handed to the inferer)."""
        output = self.forward(batch)
        return self.model.decode(output)

    def _eval_step(self, batch: Dict[str, Any], stage: str) -> Dict[str, Any]:
        det: Detection3D = self.inferer(batch, predictor=self.detect) if stage == "test" else self.detect(batch)
        keep = det["scores"] > self.score_threshold
        if self.min_points is not None:
            counts = count_points_in_boxes(
                batch[DataKeys.POS],
                det["boxes"],
                pos_batch=batch[DataKeys.BATCH],
                box_batch=det["batch"],
            )
            keep = keep & (counts >= self.min_points)

        index = keep.nonzero().squeeze(1)
        scores, labels = det["scores"][index], det["labels"][index]
        if "class_scores" in det:
            # Every (box, class) pair above the threshold is a candidate, suppressed on its own class score.
            pair, labels = (det["class_scores"][index] > self.score_threshold).nonzero(as_tuple=True)
            index = index[pair]
            scores = det["class_scores"][index, labels]
        boxes, det_batch = det["boxes"][index], det["batch"][index]

        idx = nms3d(boxes, scores, self.nms_iou, labels=labels, batch=det_batch, rotated=self.nms_rotated)
        extras: Dict[str, Tensor] = {}
        for key, value in det.items():
            if key in ("boxes", "scores", "labels", "batch", "class_probs", "class_scores"):
                continue

            assert isinstance(value, Tensor)
            extras[key] = value[index][idx]

        preds: Dict[str, Tensor] = {
            "boxes": boxes[idx],
            "scores": scores[idx],
            "labels": labels[idx],
            "batch": det_batch[idx],
            **extras,
        }

        if "class_probs" in det:
            # Indoor AP convention: score every surviving box against each class by its class probability.
            probs = det["class_probs"][index][idx]
            num_classes = probs.size(-1)
            preds = {
                "boxes": boxes[idx].repeat_interleave(num_classes, dim=0),
                "scores": (probs * scores[idx, None]).reshape(-1),
                "labels": torch.arange(num_classes, device=probs.device).repeat(idx.numel()),
                "batch": det_batch[idx].repeat_interleave(num_classes),
                **{key: value.repeat_interleave(num_classes, dim=0) for key, value in extras.items()},
            }

        if DataKeys.CALIB in batch and DataKeys.IMAGE_SHAPE in batch:
            preds["ignore_mask"] = projected_ignore_mask(
                preds["boxes"],
                batch[DataKeys.CALIB][preds["batch"]],
                batch[DataKeys.IMAGE_SHAPE][preds["batch"]],
            )

        target: Boxes3D = {
            "boxes": batch[DataKeys.BOX],
            "labels": batch[self.label_key].long(),
            "batch": batch[DataKeys.BATCH_BOX],
        }

        if self.ignore_mask_key is not None:
            target["ignore_mask"] = batch[self.ignore_mask_key]
        return {"preds": preds, "target": target}
