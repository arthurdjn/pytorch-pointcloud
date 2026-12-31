import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
import torch
from torch import Tensor

from torch_pointcloud.datasets.shapenetpart import ShapeNetPart
from torch_pointcloud.lightning.metrics import (
    BoxAveragePrecision,
    BoxMeanAveragePrecision,
    InstanceAveragePrecision,
    InstancePartMeanIntersectionOverUnion,
    NuScenesDetection,
)
from torch_pointcloud.metrics import (
    box_average_precision,
    box_matches,
    instance_average_precision,
    instance_matches,
    nuscenes_detection_metrics,
    part_intersection_over_union,
    part_mean_intersection_over_union,
)
from torch_pointcloud.metrics.instance_segmentation import InstanceMatches
from torch_pointcloud.metrics.nuscenes import nuscenes_velocity_attributes
from torch_pointcloud.utils.imports import _LIGHTNING_AVAILABLE
from torch_pointcloud.utils.types import Boxes3D, Detection3D, InstanceSegmentation3D

pytestmark = pytest.mark.skipif(not _LIGHTNING_AVAILABLE, reason="lightning is not installed")


def test_box_mean_average_precision_perfect_match_scores_one() -> None:
    """A prediction identical to the ground truth yields `mAP@t = 1.0` at every threshold."""
    metric = BoxMeanAveragePrecision(iou_thresholds=(0.25, 0.5))
    preds: Detection3D = {
        "boxes": torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    target: Boxes3D = {
        "boxes": torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    metric.update(preds, target)
    out = metric.compute()
    assert out["mAP@0.25"] == pytest.approx(1.0)
    assert out["mAP@0.5"] == pytest.approx(1.0)


def test_box_mean_average_precision_reset_clears_state() -> None:
    """`reset` empties the accumulated per-batch records."""
    metric = BoxMeanAveragePrecision()
    pred: Detection3D = {
        "boxes": torch.empty(0, 7),
        "scores": torch.empty(0),
        "labels": torch.empty(0),
        "batch": torch.empty(0),
    }
    target: Boxes3D = {"boxes": torch.empty(0, 7), "labels": torch.empty(0), "batch": torch.empty(0)}
    metric.update(pred, target)
    assert len(metric.matches) == 1
    metric.reset()
    assert metric.matches == []


def test_box_average_precision_matches_each_class_at_its_own_iou() -> None:
    """Both predictions overlap their GT at IoU 2/3: below car's 0.7 (AP 0), above pedestrian's 0.5 (AP 1)."""
    metric = BoxAveragePrecision(iou_per_class={0: 0.7, 1: 0.5}, class_names=["car", "pedestrian"])
    preds: Detection3D = {
        "boxes": torch.tensor([[0.2, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], [5.2, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
        "scores": torch.tensor([0.9, 0.8]),
        "labels": torch.tensor([0, 1]),
        "batch": torch.tensor([0, 0]),
    }
    target: Boxes3D = {
        "boxes": torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], [5.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
        "labels": torch.tensor([0, 1]),
        "batch": torch.tensor([0, 0]),
    }
    metric.update(preds, target)
    out = metric.compute()
    assert out["AP/car"] == pytest.approx(0.0)
    assert out["AP/pedestrian"] == pytest.approx(1.0)
    assert out["mAP"] == pytest.approx(0.5)


def test_instance_part_mean_iou_matches_functional_across_updates() -> None:
    """Updating per packed multi-shape batch accumulates to the functional's result on the whole split."""
    # Airplane (parts 0-3), Table (47-49), Airplane, Knife (22-23), as two packed batches.
    targets = [torch.tensor([0, 1, 2, 47, 47, 48]), torch.tensor([2, 3, 22, 23])]
    preds = [torch.tensor([0, 1, 3, 47, 48, 48]), torch.tensor([2, 2, 22, 23])]
    batches = [torch.tensor([0, 0, 0, 1, 1, 1]), torch.tensor([0, 0, 1, 1])]

    metric = InstancePartMeanIntersectionOverUnion()
    for p, t, b in zip(preds, targets, batches):
        metric.update(p, t, b)
    out = metric.compute()

    part_ids = list(ShapeNetPart.seg_ids.values())
    category = torch.tensor([0, 15, 0, 7])
    batch = torch.cat([batches[0], batches[1] + 2])
    ious = part_intersection_over_union(torch.cat(preds), torch.cat(targets), part_ids, category, batch)
    instance_miou = part_mean_intersection_over_union(ious, category)
    class_miou = part_mean_intersection_over_union(ious, category, average="macro")
    assert out["ins_mIoU"].item() == pytest.approx(instance_miou, abs=1e-6)
    assert out["cls_mIoU"].item() == pytest.approx(class_miou, abs=1e-6)


def test_instance_part_mean_iou_derives_category_from_target() -> None:
    """A shape whose target is a Table part is scored over Table's 3 parts: iou 0 + 0 + 1 (absent) -> 1/3.
    A wrongly derived category (e.g. Airplane's untouched parts) would score 1.0."""
    metric = InstancePartMeanIntersectionOverUnion()
    metric.update(torch.tensor([48]), torch.tensor([47]), torch.tensor([0]))
    out = metric.compute()
    assert out["ins_mIoU"].item() == pytest.approx(1.0 / 3.0)
    assert out["cls_mIoU"].item() == pytest.approx(1.0 / 3.0)


def test_instance_part_mean_iou_scores_only_the_shapes_present() -> None:
    """A shape id missing from `batch` (ids 0 and 2) is no shape: it adds neither an IoU nor a count."""
    part_ids = [[0, 1], [2, 3]]
    preds = torch.tensor([0, 1, 2, 2])
    target = torch.tensor([0, 0, 2, 3])
    gapped = InstancePartMeanIntersectionOverUnion(part_ids=part_ids)
    gapped.update(preds, target, torch.tensor([0, 0, 2, 2]))
    contiguous = InstancePartMeanIntersectionOverUnion(part_ids=part_ids)
    contiguous.update(preds, target, torch.tensor([0, 0, 1, 1]))

    assert gapped.count.tolist() == [1, 1]
    assert torch.equal(gapped.iou_sum, contiguous.iou_sum)
    assert gapped.compute()["ins_mIoU"].item() == pytest.approx(0.25)


def test_instance_part_mean_iou_rejects_an_ignore_label() -> None:
    metric = InstancePartMeanIntersectionOverUnion(part_ids=[[0, 1], [2, 3]])
    with pytest.raises(ValueError, match="part labels"):
        metric.update(torch.tensor([0, 1, 1]), torch.tensor([0, 1, -1]), torch.tensor([0, 0, 0]))


def test_instance_part_mean_iou_accepts_logits() -> None:
    """A `(N, num_classes)` prediction is argmaxed, matching the per-point label input."""
    metric = InstancePartMeanIntersectionOverUnion(part_ids=[[0, 1], [2, 3]])
    target = torch.tensor([0, 1, 2, 3])
    logits = torch.nn.functional.one_hot(torch.tensor([0, 1, 2, 2]), num_classes=4).float()
    metric.update(logits, target, torch.tensor([0, 0, 1, 1]))
    out = metric.compute()
    # Shape 0 perfect -> 1; shape 1: class 2 iou 1/2, class 3 iou 0 -> 1/4.
    assert out["ins_mIoU"].item() == pytest.approx(0.625)
    assert out["cls_mIoU"].item() == pytest.approx(0.625)


def test_instance_part_mean_iou_restrict_to_category_masks_foreign_parts() -> None:
    """With `restrict_to_category`, a logit row whose global argmax is another category's part is argmaxed
    over the shape's own parts instead: shape 1 (parts 2, 3) predicting part 0 falls back to its best own part."""
    target = torch.tensor([0, 1, 2, 3])
    logits = torch.tensor(
        [
            [5.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0],
            [9.0, 0.0, 4.0, 0.0],  # global argmax = part 0 (foreign), own best = part 2 (correct)
            [9.0, 0.0, 0.0, 4.0],
        ]
    )
    batch = torch.tensor([0, 0, 1, 1])
    plain = InstancePartMeanIntersectionOverUnion(part_ids=[[0, 1], [2, 3]])
    plain.update(logits, target, batch)
    restricted = InstancePartMeanIntersectionOverUnion(part_ids=[[0, 1], [2, 3]], restrict_to_category=True)
    restricted.update(logits, target, batch)
    # Plain: shape 1 predicts foreign parts only -> iou 0 + 0 -> (1 + 0) / 2; restricted: both shapes perfect.
    assert plain.compute()["ins_mIoU"].item() == pytest.approx(0.5)
    assert restricted.compute()["ins_mIoU"].item() == pytest.approx(1.0)


def test_box_average_precision_coerces_string_class_keys() -> None:
    """YAML / OmegaConf mappings may carry string keys; they are coerced to `int` class indices."""
    iou_per_class: Dict[Any, float] = {"0": 0.5}
    metric = BoxAveragePrecision(iou_per_class=iou_per_class)
    assert metric.iou_per_class == {0: 0.5}
    preds: Detection3D = {
        "boxes": torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    target: Boxes3D = {
        "boxes": torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    metric.update(preds, target)
    out = metric.compute()
    assert out["AP/0"] == pytest.approx(1.0)
    assert out["mAP"] == pytest.approx(1.0)


def test_box_mean_average_precision_r11_matches_functional_across_updates() -> None:
    """`interpolation` threads through verbatim: multi-update state equals the functional on the same batches."""
    preds: List[Detection3D] = [
        {
            "boxes": torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
            "scores": torch.tensor([0.9]),
            "labels": torch.tensor([0]),
            "batch": torch.tensor([0]),
        },
        {
            "boxes": torch.tensor([[20.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
            "scores": torch.tensor([0.8]),
            "labels": torch.tensor([0]),
            "batch": torch.tensor([0]),
        },
    ]
    targets: List[Boxes3D] = [
        {
            "boxes": torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
            "labels": torch.tensor([0]),
            "batch": torch.tensor([0]),
        },
        {
            "boxes": torch.tensor([[5.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
            "labels": torch.tensor([0]),
            "batch": torch.tensor([0]),
        },
    ]
    metric = BoxMeanAveragePrecision(iou_thresholds=(0.5,), interpolation="r11")
    for pred, target in zip(preds, targets):
        metric.update(pred, target)
    out = metric.compute()
    matches = [box_matches(pred, target) for pred, target in zip(preds, targets)]
    assert out == {"mAP@0.5": box_average_precision(matches, iou_threshold=0.5, interpolation="r11")}
    assert out != {"mAP@0.5": box_average_precision(matches, iou_threshold=0.5)}


def test_box_mean_average_precision_update_ignore_mask_matches_functional() -> None:
    """A mask passed to `update` lands as the predictions' `ignore_mask` entry, excluding flagged boxes."""
    preds: Detection3D = {
        "boxes": torch.tensor([[5.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
        "scores": torch.tensor([0.9, 0.8]),
        "labels": torch.tensor([0, 0]),
        "batch": torch.tensor([0, 0]),
    }
    target: Boxes3D = {
        "boxes": torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    ignore_mask = torch.tensor([True, False])
    metric = BoxMeanAveragePrecision(iou_thresholds=(0.5,))
    metric.update(preds, target, ignore_mask=ignore_mask)
    out = metric.compute()
    masked: Detection3D = {**preds, "ignore_mask": ignore_mask}
    assert out == {"mAP@0.5": box_average_precision([box_matches(masked, target)], iou_threshold=0.5)}
    assert out["mAP@0.5"] == pytest.approx(1.0)
    assert box_average_precision([box_matches(preds, target)], iou_threshold=0.5) == pytest.approx(0.5)


def test_box_average_precision_r11_matches_functional() -> None:
    """`interpolation="r11"` reaches `box_average_precision` (the KITTI 11-point grid, not the all-points AP)."""
    preds: Detection3D = {
        "boxes": torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], [20.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
        "scores": torch.tensor([0.9, 0.8]),
        "labels": torch.tensor([0, 0]),
        "batch": torch.tensor([0, 1]),
    }
    target: Boxes3D = {
        "boxes": torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], [5.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
        "labels": torch.tensor([0, 0]),
        "batch": torch.tensor([0, 1]),
    }
    metric = BoxAveragePrecision(iou_per_class={0: 0.5}, interpolation="r11")
    metric.update(preds, target)
    out = metric.compute()
    matches = [box_matches(preds, target)]
    r11 = box_average_precision(matches, iou_threshold={0: 0.5}, interpolation="r11")
    assert out == {"AP/0": r11, "mAP": r11}
    assert r11 != box_average_precision(matches, iou_threshold={0: 0.5})


def test_box_average_precision_update_ignore_mask_excludes_predictions() -> None:
    """The flagged high-scoring stray box is excluded from scoring instead of counting as a false positive."""
    preds: Detection3D = {
        "boxes": torch.tensor([[5.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
        "scores": torch.tensor([0.9, 0.8]),
        "labels": torch.tensor([0, 0]),
        "batch": torch.tensor([0, 0]),
    }
    target: Boxes3D = {
        "boxes": torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    ignore_mask = torch.tensor([True, False])
    metric = BoxAveragePrecision(iou_per_class={0: 0.5})
    metric.update(preds, target, ignore_mask=ignore_mask)
    out = metric.compute()
    masked: Detection3D = {**preds, "ignore_mask": ignore_mask}
    expected = box_average_precision([box_matches(masked, target)], iou_threshold={0: 0.5})
    assert out == {"AP/0": expected, "mAP": expected}
    assert out["AP/0"] == pytest.approx(1.0)
    assert box_average_precision([box_matches(preds, target)], iou_threshold={0: 0.5}) == pytest.approx(0.5)


def test_nuscenes_detection_matches_functional_across_updates() -> None:
    """Two accumulated batches equal one functional call on the offset-concatenated packed tensors."""
    class_names = ("car", "pedestrian")
    preds: List[Detection3D] = [
        {
            "boxes": torch.tensor([[1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0], [5.0, 5.0, 0.0, 0.8, 0.8, 1.7, 0.0]]),
            "scores": torch.tensor([0.9, 0.8]),
            "labels": torch.tensor([0, 1]),
            "batch": torch.tensor([0, 1]),
            "velocity": torch.tensor([[1.0, 0.0], [0.1, 0.0]]),
        },
        {
            "boxes": torch.tensor([[10.0, 0.7, 0.0, 4.0, 2.0, 1.5, 0.3]]),
            "scores": torch.tensor([0.7]),
            "labels": torch.tensor([0]),
            "batch": torch.tensor([0]),
            "velocity": torch.tensor([[3.0, 0.5]]),
        },
    ]
    targets: List[Boxes3D] = [
        {
            "boxes": torch.tensor([[1.2, 2.0, 0.0, 4.2, 2.0, 1.5, 0.1], [5.0, 5.3, 0.0, 0.8, 0.8, 1.7, 0.0]]),
            "labels": torch.tensor([0, 1]),
            "batch": torch.tensor([0, 1]),
        },
        {
            "boxes": torch.tensor([[10.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.2], [30.0, 30.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
            "labels": torch.tensor([0, 0]),
            "batch": torch.tensor([0, 0]),
        },
    ]
    gt_velocities = [torch.tensor([[1.0, 0.1], [0.0, 0.0]]), torch.tensor([[2.5, 0.5], [0.0, 0.0]])]
    gt_num_points = [torch.tensor([12, 4]), torch.tensor([25, 0])]
    gt_attributes = [torch.tensor([3, 5]), torch.tensor([3, -1])]

    metric = NuScenesDetection(class_names=class_names, dist_thresholds=(0.5, 1.0), tp_threshold=1.0)
    for i in range(2):
        metric.update(
            preds[i],
            targets[i],
            velocity=gt_velocities[i],
            num_points=gt_num_points[i],
            attribute=gt_attributes[i],
        )
    out = metric.compute()

    offsets = [0, 2]
    pred_labels = torch.cat([p["labels"] for p in preds])
    pred_velocity = torch.cat([p["velocity"] for p in preds])
    expected = nuscenes_detection_metrics(
        {
            "boxes": torch.cat([torch.cat([p["boxes"], p["velocity"]], dim=1) for p in preds]),
            "scores": torch.cat([p["scores"] for p in preds]),
            "labels": pred_labels,
            "batch": torch.cat([p["batch"] + offset for p, offset in zip(preds, offsets)]),
        },
        {
            "boxes": torch.cat([torch.cat([t["boxes"], v], dim=1) for t, v in zip(targets, gt_velocities)]),
            "labels": torch.cat([t["labels"] for t in targets]),
            "batch": torch.cat([t["batch"] + offset for t, offset in zip(targets, offsets)]),
        },
        class_names=class_names,
        gt_num_points=torch.cat(gt_num_points),
        pred_attributes=nuscenes_velocity_attributes(pred_labels, pred_velocity, class_names=class_names),
        gt_attributes=torch.cat(gt_attributes),
        dist_thresholds=(0.5, 1.0),
        tp_threshold=1.0,
    )
    assert out == expected


def test_nuscenes_detection_all_or_none_guard_leaves_metric_usable() -> None:
    """A violating update raises before appending any state, so the same update passed correctly
    afterwards still works without a `reset`."""
    preds: Detection3D = {
        "boxes": torch.tensor([[1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    target: Boxes3D = {
        "boxes": torch.tensor([[1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    metric = NuScenesDetection(class_names=("car",))
    metric.update(preds, target, num_points=torch.tensor([5]))
    with pytest.raises(ValueError, match="num_points"):
        metric.update(preds, target)
    assert len(metric.gt_boxes) == 1
    assert len(metric.gt_num_points) == 1
    metric.update(preds, target, num_points=torch.tensor([5]))
    out = metric.compute()
    assert out["mAP"] == pytest.approx(1.0)


def test_nuscenes_detection_counts_radar_points_of_a_box() -> None:
    """A ground-truth box without LiDAR points but with radar points is still scored."""
    preds: Detection3D = {
        "boxes": torch.tensor([[1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    target: Boxes3D = {
        "boxes": torch.tensor([[1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    lidar_only = NuScenesDetection(class_names=("car",))
    lidar_only.update(preds, target, num_points=torch.tensor([0]))
    lidar_and_radar = NuScenesDetection(class_names=("car",))
    lidar_and_radar.update(preds, target, num_points=torch.tensor([0]), num_radar_points=torch.tensor([2]))

    assert lidar_only.compute()["mAP"] == pytest.approx(0.0)
    assert lidar_and_radar.compute()["mAP"] == pytest.approx(1.0)


def test_nuscenes_detection_radar_points_require_lidar_points() -> None:
    preds: Detection3D = {
        "boxes": torch.tensor([[1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    target: Boxes3D = {
        "boxes": torch.tensor([[1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    metric = NuScenesDetection(class_names=("car",))
    with pytest.raises(ValueError, match="num_radar_points"):
        metric.update(preds, target, num_radar_points=torch.tensor([2]))
    assert metric.gt_boxes == []


def test_nuscenes_detection_measures_class_ranges_from_ego_pos() -> None:
    """The second update's box is 49 m from the frame origin but 54 m from its ego position, past the 50 m car range."""
    preds: List[Detection3D] = [
        {
            "boxes": torch.tensor([[49.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
            "scores": torch.tensor([0.9]),
            "labels": torch.tensor([0]),
            "batch": torch.tensor([0]),
        },
        {
            "boxes": torch.zeros((0, 7)),
            "scores": torch.zeros((0,)),
            "labels": torch.zeros((0,), dtype=torch.long),
            "batch": torch.zeros((0,), dtype=torch.long),
        },
    ]
    target: Boxes3D = {
        "boxes": torch.tensor([[49.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    ego_pos = [torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[-5.0, 0.0, 0.0]])]

    frame_origin = NuScenesDetection(class_names=("car",))
    ego_origin = NuScenesDetection(class_names=("car",))
    for i in range(2):
        frame_origin.update(preds[i], target)
        ego_origin.update(preds[i], target, ego_pos=ego_pos[i])
    out = ego_origin.compute()

    expected = nuscenes_detection_metrics(
        preds[0],
        {"boxes": target["boxes"].repeat(2, 1), "labels": torch.tensor([0, 0]), "batch": torch.tensor([0, 1])},
        class_names=("car",),
        origin=torch.cat(ego_pos),
    )
    assert out == expected
    assert out["mAP"] == pytest.approx(1.0)
    assert frame_origin.compute()["mAP"] < 1.0


def test_nuscenes_detection_ego_pos_counts_samples_without_boxes() -> None:
    """A trailing sample with no box on either side still takes its `ego_pos` row, so the next update stays aligned."""
    empty_preds: Detection3D = {
        "boxes": torch.zeros((0, 7)),
        "scores": torch.zeros((0,)),
        "labels": torch.zeros((0,), dtype=torch.long),
        "batch": torch.zeros((0,), dtype=torch.long),
    }
    target: Boxes3D = {
        "boxes": torch.tensor([[49.0, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    metric = NuScenesDetection(class_names=("car",))
    metric.update(empty_preds, target, ego_pos=torch.zeros((2, 3)))
    metric.update(empty_preds, target, ego_pos=torch.tensor([[-5.0, 0.0, 0.0]]))

    expected = nuscenes_detection_metrics(
        empty_preds,
        {"boxes": target["boxes"].repeat(2, 1), "labels": torch.tensor([0, 0]), "batch": torch.tensor([0, 2])},
        class_names=("car",),
        origin=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-5.0, 0.0, 0.0]]),
    )
    assert metric.compute() == expected


def test_instance_part_mean_iou_compute_before_update_returns_zeros() -> None:
    metric = InstancePartMeanIntersectionOverUnion()
    with pytest.warns(UserWarning):
        out = metric.compute()
    assert out["ins_mIoU"] == 0.0
    assert out["cls_mIoU"] == 0.0


def test_nuscenes_detection_reset_restarts_sample_offsets() -> None:
    """`reset` clears the accumulated batches, so scene indices restart at zero."""
    preds: Detection3D = {
        "boxes": torch.tensor([[1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    target: Boxes3D = {
        "boxes": torch.tensor([[1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    metric = NuScenesDetection(class_names=("car",))
    metric.update(preds, target)
    metric.reset()
    assert metric.pred_boxes == []
    metric.update(preds, target)
    expected = nuscenes_detection_metrics(
        {"boxes": preds["boxes"], "scores": preds["scores"], "labels": preds["labels"], "batch": preds["batch"]},
        {"boxes": target["boxes"], "labels": target["labels"], "batch": target["batch"]},
        class_names=("car",),
    )
    assert metric.compute() == expected


def test_nuscenes_detection_derives_pred_attributes_from_velocity() -> None:
    """`compute` fills the prediction attributes from the accumulated pred velocities (the speed
    heuristic), matching the functional called with `nuscenes_velocity_attributes`; without them the
    attribute error would fall back to the full penalty."""
    preds: Detection3D = {
        "boxes": torch.tensor([[1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
        "velocity": torch.tensor([[3.0, 0.0]]),
    }
    target: Boxes3D = {
        "boxes": torch.tensor([[1.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0]]),
        "labels": torch.tensor([0]),
        "batch": torch.tensor([0]),
    }
    gt_velocity = torch.tensor([[3.0, 0.0]])
    gt_attribute = torch.tensor([0])  # vehicle.moving
    metric = NuScenesDetection(class_names=("car",))
    metric.update(preds, target, velocity=gt_velocity, attribute=gt_attribute)
    out = metric.compute()

    velocity_preds: Detection3D = {
        "boxes": torch.cat([preds["boxes"], preds["velocity"]], dim=1),
        "scores": preds["scores"],
        "labels": preds["labels"],
        "batch": preds["batch"],
    }
    velocity_target: Boxes3D = {
        "boxes": torch.cat([target["boxes"], gt_velocity], dim=1),
        "labels": target["labels"],
        "batch": target["batch"],
    }
    expected = nuscenes_detection_metrics(
        velocity_preds,
        velocity_target,
        class_names=("car",),
        pred_attributes=nuscenes_velocity_attributes(preds["labels"], preds["velocity"], class_names=("car",)),
        gt_attributes=gt_attribute,
    )
    assert out == expected
    assert out["mAAE"] == pytest.approx(0.0)
    assert (
        nuscenes_detection_metrics(velocity_preds, velocity_target, class_names=("car",), gt_attributes=gt_attribute)[
            "mAAE"
        ]
        == 1.0
    )


def test_instance_average_precision_matches_functional_across_updates() -> None:
    """Per-scene records accumulated by `update` equal the functional on the same record list."""
    preds1: InstanceSegmentation3D = {
        "mask_index": torch.tensor([[0, 0, 0, 1], [0, 1, 2, 3]]),
        "labels": torch.tensor([0, 1]),
        "scores": torch.tensor([0.9, 0.8]),
        "batch": torch.tensor([0, 0]),
    }
    scene1 = instance_matches(preds1, torch.tensor([0, 0, 0, 1]), torch.tensor([0, 0, 0, 1]))
    preds2: InstanceSegmentation3D = {
        "mask_index": torch.tensor([[0, 0], [0, 1]]),
        "labels": torch.tensor([0]),
        "scores": torch.tensor([0.7]),
        "batch": torch.tensor([0]),
    }
    scene2 = instance_matches(preds2, torch.tensor([0, 0, 1]), torch.tensor([0, 0, 1]))
    metric = InstanceAveragePrecision(num_classes=2, class_names=["chair", "table"], min_points=1)
    metric.update(scene1)
    metric.update(scene2)
    out = metric.compute()
    matches = [scene1, scene2]
    per_class = instance_average_precision(matches, average="none", class_names=["chair", "table"], min_points=1)
    assert out == {
        "AP/chair": per_class["chair"],
        "AP/table": per_class["table"],
        "mAP": instance_average_precision(matches, num_classes=2, min_points=1),
        "mAP@0.5": instance_average_precision(matches, iou_threshold=0.5, num_classes=2, min_points=1),
        "mAP@0.25": instance_average_precision(matches, iou_threshold=0.25, num_classes=2, min_points=1),
    }


def test_nuscenes_detection_compute_without_updates() -> None:
    metric = NuScenesDetection(class_names=["car", "truck"])
    out = metric.compute()
    assert out["mAP"] == 0.0
    assert out["NDS"] == 0.0


def test_nuscenes_detection_rejects_intermittent_extras() -> None:
    metric = NuScenesDetection(class_names=["car"])
    preds: Detection3D = {
        "boxes": torch.rand(2, 7),
        "scores": torch.rand(2),
        "labels": torch.zeros(2, dtype=torch.long),
        "batch": torch.zeros(2, dtype=torch.long),
    }
    target: Boxes3D = {
        "boxes": torch.rand(1, 7),
        "labels": torch.zeros(1, dtype=torch.long),
        "batch": torch.zeros(1, dtype=torch.long),
    }
    metric.update(preds, target, num_points=torch.tensor([5]))
    with pytest.raises(ValueError, match="every update"):
        metric.update(preds, target)


def _scene(seed: int, wrong: bool = False) -> Tuple[Detection3D, Boxes3D]:
    """Six cars and their predictions, all right or all taken from the cars of another seed."""

    def boxes(seed: int) -> Tensor:
        center = torch.rand(6, 2, generator=torch.Generator().manual_seed(seed)) * 60 - 30
        return torch.cat([center, torch.zeros(6, 1), torch.full((6, 3), 2.0), torch.zeros(6, 1)], dim=1)

    index = torch.zeros(6, dtype=torch.long)
    target: Boxes3D = {"boxes": boxes(seed), "labels": index, "batch": index}
    preds: Detection3D = {
        "boxes": boxes(seed + 100 if wrong else seed),
        "scores": torch.linspace(0.1, 0.9, 6),
        "labels": index,
        "batch": index,
    }
    return preds, target


def _instances(seed: int) -> Tuple[InstanceMatches]:
    """Two instances of 150 points, the second one predicted from a random share of its points."""
    instance = torch.arange(2).repeat_interleave(150)
    kept = (instance == 0) | (torch.rand(300, generator=torch.Generator().manual_seed(seed)) < 0.6)
    preds: InstanceSegmentation3D = {
        "mask_index": torch.stack([instance[kept], kept.nonzero().squeeze(1)]),
        "labels": torch.zeros(2, dtype=torch.long),
        "scores": torch.tensor([0.5, 0.9]),
        "batch": torch.zeros(2, dtype=torch.long),
    }
    return (instance_matches(preds, instance, torch.zeros(300, dtype=torch.long)),)


def _metric_updates() -> Dict[str, Tuple[Any, List[Any]]]:
    """Every metric with three updates. The predictions of the first scene lie on the cars of the third one."""
    scenes: List[Any] = [_scene(1, wrong=True), _scene(0), _scene(101)]
    scenes[2][0]["scores"] = scenes[2][0]["scores"] / 2
    return {
        "box_map": (BoxMeanAveragePrecision(), scenes),
        "box_ap": (BoxAveragePrecision(iou_per_class={0: 0.5}), scenes),
        "nuscenes": (NuScenesDetection(class_names=["car"]), scenes),
        "instance": (InstanceAveragePrecision(num_classes=1), [_instances(seed) for seed in range(3)]),
    }


_METRICS = [pytest.param(name, id=name) for name in ("box_map", "box_ap", "nuscenes", "instance")]


@pytest.mark.parametrize("name", _METRICS)
def test_metric_with_updates_hashes_and_moves(name: str) -> None:
    """`nn.Module` hashes and moves the metrics a `LightningModule` holds as attributes."""
    metric, updates = _metric_updates()[name]
    for update in updates:
        metric.update(*update)
    expected = metric.compute()
    hash(metric)
    assert metric.to("cpu").compute() == expected


@pytest.mark.parametrize("name", _METRICS)
def test_metric_call_accumulates_like_update(name: str) -> None:
    """`metric(...)` returns the score of one batch and accumulates it as `metric.update(...)` does."""
    metric, updates = _metric_updates()[name]
    called = metric.clone()
    for update in updates:
        metric.update(*update)
        called(*update)
    assert called.compute() == metric.compute()


def _score_process(rank: int, folder: str) -> None:
    torch.distributed.init_process_group("gloo", init_method=f"file://{folder}/init", rank=rank, world_size=2)
    scores = {}
    for name, (metric, updates) in _metric_updates().items():
        for update in updates[:2] if rank == 0 else updates[2:]:
            metric.update(*update)
        scores[name] = metric.compute()
    Path(folder, f"{rank}.json").write_text(json.dumps(scores))
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="gloo is not available")
def test_metrics_over_two_processes_match_one_process(tmp_path: Path) -> None:
    """Two updates on one process and one on the other score as the three updates on a single process."""
    torch.multiprocessing.spawn(_score_process, args=(str(tmp_path),), nprocs=2)  # type: ignore[attr-defined, no-untyped-call]

    expected = {}
    for name, (metric, updates) in _metric_updates().items():
        for update in updates:
            metric.update(*update)
        expected[name] = metric.compute()
    for rank in range(2):
        assert json.loads((tmp_path / f"{rank}.json").read_text()) == expected
