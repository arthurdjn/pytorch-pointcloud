"""Benchmark CenterPoint on nuScenes with the official detection metrics.

NOTE: the references are the validation scores of the released files in their training logs, with circle NMS; this
script runs the rotated NMS of the configs without `circlenms`. We ran the pillar02 file through MMDetection3D
v1.4.0's `tools/test.py` with that rotated NMS: 48.31 mAP / 59.24 NDS.
"""

import os
from argparse import ArgumentParser, Namespace

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

import torch_pointcloud.transforms as T
from torch_pointcloud.config import DATA_DIR
from torch_pointcloud.datasets import NuScenes, NuScenesMini
from torch_pointcloud.datasets.nuscenes import NUSCENES_DETECTION_CLASSES, velocity_attributes
from torch_pointcloud.metrics import nuscenes_detection_metrics
from torch_pointcloud.models import (
    CenterPointDetection,
    CenterPointPillarsDetection,
    create_model,
    model_info,
)
from torch_pointcloud.ops.box3d import nms3d
from torch_pointcloud.utils.data import DataKeys, PointCloudDataLoader
from torch_pointcloud.utils.random import seed_everything, set_determinism
from torch_pointcloud.utils.types import Boxes3D, Detection3D

CUDA_AVAILABLE = torch.cuda.is_available()
CPU_COUNT = os.cpu_count()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"
NUM_WORKERS = CPU_COUNT // 2 if CPU_COUNT is not None else 0
SEED = 42
MODELS = (
    "centerpoint-voxel01.nuscenes.mmdet3d",
    "centerpoint-voxel0075.nuscenes.mmdet3d",
    "centerpoint-pillar02.nuscenes.mmdet3d",
)
SCORE_THRESHOLD = 0.1
NMS_IOU = 0.2
NMS_MAX_CANDIDATES = 1000
NMS_MAX_KEEP = 83


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    set_determinism(tf32=False)

    print(f"Benchmarking model {args.model!r} on nuScenes ({args.split})!")
    model = configure_model(args)
    dataloader = configure_dataloader(args)

    print(f"Test set: {len(dataloader.dataset)} keyframes")  # type: ignore[arg-type]
    metrics = evaluate(model, dataloader, args.device)
    print("\nResults:")
    for key, value in metrics.items():
        print(f"  {key:<24} {value:.4f}")


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Benchmark CenterPoint 3D detection on nuScenes.")
    parser.add_argument("--model", default=MODELS[0], choices=MODELS, help="Registered detection model name")
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--root", default=DATA_DIR, help="Dataset root directory.")
    parser.add_argument("--split", default="val", choices=("val", "mini"), help="nuScenes `val`, or the mini release.")
    parser.add_argument("--max-sweeps", default=10, type=int, help="LiDAR sweeps per keyframe.")
    parser.add_argument("--seed", default=SEED, type=int)
    parser.add_argument("--batch-size", default=2, type=int)
    parser.add_argument("--num-workers", default=NUM_WORKERS, type=int)
    parser.add_argument("--limit", default=None, type=int, help="Evaluate at most this many keyframes.")
    return parser.parse_args()


def configure_dataset(args: Namespace) -> Dataset:
    dataset: Dataset
    transform = configure_transform(args)
    if args.split == "mini":
        dataset = NuScenesMini(root=args.root, max_sweeps=args.max_sweeps, transform=transform)
    else:
        dataset = NuScenes(root=args.root, split="val", max_sweeps=args.max_sweeps, transform=transform)

    if args.limit is not None:
        n = min(int(args.limit), len(dataset))
        dataset = Subset(dataset, range(n))
        print(f"Evaluating on a subset of the first {n} keyframes.")

    return dataset


def configure_dataloader(args: Namespace) -> DataLoader:
    dataset = configure_dataset(args)
    return PointCloudDataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        cat_keys=[DataKeys.BOX, DataKeys.POS_VOXEL],
    )


def configure_model(args: Namespace) -> CenterPointDetection | CenterPointPillarsDetection:
    model = create_model(args.model, task="detection", pretrained=True)
    assert isinstance(model, (CenterPointDetection, CenterPointPillarsDetection))
    return model


def configure_transform(args: Namespace) -> T.Transform:
    """The registered inference transform of the model."""
    transform = model_info(args.model, task="detection")["transform"]
    assert transform is not None
    return transform


@torch.no_grad()
def evaluate(
    model: CenterPointDetection | CenterPointPillarsDetection, dataloader: DataLoader, device: str
) -> dict[str, float]:
    model.to(device).eval()
    preds: list[Detection3D] = []
    targets: list[Boxes3D] = []
    gt_velocities: list[Tensor] = []
    gt_num_points: list[Tensor] = []
    ego_pos: list[Tensor] = []
    gt_attributes: list[Tensor] = []
    offsets: list[int] = [0]
    # Head of every class: the boxes of a head suppress each other.
    head_index = torch.empty(model.num_classes, dtype=torch.long, device=device)
    for index, group in enumerate(model.head_class_groups):
        head_index[list(group)] = index

    for data in tqdm(dataloader, total=len(dataloader), desc="Testing"):
        data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
        output = model(
            data[DataKeys.VOXEL],
            data[DataKeys.POS_VOXEL],
            data[DataKeys.VOXEL_NUM_POINTS],
            data[f"batch_{DataKeys.POS_VOXEL}"],
        )
        det = model.decode(output)
        keep = det["scores"] > SCORE_THRESHOLD
        boxes, scores, labels, batch = det["boxes"][keep], det["scores"][keep], det["labels"][keep], det["batch"][keep]
        idx = nms3d(
            boxes,
            scores,
            NMS_IOU,
            labels=head_index[labels],
            batch=batch,
            rotated=True,
            max_keep=NMS_MAX_KEEP,
            max_candidates=NMS_MAX_CANDIDATES,
            cap_per_label=True,
        )
        preds.append(
            {
                "boxes": boxes[idx].cpu(),
                "scores": scores[idx].cpu(),
                "labels": labels[idx].cpu(),
                "batch": batch[idx].cpu(),
                "velocity": det["velocity"][keep][idx].cpu(),
            }
        )
        targets.append(
            {
                "boxes": data[DataKeys.BOX].cpu(),
                "labels": data[DataKeys.LABEL].cpu(),
                "batch": data[DataKeys.BATCH_BOX].cpu(),
            }
        )
        gt_velocities.append(data[DataKeys.VELOCITY].cpu())
        gt_num_points.append((data[DataKeys.NUM_POINTS] + data[DataKeys.NUM_RADAR_POINTS]).cpu())
        ego_pos.append(data[DataKeys.EGO_POS].cpu())
        gt_attributes.append(data[DataKeys.ATTRIBUTE].cpu())
        offsets.append(offsets[-1] + len(data[DataKeys.TOKEN]))

    pred_labels = torch.cat([p["labels"] for p in preds])
    pred_velocity = torch.cat([p["velocity"] for p in preds])

    return nuscenes_detection_metrics(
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
        class_names=NUSCENES_DETECTION_CLASSES,
        gt_num_points=torch.cat(gt_num_points),
        pred_attributes=velocity_attributes(pred_labels, pred_velocity),
        gt_attributes=torch.cat(gt_attributes),
        origin=torch.cat(ego_pos),
    )


if __name__ == "__main__":
    main()
