"""Benchmark Predator on 3DMatch / 3DLoMatch with the authors' protocol."""

import os
from argparse import ArgumentParser, Namespace
from collections import defaultdict
from functools import partial
from typing import Callable, Dict, List, Union

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

import torch_pointcloud.transforms as T
from torch_pointcloud.config import DATA_DIR
from torch_pointcloud.datasets import ThreeDMatch
from torch_pointcloud.metrics import (
    feature_matching_recall,
    inlier_ratio,
    registration_recall,
    root_mean_square_alignment_error,
    rotation_error,
    translation_error,
)
from torch_pointcloud.models import PredatorRegistration, create_model
from torch_pointcloud.utils.data import DataKeys, PointCloudDataLoader
from torch_pointcloud.utils.random import seed_everything, set_determinism

CUDA_AVAILABLE = torch.cuda.is_available()
CPU_COUNT = os.cpu_count()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"
NUM_WORKERS = CPU_COUNT // 2 if CPU_COUNT is not None else 0
SEED = 42
MAX_POINTS = 30000
INLIER_RADIUS = 0.1
INLIER_RATIO_THRESHOLD = 0.05
RMSE_THRESHOLD = 0.2

# Fragments of more than 30 000 points are randomly subsampled, as the authors' test loader does.
TRANSFORM = T.Compose(
    [
        T.RandomSample(keys=DataKeys.POS, num_samples=MAX_POINTS, allow_fewer=True),
        T.RandomSample(keys=DataKeys.REF_POS, num_samples=MAX_POINTS, allow_fewer=True),
    ]
)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    set_determinism(tf32=False)

    print(f"Benchmarking model {args.model!r} on {args.benchmark}!")
    model = configure_model(args)
    dataloader = configure_dataloader(args)

    print(f"Test set: {len(dataloader.dataset)} pairs")  # type: ignore[arg-type]
    metrics = evaluate(model, dataloader, args.device)
    print("\nResults:")
    for key, value in metrics.items():
        print(f"  {key:<8} {value:.2f}")


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Benchmark Predator registration on 3DMatch / 3DLoMatch.")
    parser.add_argument("--model", default="predator.3dmatch.prs-eth", help="Registered registration model")
    parser.add_argument("--benchmark", default="3DMatch", choices=["3DMatch", "3DLoMatch"])
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--root", default=DATA_DIR, help="Dataset root directory.")
    parser.add_argument("--seed", default=SEED, type=int)
    parser.add_argument("--num-workers", default=NUM_WORKERS, type=int)
    parser.add_argument("--limit", default=None, type=int, help="Evaluate at most this many pairs.")
    parser.add_argument("--download", action="store_true", help="Download the dataset if missing.")
    parser.add_argument("--force-process", action="store_true", help="Force re-processing the dataset.")
    return parser.parse_args()


def configure_dataset(args: Namespace) -> Dataset:
    dataset: Dataset
    dataset = ThreeDMatch(
        root=args.root,
        split="test",
        benchmark=args.benchmark,
        transform=TRANSFORM,
        download=args.download,
        force_process=args.force_process,
        num_workers=args.num_workers,
    )
    if args.limit is not None:
        n = min(int(args.limit), len(dataset))
        dataset = Subset(dataset, range(n))
        print(f"Evaluating on a subset of the first {n} pairs.")

    return dataset


def configure_dataloader(args: Namespace) -> DataLoader:
    dataset = configure_dataset(args)
    return PointCloudDataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        cat_keys=[DataKeys.REF_POS],
        stack_keys=[DataKeys.TRANSFORM, DataKeys.INFORMATION],
    )


def configure_model(args: Namespace) -> PredatorRegistration:
    model = create_model(args.model, task="registration", pretrained=True)
    assert isinstance(model, PredatorRegistration)
    return model


@torch.no_grad()
def evaluate(model: PredatorRegistration, dataloader: DataLoader, device: str) -> Dict[str, float]:
    """Inlier ratio, feature matching recall, registration recall and the errors of the registered pairs.

    Every number is first averaged within a scene, then over the 8 scenes; the registration recall counts the
    non-consecutive fragment pairs of the benchmark log files, as the 3DMatch evaluation does.
    """
    model.to(device).eval()
    scene_inlier_ratios: Dict[str, List[Tensor]] = defaultdict(list)
    scene_rmse: Dict[str, List[Tensor]] = defaultdict(list)
    scene_rre: Dict[str, List[Tensor]] = defaultdict(list)
    scene_rte: Dict[str, List[Tensor]] = defaultdict(list)

    for data in tqdm(dataloader, total=len(dataloader), desc="Testing"):
        data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
        output = model(
            None,
            data[DataKeys.POS],
            data[DataKeys.BATCH],
            None,
            data[DataKeys.REF_POS],
            data[DataKeys.BATCH_REF_POS],
        )
        registration = model.decode(output)
        transform, target = registration["transform"], data[DataKeys.TRANSFORM]
        scene = data[DataKeys.SCENE][0]

        scene_inlier_ratios[scene].append(
            inlier_ratio(
                registration["src_points"],
                registration["ref_points"],
                target,
                INLIER_RADIUS,
                registration["batch"],
            )
        )

        src_frame, ref_frame = int(data[DataKeys.FRAME][0]), int(data[DataKeys.REF_FRAME][0])
        if src_frame > ref_frame + 1:
            rmse = root_mean_square_alignment_error(transform, target, data[DataKeys.INFORMATION])
            scene_rmse[scene].append(rmse)
            if rmse.item() < RMSE_THRESHOLD:
                scene_rre[scene].append(rotation_error(transform, target))
                scene_rte[scene].append(translation_error(transform, target))

    def scene_mean(values: Dict[str, List[Tensor]], reduce: Callable[[Tensor], Union[Tensor, float]]) -> float:
        return sum(float(reduce(torch.cat(v))) for v in values.values() if v) / max(len(values), 1)

    matching_recall = partial(feature_matching_recall, threshold=INLIER_RATIO_THRESHOLD)
    recall = partial(registration_recall, threshold=RMSE_THRESHOLD)
    return {
        "RR": 100 * scene_mean(scene_rmse, recall),
        "FMR": 100 * scene_mean(scene_inlier_ratios, matching_recall),
        "IR": 100 * scene_mean(scene_inlier_ratios, torch.mean),
        "RRE": scene_mean(scene_rre, torch.mean),
        "RTE": 100 * scene_mean(scene_rte, torch.mean),
    }


if __name__ == "__main__":
    main()
