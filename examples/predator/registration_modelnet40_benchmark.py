"""Benchmark Predator on random ModelNet40 registration pairs."""

import os
from argparse import ArgumentParser, Namespace
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

import torch_pointcloud.transforms as T
from torch_pointcloud.config import DATA_DIR
from torch_pointcloud.datasets import ModelNet40Hdf5
from torch_pointcloud.datasets.modelnet import MODELNET40_CLASSES
from torch_pointcloud.metrics import alignment_error, rotation_error, translation_error
from torch_pointcloud.models import PredatorRegistration, create_model
from torch_pointcloud.utils.data import DataKeys, PointCloudDataLoader
from torch_pointcloud.utils.random import seed_everything, set_determinism

CUDA_AVAILABLE = torch.cuda.is_available()
CPU_COUNT = os.cpu_count()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"
NUM_WORKERS = CPU_COUNT // 2 if CPU_COUNT is not None else 0
SEED = 42
NUM_POINTS = 717
# Fraction of each shape a view keeps. The authors cut ModelLoNet through the centroid instead of keeping exactly half.
KEEP_RATIOS = {"ModelNet": 0.7, "ModelLoNet": 0.5}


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
        print(f"  {key:<8} {value:.3f}")


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Benchmark Predator registration on ModelNet40 pairs.")
    parser.add_argument("--model", default="predator.modelnet40.prs-eth", help="Registered registration model")
    parser.add_argument("--benchmark", default="ModelNet", choices=sorted(KEEP_RATIOS))
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--root", default=DATA_DIR, help="Dataset root directory.")
    parser.add_argument("--seed", default=SEED, type=int)
    parser.add_argument("--batch-size", default=4, type=int)
    parser.add_argument("--num-workers", default=NUM_WORKERS, type=int)
    parser.add_argument("--limit", default=None, type=int, help="Evaluate at most this many pairs.")
    parser.add_argument("--download", action="store_true", help="Download the dataset if missing.")
    return parser.parse_args()


# Random pairs, not the authors' fixed ones: the scores change with --seed and --num-workers.
def configure_dataset(args: Namespace) -> Dataset:
    dataset: Dataset
    transform = T.Compose(
        [
            T.KeepItems(keys=DataKeys.POS),
            T.CopyItems(keys=DataKeys.POS, dst_keys=DataKeys.REF_POS),
            T.RandomPlaneCrop(pos_key=DataKeys.POS, ratio=KEEP_RATIOS[args.benchmark]),
            T.RandomPlaneCrop(pos_key=DataKeys.REF_POS, ratio=KEEP_RATIOS[args.benchmark]),
            T.RandomRotate(keys=DataKeys.POS, angle_range=(0.0, 45.0), axis=2, dst_transform_key=DataKeys.TRANSFORM),
            T.RandomRotate(keys=DataKeys.POS, angle_range=(0.0, 45.0), axis=1, dst_transform_key=DataKeys.TRANSFORM),
            T.RandomRotate(keys=DataKeys.POS, angle_range=(0.0, 45.0), axis=0, dst_transform_key=DataKeys.TRANSFORM),
            T.RandomTranslate(keys=DataKeys.POS, translation_range=(-0.5, 0.5), dst_transform_key=DataKeys.TRANSFORM),
            T.RandomSample(keys=DataKeys.POS, num_samples=NUM_POINTS),
            T.RandomSample(keys=DataKeys.REF_POS, num_samples=NUM_POINTS),
            T.RandomJitter(keys=[DataKeys.POS, DataKeys.REF_POS], sigma=0.01, clip=0.05),
        ]
    )
    # The categories unseen in training, the last 20 labels.
    dataset = ModelNet40Hdf5(
        root=args.root,
        train=False,
        classes=MODELNET40_CLASSES[20:],
        transform=transform,
        download=args.download,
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
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        cat_keys=[DataKeys.REF_POS],
        stack_keys=[DataKeys.TRANSFORM],
    )


def configure_model(args: Namespace) -> PredatorRegistration:
    model = create_model(args.model, task="registration", pretrained=True)
    assert isinstance(model, PredatorRegistration)
    return model


@torch.no_grad()
def evaluate(model: PredatorRegistration, dataloader: DataLoader, device: str) -> Dict[str, float]:
    """Mean rotation error, translation error and alignment error (the RMSE of the paper) over the pairs."""
    model.to(device).eval()
    rotation_errors: List[torch.Tensor] = []
    translation_errors: List[torch.Tensor] = []
    alignment_errors: List[torch.Tensor] = []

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
        transform = model.decode(output)["transform"]
        target = torch.linalg.inv(data[DataKeys.TRANSFORM])  # back from the motion applied to the source
        rotation_errors.append(rotation_error(transform, target))
        translation_errors.append(translation_error(transform, target))
        alignment_errors.append(alignment_error(data[DataKeys.POS], transform, target, batch=data[DataKeys.BATCH]))

    return {
        "RRE": torch.cat(rotation_errors).mean().item(),
        "RTE": torch.cat(translation_errors).mean().item(),
        "RMSE": torch.cat(alignment_errors).mean().item(),
    }


if __name__ == "__main__":
    main()
