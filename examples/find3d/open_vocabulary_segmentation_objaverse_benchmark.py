"""Benchmark Find3D zero-shot part segmentation on Objaverse-General and ShapeNetPart-V2, one object at a time."""

import os
from argparse import ArgumentParser, Namespace
from typing import Any, Dict, List

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

import torch_pointcloud.transforms as T
from torch_pointcloud.config import DATA_DIR
from torch_pointcloud.datasets import ObjaverseGeneral
from torch_pointcloud.inferers import SimpleInferer
from torch_pointcloud.layers import SigLIPTextEncoder
from torch_pointcloud.metrics import confusion_matrix, intersection_over_union
from torch_pointcloud.models import OpenVocabularySegmentationModel, create_model
from torch_pointcloud.utils.data import DataKeys, PointCloudDataLoader
from torch_pointcloud.utils.random import seed_everything, set_determinism

CUDA_AVAILABLE = torch.cuda.is_available()
CPU_COUNT = os.cpu_count()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"
NUM_WORKERS = CPU_COUNT // 2 if CPU_COUNT is not None else 0
SEED = 23
VOXEL_SIZE = 0.02

# The objects are Y-up; the model reads them Z-up, centered on the ground, with the normals as stored.
TRANSFORM = T.Compose(
    [
        T.Rotate(keys=DataKeys.POS, angle=90.0, axis=0),
        T.Rotate(keys=DataKeys.POS, angle=180.0, axis=2),
        T.Shift(keys=DataKeys.POS, method="bbox", axes=[0, 1]),
        T.Shift(keys=DataKeys.POS, method="min", axes=[2]),
        T.Normalize(keys=DataKeys.COLOR, mean=[127.5, 127.5, 127.5], std=[127.5, 127.5, 127.5]),
        T.Cat(keys=[DataKeys.COLOR, DataKeys.NORMAL], dst_key=DataKeys.X, dim=1),
    ]
)
INFERER_TRANSFORM = T.Voxelize(
    pos_key=DataKeys.POS,
    pos_reduce="first",
    size=VOXEL_SIZE,
    method="fnv",
    keys=[DataKeys.X],
    reduce="first",
    dst_pos_grid_key=DataKeys.POS_GRID,
    dst_inverse_key=DataKeys.INVERSE,
)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    set_determinism(tf32=False)

    print(f"Benchmarking model {args.model!r} on Objaverse (subset={args.subset!r})!")
    model, info = create_model(args.model, task="open-vocabulary-segmentation", pretrained=True, return_info=True)
    weights = info["weights"]
    assert weights is not None
    text_encoder = SigLIPTextEncoder(weights["text_model"], revision=weights["text_revision"])
    inferer = SimpleInferer(transform=INFERER_TRANSFORM, inverse_key=DataKeys.INVERSE)
    dataloader = configure_dataloader(args)

    print(f"Test set: {len(dataloader.dataset)} objects, each queried with its own parts")  # type: ignore[arg-type]
    metrics = evaluate(model, text_encoder, weights["prompt_template"], dataloader, inferer, args.device)
    print("\nResults:")
    for key, value in metrics.items():
        print(f"  {key:<24} {value:.4f}")


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Benchmark Find3D zero-shot part segmentation on Objaverse.")
    parser.add_argument("--model", default="find3d.objaverse.ziqi-ma", help="Registered model name")
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--root", default=DATA_DIR, help="Dataset root directory.")
    parser.add_argument("--subset", default="general", choices=["general", "shapenetpart"])
    parser.add_argument("--seed", default=SEED, type=int)
    parser.add_argument("--num-workers", default=NUM_WORKERS, type=int)
    parser.add_argument("--limit", default=None, type=int, help="Evaluate at most this many objects.")
    parser.add_argument("--download", action="store_true", help="Download the benchmark if missing.")
    return parser.parse_args()


def configure_dataset(args: Namespace) -> Dataset:
    dataset: Dataset
    dataset = ObjaverseGeneral(root=args.root, subset=args.subset, transform=TRANSFORM, download=args.download)
    if args.limit is not None:
        n = min(int(args.limit), len(dataset))
        dataset = Subset(dataset, range(n))
        print(f"Evaluating on a subset of the first {n} objects.")

    return dataset


def configure_dataloader(args: Namespace) -> DataLoader:
    dataset = configure_dataset(args)
    return PointCloudDataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)


@torch.no_grad()
def evaluate(
    model: OpenVocabularySegmentationModel,
    text_encoder: SigLIPTextEncoder,
    prompt_template: str,
    dataloader: DataLoader,
    inferer: SimpleInferer,
    device: str,
) -> Dict[str, Any]:
    model.to(device).eval()
    text_encoder.to(device)
    ious: List[float] = []

    pbar = tqdm(dataloader, total=len(dataloader), desc="Testing")
    for data in pbar:
        data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
        parts = data[DataKeys.PART_NAME][0]
        text = text_encoder([prompt_template.format(part, data[DataKeys.CATEGORY_NAME][0]) for part in parts])

        def predictor(d: Dict[str, Any]) -> Tensor:
            embeddings = model(d[DataKeys.X], d[DataKeys.POS_GRID], d[DataKeys.BATCH])
            return embeddings @ text.t()

        scores = inferer(data, predictor=predictor)
        # A point that no part matches (every cosine below zero) stays unlabelled, the dataset's label 0.
        scores = torch.cat([scores.new_zeros(scores.shape[0], 1), scores], dim=1)
        cm = confusion_matrix(scores.argmax(dim=1).cpu(), data[DataKeys.SEGMENT].cpu(), len(parts) + 1)
        # The unlabelled points count in the union of a part but are not scored; a part absent from both is skipped.
        part_iou = intersection_over_union(cm, average="none", zero_division=float("nan"))[1:]
        ious.append(part_iou.nanmean().item())
        pbar.set_postfix({"mIoU": f"{sum(ious) / len(ious):.4f}"})

    return {"test/mIoU": sum(ious) / len(ious)}


if __name__ == "__main__":
    main()
