"""Benchmark RegionPLC annotation-free segmentation on ScanNet, over the 17 classes without wall, floor and other."""

import os
from argparse import ArgumentParser, Namespace
from typing import Any, Dict, List

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

import torch_pointcloud.transforms as T
from torch_pointcloud.config import DATA_DIR
from torch_pointcloud.datasets import ScanNet20
from torch_pointcloud.inferers import SimpleInferer
from torch_pointcloud.layers import CLIPTextEncoder
from torch_pointcloud.metrics import accuracy, confusion_matrix, intersection_over_union
from torch_pointcloud.models import OpenVocabularySegmentationModel, create_model
from torch_pointcloud.utils.data import DataKeys, PointCloudDataLoader
from torch_pointcloud.utils.random import seed_everything, set_determinism

CUDA_AVAILABLE = torch.cuda.is_available()
CPU_COUNT = os.cpu_count()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"
NUM_WORKERS = CPU_COUNT // 2 if CPU_COUNT is not None else 0
SEED = 42
VOXEL_SIZE = 0.02
# The ScanNet20 classes the annotation-free setup scores, spelled as the authors prompt them; wall, floor and
# otherfurniture are left out of the vocabulary and of the score.
CLASSES = (
    "cabinet",
    "bed",
    "chair",
    "sofa",
    "table",
    "door",
    "window",
    "bookshelf",
    "picture",
    "counter",
    "desk",
    "curtain",
    "refrigerator",
    "showercurtain",
    "toilet",
    "sink",
    "bathtub",
)
# The CLIP ViT-B/16 checkpoints were scored with ScanNet's own spelling of a class name, the ViT-B/32 ones with CLASSES.
SPELLING = {"openai/clip-vit-base-patch16": {"refrigerator": "refridgerator"}}

# ScanNet20 labels 3-19 (cabinet to bathtub) become 0-16; unannotated, wall (1), floor (2) and otherfurniture (20) -1.
TRANSFORM = T.Compose(
    [
        T.Relabel(keys=DataKeys.SEGMENT, labels=range(3, 20), default=-1),
        T.Normalize(keys=DataKeys.COLOR, mean=[127.5, 127.5, 127.5], std=[127.5, 127.5, 127.5]),
        T.CopyItems(keys=DataKeys.POS, dst_keys="pos_centered"),
        T.Shift(keys="pos_centered", method="centroid"),
        T.Cat(keys=[DataKeys.COLOR, "pos_centered"], dst_key=DataKeys.X, dim=1),
    ]
)
INFERER_TRANSFORM = T.Voxelize(
    pos_key=DataKeys.POS,
    pos_reduce="first",
    size=VOXEL_SIZE,
    origin="min",
    keys=[DataKeys.X],
    reduce="mean",
    dst_pos_grid_key=DataKeys.POS_GRID,
    dst_inverse_key=DataKeys.INVERSE,
)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    set_determinism(tf32=False)

    print(f"Benchmarking model {args.model!r} on ScanNet (split={args.split!r})!")
    model, info = create_model(args.model, task="open-vocabulary-segmentation", pretrained=True, return_info=True)
    weights = info["weights"]
    assert weights is not None
    text_encoder = CLIPTextEncoder(weights["text_model"], revision=weights["text_revision"])
    spelling = SPELLING.get(weights["text_model"], {})
    prompts = [weights["prompt_template"].format(spelling.get(name, name)) for name in CLASSES]
    inferer = SimpleInferer(transform=INFERER_TRANSFORM, inverse_key=DataKeys.INVERSE)
    dataloader = configure_dataloader(args)

    num_scenes = len(dataloader.dataset)  # type: ignore[arg-type]
    print(f"Test set: {num_scenes} scenes  (single pass, scored at full resolution)")
    metrics = evaluate(model, text_encoder, prompts, dataloader, inferer, args.device)
    print("\nResults:")
    for key, value in metrics.items():
        print(f"  {key:<24} {value:.4f}")


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Benchmark RegionPLC annotation-free segmentation on ScanNet.")
    parser.add_argument("--model", default="regionplc-sparseunet32.scannet20.cvmi-lab", help="Registered model name")
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--root", default=DATA_DIR, help="Dataset root directory.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--seed", default=SEED, type=int)
    parser.add_argument("--num-workers", default=NUM_WORKERS, type=int)
    parser.add_argument("--limit", default=None, type=int, help="Evaluate at most this many scenes.")
    parser.add_argument("--download", action="store_true", help="Download ScanNet if missing.")
    parser.add_argument("--force-process", action="store_true", help="Force re-processing the dataset.")
    return parser.parse_args()


def configure_dataset(args: Namespace) -> Dataset:
    dataset: Dataset
    dataset = ScanNet20(
        root=args.root,
        split=args.split,
        transform=TRANSFORM,
        download=args.download,
        force_process=args.force_process,
        num_workers=args.num_workers,
        use_axis_alignment=False,
    )
    if args.limit is not None:
        n = min(int(args.limit), len(dataset))
        dataset = Subset(dataset, range(n))
        print(f"Evaluating on a subset of the first {n} scenes.")

    return dataset


def configure_dataloader(args: Namespace) -> DataLoader:
    dataset = configure_dataset(args)
    return PointCloudDataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)


@torch.no_grad()
def evaluate(
    model: OpenVocabularySegmentationModel,
    text_encoder: CLIPTextEncoder,
    prompts: List[str],
    dataloader: DataLoader,
    inferer: SimpleInferer,
    device: str,
) -> Dict[str, Any]:
    model.to(device).eval()
    text = text_encoder.to(device)(prompts)
    num_classes = len(prompts)
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)

    def predictor(d: Dict[str, Any]) -> Tensor:
        embeddings = model(d[DataKeys.X], d[DataKeys.POS_GRID], d[DataKeys.BATCH])
        return embeddings @ text.t()

    pbar = tqdm(dataloader, total=len(dataloader), desc="Testing")
    for data in pbar:
        data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
        logits = inferer(data, predictor=predictor)
        preds = logits.argmax(dim=1)
        cm += confusion_matrix(preds.cpu(), data[DataKeys.SEGMENT].cpu(), num_classes, ignore_index=-1)
        pbar.set_postfix({"mIoU": f"{intersection_over_union(cm):.4f}"})

    return {
        "test/mIoU": intersection_over_union(cm),
        "test/mAcc": accuracy(cm, average="macro"),
        "test/oa": accuracy(cm),
    }


if __name__ == "__main__":
    main()
