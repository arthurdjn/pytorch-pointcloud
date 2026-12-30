"""Benchmark OpenScene zero-shot segmentation on ScanNet with the authors' five randomly augmented passes."""

import os
from argparse import ArgumentParser, Namespace
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
from transformers import AutoTokenizer, CLIPTextModelWithProjection

import torch_pointcloud.transforms as T
from torch_pointcloud.config import DATA_DIR
from torch_pointcloud.datasets import ScanNet20
from torch_pointcloud.inferers import Inferer, SimpleInferer, TTASegmentationInferer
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
NUM_PASSES = 5
# The ScanNet20 classes as the authors prompt them: "shower curtain" with a space and the bare "other" for
# otherfurniture, so `SCANNET20_CLASSES` is not reused.
CLASSES = (
    "wall",
    "floor",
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
    "shower curtain",
    "toilet",
    "sink",
    "bathtub",
)

TRANSFORM = T.Compose([T.Relabel(keys=DataKeys.SEGMENT, labels=range(1, 21), default=-1)])
VOXELIZE = T.Voxelize(
    pos_key=DataKeys.POS,
    pos_reduce="first",
    size=VOXEL_SIZE,
    keys=DataKeys.BATCH,
    reduce="first",
    dst_pos_grid_key=DataKeys.POS_GRID,
    dst_inverse_key=DataKeys.INVERSE,
)
# The authors' evaluation voxelizes each pass after a random rotation and scale of the scene.
TTA_TRANSFORM = T.Compose(
    [
        T.RandomRotate(keys=DataKeys.POS, angle_range=(-180.0 / 64, 180.0 / 64), axis=0),
        T.RandomRotate(keys=DataKeys.POS, angle_range=(-180.0 / 64, 180.0 / 64), axis=1),
        T.RandomRotate(keys=DataKeys.POS, angle_range=(-180.0, 180.0), axis=2),
        T.RandomScale(keys=DataKeys.POS, scale_range=(0.9, 1.1)),
    ]
)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    set_determinism(tf32=False)

    print(f"Benchmarking model {args.model!r} on ScanNet (split={args.split!r})!")
    model, info = create_model(args.model, task="open-vocabulary-segmentation", pretrained=True, return_info=True)
    weights = info["weights"]
    assert weights is not None
    prompts = [weights["prompt_template"].format(name) for name in CLASSES] + ["other"]
    text = embed_prompts(prompts, weights["text_model"], weights["text_revision"])
    inferer = configure_inferer(args)
    dataloader = configure_dataloader(args)

    num_scenes = len(dataloader.dataset)  # type: ignore[arg-type]
    protocol = "single pass" if args.simple else f"{NUM_PASSES} randomly rotated and scaled passes"
    print(f"Test set: {num_scenes} scenes  ({protocol}, scored at full resolution)")
    metrics = evaluate(model, text, dataloader, inferer, args.device)
    print("\nResults:")
    for key, value in metrics.items():
        print(f"  {key:<24} {value:.4f}")


def parse_args() -> Namespace:
    parser = ArgumentParser(description="Benchmark OpenScene zero-shot segmentation on ScanNet.")
    parser.add_argument("--model", default="openscene-openseg.scannet20.songyou-peng", help="Registered model name")
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--root", default=DATA_DIR, help="Dataset root directory.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--seed", default=SEED, type=int)
    parser.add_argument("--num-workers", default=NUM_WORKERS, type=int)
    parser.add_argument("--limit", default=None, type=int, help="Evaluate at most this many scenes.")
    parser.add_argument("--download", action="store_true", help="Download ScanNet if missing.")
    parser.add_argument("--force-process", action="store_true", help="Force re-processing the dataset.")
    parser.add_argument(
        "--simple",
        action="store_true",
        help="Predict each point in one pass, without test-time augmentation.",
    )
    return parser.parse_args()


@torch.no_grad()
def embed_prompts(prompts: List[str], name: str, revision: str) -> Tensor:
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    text_model = CLIPTextModelWithProjection.from_pretrained(name, revision=revision)
    tokens = tokenizer(prompts, padding=True, return_tensors="pt")
    return F.normalize(text_model(**tokens).text_embeds, dim=-1)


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


def configure_inferer(args: Namespace) -> Inferer:
    if args.simple:
        return SimpleInferer()
    return TTASegmentationInferer(
        base=SimpleInferer(), transforms=TTA_TRANSFORM, num_passes=NUM_PASSES, aggregate="mean"
    )


@torch.no_grad()
def evaluate(
    model: OpenVocabularySegmentationModel,
    text: Tensor,
    dataloader: DataLoader,
    inferer: Inferer,
    device: str,
) -> Dict[str, Any]:
    model.to(device).eval()
    text = text.to(device)
    num_classes = len(text)
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)

    def predictor(d: Dict[str, Any]) -> Tensor:
        voxels = VOXELIZE(d)
        embeddings = model(None, voxels[DataKeys.POS_GRID], voxels[DataKeys.BATCH])
        return (embeddings @ text.t())[voxels[DataKeys.INVERSE]]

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
