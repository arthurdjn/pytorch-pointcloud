"""Benchmark RegionPLC annotation-free segmentation on ScanNet, over the 17 classes without wall, floor and other."""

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
from torch_pointcloud.metrics import accuracy, confusion_matrix, intersection_over_union
from torch_pointcloud.models import OpenVocabularySegmentationModel, create_model, model_info
from torch_pointcloud.utils.data import DataKeys, PointCloudDataLoader
from torch_pointcloud.utils.random import seed_everything, set_determinism

CUDA_AVAILABLE = torch.cuda.is_available()
CPU_COUNT = os.cpu_count()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"
NUM_WORKERS = CPU_COUNT // 2 if CPU_COUNT is not None else 0
SEED = 42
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


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    set_determinism(tf32=False)

    print(f"Benchmarking model {args.model!r} on ScanNet (split={args.split!r})!")
    model, info = create_model(args.model, task="open-vocabulary-segmentation", pretrained=True, return_info=True)
    weights = info["weights"]
    assert weights is not None
    spelling = SPELLING.get(weights["text_model"], {})
    prompts = [weights["prompt_template"].format(spelling.get(name, name)) for name in CLASSES]
    text = embed_prompts(prompts, weights["text_model"], weights["text_revision"])
    dataloader = configure_dataloader(args)

    num_scenes = len(dataloader.dataset)  # type: ignore[arg-type]
    print(f"Test set: {num_scenes} scenes  (single pass, scored at full resolution)")
    metrics = evaluate(model, text, dataloader, args.device)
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


@torch.no_grad()
def embed_prompts(prompts: List[str], name: str, revision: str) -> Tensor:
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    text_model = CLIPTextModelWithProjection.from_pretrained(name, revision=revision)
    tokens = tokenizer(prompts, padding=True, return_tensors="pt")
    return F.normalize(text_model(**tokens).text_embeds, dim=-1)


def configure_dataset(args: Namespace) -> Dataset:
    transform = model_info(args.model, task="open-vocabulary-segmentation")["transform"]
    assert transform is not None
    # ScanNet20 classes 2-18 (cabinet to bathtub) become 0-16; wall (0), floor (1) and otherfurniture (19) become -1.
    transform = T.Compose([transform, T.Relabel(keys=DataKeys.ORIGIN_SEGMENT, labels=range(2, 19), default=-1)])

    dataset: Dataset
    dataset = ScanNet20(
        root=args.root,
        split=args.split,
        transform=transform,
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
    text: Tensor,
    dataloader: DataLoader,
    device: str,
) -> Dict[str, Any]:
    model.to(device).eval()
    text = text.to(device)
    num_classes = len(text)
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)

    pbar = tqdm(dataloader, total=len(dataloader), desc="Testing")
    for data in pbar:
        data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
        embeddings = model(data[DataKeys.X], data[DataKeys.POS_GRID], data[DataKeys.BATCH])
        preds = (embeddings @ text.t()).argmax(dim=1)[data[DataKeys.INVERSE]]
        cm += confusion_matrix(preds.cpu(), data[DataKeys.ORIGIN_SEGMENT].cpu(), num_classes, ignore_index=-1)
        pbar.set_postfix({"mIoU": f"{intersection_over_union(cm):.4f}"})

    return {
        "test/mIoU": intersection_over_union(cm),
        "test/mAcc": accuracy(cm, average="macro"),
        "test/oa": accuracy(cm),
    }


if __name__ == "__main__":
    main()
