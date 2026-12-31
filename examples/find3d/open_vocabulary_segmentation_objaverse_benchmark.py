"""Benchmark Find3D zero-shot part segmentation on Objaverse-General and ShapeNetPart-V2, one object at a time."""

import os
from argparse import ArgumentParser, Namespace
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast, SiglipTextModel

from torch_pointcloud.config import DATA_DIR
from torch_pointcloud.datasets import ObjaverseGeneral
from torch_pointcloud.metrics import confusion_matrix, intersection_over_union
from torch_pointcloud.models import OpenVocabularySegmentationModel, create_model, model_info
from torch_pointcloud.utils.data import DataKeys, PointCloudDataLoader
from torch_pointcloud.utils.random import seed_everything, set_determinism

CUDA_AVAILABLE = torch.cuda.is_available()
CPU_COUNT = os.cpu_count()
DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"
NUM_WORKERS = CPU_COUNT // 2 if CPU_COUNT is not None else 0
SEED = 23


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    set_determinism(tf32=False)

    print(f"Benchmarking model {args.model!r} on Objaverse (subset={args.subset!r})!")
    model, info = create_model(args.model, task="open-vocabulary-segmentation", pretrained=True, return_info=True)
    weights = info["weights"]
    assert weights is not None
    # The `AutoTokenizer` of SigLIP needs `sentencepiece`; this one reads the `tokenizer.json` of the checkpoint.
    tokenizer = PreTrainedTokenizerFast.from_pretrained(weights["text_model"], revision=weights["text_revision"])
    text_model = SiglipTextModel.from_pretrained(weights["text_model"], revision=weights["text_revision"])
    dataloader = configure_dataloader(args)

    print(f"Test set: {len(dataloader.dataset)} objects, each queried with its own parts")  # type: ignore[arg-type]
    metrics = evaluate(model, tokenizer, text_model, weights["prompt_template"], dataloader, args.device)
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
    transform = model_info(args.model, task="open-vocabulary-segmentation")["transform"]

    dataset: Dataset
    dataset = ObjaverseGeneral(root=args.root, subset=args.subset, transform=transform, download=args.download)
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
    tokenizer: PreTrainedTokenizerFast,
    text_model: SiglipTextModel,
    prompt_template: str,
    dataloader: DataLoader,
    device: str,
) -> Dict[str, Any]:
    model.to(device).eval()
    ious: List[float] = []

    pbar = tqdm(dataloader, total=len(dataloader), desc="Testing")
    for data in pbar:
        data = {key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()}
        parts = data[DataKeys.PART_NAME][0]
        prompts = [prompt_template.format(part, data[DataKeys.CATEGORY_NAME][0]) for part in parts]
        tokens = tokenizer(prompts, padding="max_length", return_tensors="pt")
        text = F.normalize(text_model(tokens.input_ids).pooler_output, dim=-1).to(device)

        embeddings = model(data[DataKeys.X], data[DataKeys.POS_GRID], data[DataKeys.BATCH])
        scores = embeddings @ text.t()
        # A point that no part matches (every cosine below zero) stays unlabelled, the dataset's label 0.
        scores = torch.cat([scores.new_zeros(scores.shape[0], 1), scores], dim=1)
        preds = scores.argmax(dim=1)[data[DataKeys.INVERSE]]
        cm = confusion_matrix(preds.cpu(), data[DataKeys.ORIGIN_SEGMENT].cpu(), len(parts) + 1)
        # The unlabelled points count in the union of a part but are not scored; a part absent from both is skipped.
        part_iou = intersection_over_union(cm, average="none", zero_division=float("nan"))[1:]
        ious.append(part_iou.nanmean().item())
        pbar.set_postfix({"mIoU": f"{sum(ious) / len(ious):.4f}"})

    return {"test/mIoU": sum(ious) / len(ious)}


if __name__ == "__main__":
    main()
