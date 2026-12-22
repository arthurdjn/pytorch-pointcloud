"""Replay `test_pretrained_model` for registered checkpoints and describe how the output differs from its snapshot.

The pytest failure only prints the largest absolute difference. This prints how many rows moved, whether the
predicted classes changed, and (with `--against`) which model inputs differ from a batch saved on another checkout.
"""

import argparse
import importlib
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Optional, Tuple

import torch
from safetensors.torch import load_file
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

import torch_pointcloud
from torch_pointcloud.models import create_model
from torch_pointcloud.utils.data import collate, select_inputs
from torch_pointcloud.utils.imports import _TORCHSPARSE_AVAILABLE


def main() -> None:
    args = parse_args()
    repo = args.repo if args.repo is not None else repository_root()
    snapshots = args.snapshots if args.snapshots is not None else repo / "tests" / "data" / "models"
    sys.path.insert(0, str(repo))
    conftest = importlib.import_module("tests.conftest")
    test_module = importlib.import_module("tests.models.test_pretrained")
    entries = {name: (task, dataset_name) for name, task, dataset_name in test_module.PRETRAINED_MODELS}

    print(f"library={Path(torch_pointcloud.__file__).resolve().parents[2]}")
    print(f"tests={repo / 'tests'}")
    print(f"snapshots={snapshots}")
    print(f"device={args.device} atol={test_module.ATOL} rtol={test_module.RTOL}")
    configure_torchsparse()

    num_failed = 0
    for name in args.names:
        if name not in entries:
            print(f"{name}: not in PRETRAINED_MODELS, its snapshot test builds its own input (run it with pytest -k)")
            num_failed += 1
            continue

        task, dataset_name = entries[name]
        try:
            batch, input_keys = replay(name, task, dataset_name, args.device, conftest)
        except Exception as error:
            print(f"{name}: ERROR {type(error).__name__}: {error}")
            num_failed += 1
            continue

        if args.save is not None:
            args.save.mkdir(parents=True, exist_ok=True)
            torch.save(batch, args.save / f"{name}.pt")

        expected = load_file(str(snapshots / f"{name}.safetensors"))["output"]
        passed = describe_output(name, batch["output"], expected, test_module.ATOL, test_module.RTOL)
        num_failed += 0 if passed else 1
        if args.against is not None and (args.against / f"{name}.pt").exists():
            describe_inputs(batch, torch.load(args.against / f"{name}.pt"), input_keys)

    sys.exit(1 if num_failed else 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay pretrained snapshot tests and describe the differences.")
    parser.add_argument("names", nargs="+", help="Registered checkpoint names listed in PRETRAINED_MODELS.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repo", type=Path, default=None, help="Checkout whose tests and fixtures are replayed.")
    parser.add_argument(
        "--snapshots", type=Path, default=None, help="Snapshot directory, default <repo>/tests/data/models."
    )
    parser.add_argument("--save", type=Path, default=None, help="Save the collated batch and the output per name.")
    parser.add_argument("--against", type=Path, default=None, help="Compare each batch with one saved by --save.")
    return parser.parse_args()


def repository_root() -> Path:
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True)
    return Path(root.stdout.strip())


def configure_torchsparse() -> None:
    """Same kernel map mode as the autouse fixture of the test module."""
    if not _TORCHSPARSE_AVAILABLE:
        return

    conv_config = importlib.import_module("torchsparse.nn.functional").conv_config
    config = conv_config.get_default_conv_config()
    config.kmap_mode = "hashmap"
    conv_config.set_global_conv_config(config)


def build_dataset(conftest: ModuleType, dataset_name: str, transform: Any, root: Path) -> Dataset:
    if dataset_name == "nuscenes_lidarseg":
        return conftest.nuscenes_lidarseg_dataset(root, transform=transform)

    return getattr(conftest, f"{dataset_name}_dataset")(transform=transform)


def replay(
    name: str, task: str, dataset_name: str, device: str, conftest: ModuleType
) -> Tuple[Dict[str, Tensor], Tuple[str, ...]]:
    """The first collated batch of the fixture dataset with the model output on it, and the model input keys."""
    model, info = create_model(name, task=task, pretrained=True, return_info=True)  # type: ignore[call-overload]
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as root:
        dataset = build_dataset(conftest, dataset_name, info["transform"], Path(root))
        data = next(iter(DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate)))

    data = {key: value.to(device) if hasattr(value, "to") else value for key, value in data.items()}
    model = model.to(device).eval()
    with torch.no_grad():
        output = model(*select_inputs(data, info["input_keys"]))

    if isinstance(output, dict):
        output = list(output.values())
    if isinstance(output, (tuple, list)):
        output = torch.cat([tensor.flatten().float() for tensor in output])

    batch = {str(key): value.detach().cpu() for key, value in data.items() if torch.is_tensor(value)}
    batch["output"] = output.detach().cpu().contiguous().to(torch.float32)
    return batch, tuple(str(key) for key in info["input_keys"])


def count_rows(mask: Tensor) -> Tuple[int, int]:
    """Number of rows holding a true element and number of rows; a 1D tensor counts its elements."""
    rows = mask.reshape(mask.shape[0], -1).any(dim=1) if mask.dim() > 1 else mask
    return int(rows.sum()), int(rows.numel())


def describe_output(name: str, actual: Tensor, expected: Tensor, atol: float, rtol: float) -> bool:
    if actual.shape != expected.shape:
        print(f"{name}: FAIL shape {tuple(expected.shape)} -> {tuple(actual.shape)}")
        return False

    difference = (actual - expected).abs()
    close = torch.isclose(actual, expected, atol=atol, rtol=rtol)
    rows_off, num_rows = count_rows(~close)
    status = "PASS" if bool(close.all()) else "FAIL"
    line = (
        f"{name}: {status} max_abs_diff={difference.max().item():.6g} "
        f"mean_abs_diff={difference.mean().item():.3g} rows_off={rows_off}/{num_rows}"
    )
    if actual.dim() == 2:
        agreement = (actual.argmax(dim=1) == expected.argmax(dim=1)).float().mean().item()
        line += f" argmax_agreement={agreement:.4f}"
    print(line)
    return status == "PASS"


def describe_inputs(batch: Dict[str, Tensor], reference: Dict[str, Tensor], input_keys: Tuple[str, ...]) -> None:
    """Print, key by key, how the collated batch differs from the one saved on another checkout.

    Rows are compared in place, so a transform that reorders the points reports every row after the first move.
    """
    for key in sorted(set(batch) | set(reference)):
        label = f"{key} (model input)" if key in input_keys else key
        current: Optional[Tensor] = batch.get(key)
        saved: Optional[Tensor] = reference.get(key)
        if current is None or saved is None:
            print(f"  {label}: only in the {'saved' if current is None else 'current'} batch")
        elif current.shape != saved.shape:
            print(f"  {label}: shape {tuple(saved.shape)} -> {tuple(current.shape)}")
        elif torch.equal(current, saved):
            print(f"  {label}: equal")
        else:
            rows_off, num_rows = count_rows(current != saved)
            largest = (current.double() - saved.double()).abs().max().item()
            print(f"  {label}: rows_changed={rows_off}/{num_rows} max_abs_diff={largest:.6g}")


if __name__ == "__main__":
    main()
