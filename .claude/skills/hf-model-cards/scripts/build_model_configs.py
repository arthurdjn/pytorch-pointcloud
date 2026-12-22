"""Write the `config.json` of every pretrained checkpoint in the registry.

One `config.json` is written next to the card in `<cache>/<checkpoint>/`, the directory that mirrors the checkpoint's
Hub repository. It holds the registry entry as data: the name, task, `hparams` and `input_keys` that `create_model`
resolves, and the dataset, metrics, classes, author and license of the weights. Push it with
`upload_model_hub.py --configs`. A kept repository (weights now loaded from the authors' file, see
`hub_common.kept_checkpoints`) gets the config of the entry its weights are registered under today, so `name` in the
file is the registered name even when the repository carries a former one.

Usage:
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/build_model_configs.py --out /tmp/cards
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/build_model_configs.py --only "pointnext-*" --out /tmp/cards
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/build_model_configs.py   # write into the models cache
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from hub_common import check_repo_root, config_path, kept_checkpoints, kept_config_path, registered_checkpoints
from huggingface_hub import HfApi

from torch_pointcloud.config import MODELS_DIR
from torch_pointcloud.models._registry import Task


def render(name: str, task: Task, entry: Dict[str, Any]) -> str:
    """The `config.json` text of a checkpoint: its registry entry without the entry point, transform, pinned URL and
    weight filter function."""
    config: Dict[str, Any] = {
        "library_name": "torch-pointcloud",
        "name": name,
        "task": task,
        "hparams": entry["hparams"],
        "input_keys": list(entry["input_keys"]),
    }
    config.update({k: v for k, v in entry["weights"].items() if k not in ("url", "pretrained_filter_fn")})
    return json.dumps(config, indent=2) + "\n"


def build(out_dir: Optional[Path], only: str) -> None:
    """Write a `config.json` for every registered checkpoint matching `only` that ships pretrained weights, and for
    every kept repository matching `only`."""
    written = 0
    for name, (task, entry) in registered_checkpoints(only).items():
        path = config_path(entry["weights"], out_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render(name, task, entry))
        written += 1
    kept = kept_checkpoints(HfApi(), only)
    for repo, (task, name, entry) in kept.items():
        path = kept_config_path(repo, out_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render(name, task, entry))
    print(f"Wrote {written} configs and {len(kept)} kept configs to {Path(out_dir or MODELS_DIR).as_posix()}")


def main() -> None:
    check_repo_root()
    parser = argparse.ArgumentParser(description="Write the config.json of the pretrained checkpoints.")
    parser.add_argument("--only", default="*", help="Glob over checkpoint names (default: all).")
    parser.add_argument("--out", default=None, type=Path, help="Write elsewhere than the models cache.")
    args = parser.parse_args()
    build(args.out, args.only)


if __name__ == "__main__":
    main()
