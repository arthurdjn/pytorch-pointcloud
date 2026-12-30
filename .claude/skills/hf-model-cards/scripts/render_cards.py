"""Render the model card and the `config.json` of registered checkpoints into `build/cards`."""

import argparse
import json
import re
import shutil
import sys
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import jinja2
from huggingface_hub import EvalResult, ModelCardData

import torch_pointcloud
from torch_pointcloud.models import WeightsDict, create_model
from torch_pointcloud.models._registry import _REGISTERED_MODELS, ModelDict, Task
from torch_pointcloud.utils.conversion import ensure_tuple

ORGANIZATION = "torch-pointcloud"
ROOT = Path(torch_pointcloud.__file__).resolve().parents[2]
OUT = ROOT / "build" / "cards"
ASSETS = Path(__file__).resolve().parents[1] / "assets"

DATA = json.loads((ASSETS / "cards.json").read_text())
PAPERS = json.loads((ROOT / "docs" / "data" / "papers.json").read_text())
CITATIONS = {m[1]: m[0] for m in re.finditer(r"^@\w+\{(.+?),.*?^\}", (ASSETS / "refs.bib").read_text(), re.M | re.S)}
TEMPLATE = jinja2.Template(
    (ASSETS / "card.md.jinja").read_text(),
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
    undefined=jinja2.StrictUndefined,
)

CHECKPOINTS = {
    name: (task, entry, entry["weights"])
    for task, entries in _REGISTERED_MODELS.items()
    for name, entry in entries.items()
    if entry["weights"]
}
HOSTED = [
    name for name, (_, _, weights) in CHECKPOINTS.items() if str(weights["url"]).startswith(f"hf://{ORGANIZATION}/")
]


def matches(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatchcase(name, pattern) for pattern in patterns)


def format_metrics(weights: WeightsDict) -> str:
    return ", ".join(f"{metric} {value:g}" for metric, value in weights.get("metrics", {}).items())


def metric_type(metric: str) -> str:
    return next((kind for pattern, kind in DATA["metrics"].items() if fnmatchcase(metric, pattern)), "accuracy")


def base_model(name: str, task: Task) -> Optional[str]:
    """The registered checkpoint that a fine-tuned one started from."""
    if task == "pretraining":
        return None

    family, _, author = name.split(".")
    parents = [f"{family}.{stage}.{author}" for stage in ("labeled-hybrid", "pretrain")]
    return next((f"{ORGANIZATION}/{parent}" for parent in parents if parent in CHECKPOINTS and parent != name), None)


def sample_keys(entry: ModelDict) -> List[str]:
    """The keys that the transform and the model read before a transform step has written them."""
    transform = entry["transform"]
    read: Set[str] = set()
    written: Set[str] = set()
    for step in getattr(transform, "transforms", ensure_tuple(transform) if transform else ()):
        fields = {k: ensure_tuple(v) for k, v in vars(step).items() if k == "keys" or k.endswith(("_key", "_keys"))}
        read |= {key for k, keys in fields.items() if not k.startswith("dst_") for key in keys} - written
        written |= {key for k, keys in fields.items() if k.startswith("dst_") for key in keys}

    read |= set(entry["input_keys"]) - written
    return [key for key in DATA["sample"] if key in read]


def card_metadata(name: str, tag: str) -> ModelCardData:
    task_name, _, weights = CHECKPOINTS[name]
    task, dataset = DATA["tasks"][task_name], DATA["datasets"][weights["dataset"]]
    results = [
        EvalResult(task["type"], dataset["tag"], dataset["title"], metric_type(metric), value, metric_name=metric)
        for metric, value in weights.get("metrics", {}).items()
    ]
    return ModelCardData(
        license=weights["license"].lower(),
        library_name=ORGANIZATION,
        tags=["point-cloud", "3d", "pytorch", ORGANIZATION, tag, task["tag"]],
        datasets=[dataset["tag"]],
        base_model=base_model(name, task_name),
        eval_results=results or None,
        model_name=name if results else None,
    )


def card_context(name: str) -> Dict[str, Any]:
    """The values of the template that do not need the model."""
    task_name, entry, weights = CHECKPOINTS[name]
    module = entry["fn"].__module__
    module_name = module.rsplit(".", 1)[-1]
    architecture = {"tag": module_name.replace("_", "-"), "packages": [], **DATA["architectures"][module_name]}
    for pattern, changes in DATA["checkpoints"].items():
        if fnmatchcase(name, pattern):
            architecture.update(changes)

    dataset, author = DATA["datasets"][weights["dataset"]], weights["author"]
    paper = architecture.get("paper") or re.findall(r'paper\("(.+?)"\)', sys.modules[module].__doc__ or "")[0]
    packages = [*architecture["packages"], *(["flash-attn"] if entry["hparams"].get("use_flash_attn") else [])]
    citations = dict.fromkeys([*architecture["cite"], *dataset["cite"], "dujardin2026pytorchpointcloud"])
    return {
        "name": name,
        "metadata": card_metadata(name, architecture["tag"]),
        "task_name": task_name,
        "task": DATA["tasks"][task_name],
        "architecture": architecture,
        "dataset": dataset,
        "weights": weights,
        "metrics": format_metrics(weights),
        "paper": {"url": f"https://arxiv.org/abs/{paper}", **PAPERS[paper]},
        "source": DATA["sources"].get(f"{module_name}/{author}") or DATA["sources"][author],
        "packages": packages,
        "cuda": bool(set(packages) - {"pyg-lib"}),
        "transform": entry["transform"],
        "sample": {key: DATA["sample"][key] for key in sample_keys(entry)},
        "cat_keys": [key.removeprefix("batch_") for key in entry["input_keys"] if key.startswith("batch_")],
        "citations": [CITATIONS[key] for key in citations],
    }


def render_card(name: str) -> str:
    context = card_context(name)
    model = create_model(name, task=context["task_name"])
    num_parameters = sum(parameter.numel() for parameter in model.parameters())
    return TEMPLATE.render(**context, model=model, num_parameters=num_parameters)


def render_config(name: str) -> str:
    task, entry, weights = CHECKPOINTS[name]
    config = {
        "library_name": ORGANIZATION,
        "name": name,
        "task": task,
        "hparams": entry["hparams"],
        "input_keys": entry["input_keys"],
        **{key: value for key, value in weights.items() if key not in ("url", "pretrained_filter_fn")},
    }
    return json.dumps(config, indent=2) + "\n"


def render(patterns: Sequence[str], out: Path = OUT) -> List[str]:
    """Replace the content of `out` with a folder per matching repository, and return their names."""
    shutil.rmtree(out, ignore_errors=True)
    repositories = {**{name: name for name in HOSTED}, **DATA["kept"]}
    rendered = [repository for repository in repositories if matches(repository, patterns)]
    for repository in rendered:
        folder = out / repository
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(render_config(repositories[repository]))
        if repository not in DATA["kept"]:
            (folder / "README.md").write_text(render_card(repository))
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=["*"], help="checkpoint names or globs (default: all)")
    rendered = render(parser.parse_args().names)
    print(f"{len(rendered)} repositories rendered in {OUT}")


if __name__ == "__main__":
    main()
