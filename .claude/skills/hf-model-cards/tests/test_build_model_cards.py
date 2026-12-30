import inspect
import re
from pathlib import Path
from types import CodeType, FunctionType, ModuleType
from typing import Any, Callable, Dict, Iterator, List, Set

import build_model_cards
import pytest
import torch.nn as nn
from build_model_cards import (
    ARCHITECTURES,
    CHECKPOINT_PAPERS,
    DATASETS,
    PROMPTS,
    base_model,
    build,
    card_metrics,
    citation,
    collate_arguments,
    extras,
    features,
    forward_call,
    frontmatter,
    install,
    load_bibtex,
    metric_type,
    render,
    sample_keys,
    usage,
)
from hub_common import registered_checkpoints
from torch import Tensor

from torch_pointcloud.models import create_model
from torch_pointcloud.models._registry import Task
from torch_pointcloud.transforms import Compose, DictTransform, Voxelize
from torch_pointcloud.utils.imports import _LazyImportProxy
from torch_pointcloud.utils.types import OptTensor

PAPERS = {"dummy-paper": {"title": "A Dummy Paper", "url": "https://example.org/dummy"}}
BIBTEX = {"dummy2026": "@misc{dummy2026, title={Dummy}}", "dummyset2026": "@misc{dummyset2026, title={DummySet}}"}


class DummyWritingTransform(DictTransform):
    def __init__(self) -> None:
        super().__init__(keys="pos")
        self.dst_key = "normal"

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return dict(data)


class DummyReadingTransform(DictTransform):
    def __init__(self) -> None:
        super().__init__(keys=("normal", "color", "pos"))

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return dict(data)


def code_names(code: CodeType) -> Iterator[str]:
    """The global and attribute names a function's code uses, its nested functions included."""
    yield from code.co_names
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            yield from code_names(constant)


def package_functions(value: Any) -> List[FunctionType]:
    """The functions to read for a function or class: itself, or the methods of the class and its bases."""
    if not isinstance(value, type):
        return [value]
    bases = [base for base in value.__mro__ if base.__module__.startswith("torch_pointcloud.")]
    members = [member for base in bases for member in vars(base).values()]
    members = [getattr(member, "fget", None) or getattr(member, "__func__", member) for member in members]
    return [inspect.unwrap(member) for member in members if callable(member) and hasattr(member, "__globals__")]


def optional_packages(*roots: Any) -> Set[str]:
    """The optional packages used by the code reachable from functions and classes of the package: what
    `optional_import` stands in for, and `pyg-lib` behind the neighbor kernels of torch-geometric."""
    packages: Set[str] = set()
    seen: Set[int] = set()
    stack = list(roots)
    while stack:
        root = stack.pop()
        if id(root) in seen:
            continue
        seen.add(id(root))
        for function in package_functions(root):
            names = set(code_names(function.__code__))
            values = [function.__globals__[name] for name in names if name in function.__globals__]
            modules = [value for value in values if isinstance(value, ModuleType)]
            values += [vars(module)[name] for module in modules for name in names if name in vars(module)]
            for value in values:
                if isinstance(value, _LazyImportProxy) or getattr(value, "__name__", "") == "ModuleNotFoundProxy":
                    match = re.search(r"'(\w+)", repr(value))
                    assert match is not None
                    packages.add(match[1].replace("_", "-"))
                    continue
                value = inspect.unwrap(value) if hasattr(value, "__wrapped__") else value
                module = getattr(value, "__module__", None) or ""
                if module == "torch_geometric.nn.pool":  # `fps`, `knn`, `radius`, ...
                    packages.add("pyg-lib")
                elif isinstance(value, (type, FunctionType)) and module.startswith("torch_pointcloud."):
                    stack.append(value)
    return packages


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        pytest.param("mAP", "map", id="map"),
        pytest.param("AP/Car", "map", id="per-class-ap"),
        pytest.param("mIoU", "mean_iou", id="miou"),
        pytest.param("OA", "accuracy", id="accuracy"),
        pytest.param("FMR", "recall", id="recall"),
        pytest.param("IR", "inlier_ratio", id="inlier-ratio"),
        pytest.param("RRE", "rre", id="registration-error"),
    ],
)
def test_metric_type(metric: str, expected: str) -> None:
    assert metric_type(metric) == expected


def test_install_names_the_optional_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(build_model_cards.MODULE_EXTRAS, "conftest", ("spconv",))
    monkeypatch.setitem(build_model_cards.MODULE_EXTRAS, "dummy-cls", ("ocnn",))

    assert extras("dummy", "conftest", {"use_flash_attn": True}) == ["spconv", "flash-attn"]
    assert extras("dummy-cls", "conftest", {}) == ["ocnn"]
    assert install("dummy", "conftest", {"use_flash_attn": True}).endswith(
        "This checkpoint also needs `spconv` and `flash-attn`, which need a build matching your torch and CUDA: "
        f"see the [installation guide]({build_model_cards.INSTALL_URL})."
    )
    assert install("dummy", "nowhere", {}) == "```bash\npip install torch-pointcloud\n```"

    monkeypatch.setitem(build_model_cards.MODULE_EXTRAS, "conftest", ("spconv", "transformers"))
    text = install("dummy", "conftest", {})
    assert "pip install torch-pointcloud transformers\n" in text
    assert "This checkpoint also needs `spconv`, which needs a build" in text


def test_module_extras_name_every_optional_package() -> None:
    missing: Dict[str, Set[str]] = {}
    for name, (task, entry) in registered_checkpoints().items():
        module = entry["fn"].__module__.rsplit(".", 1)[-1]
        transform = entry["transform"]
        steps = transform.transforms if isinstance(transform, Compose) else [transform] if transform else []
        # Without `flash-attn` the attention layers run the dense kernel: `extras` names it from the hparams.
        needed = optional_packages(entry["fn"], *map(type, steps)) - {"flash-attn"}
        # `voxel_grid` needs `pyg-lib` too, but only one method of `Voxelize` calls it.
        if any(isinstance(step, Voxelize) and step.method == "grid" for step in steps):
            needed.add("pyg-lib")
        if task == "open-vocabulary-segmentation":  # the card embeds its prompts with it
            needed.add("transformers")
        if not needed <= set(extras(name, module, entry["hparams"])):
            missing[name] = needed - set(extras(name, module, entry["hparams"]))

    assert not missing


@pytest.mark.parametrize("task", ["semantic-segmentation", "open-vocabulary-segmentation"])
def test_usage_imports_exist(task: Task) -> None:
    class DummyModel(nn.Module):
        def forward(self, x: OptTensor, pos: Tensor, batch: Tensor) -> Tensor:
            return pos

    code = usage("dummy", task, "conftest", DummyModel(), None, "nuscenes")
    imports = [line for line in code.splitlines() if line.startswith(("import ", "from "))]

    assert len(imports) >= 3
    for line in imports:
        exec(line, {})


@pytest.mark.parametrize("task", ["semantic-segmentation", "open-vocabulary-segmentation"])
def test_features_drop_the_head(task: Task) -> None:
    class DummyModel(nn.Module):
        num_features = 16

        def forward(self, x: OptTensor, pos: Tensor, batch: Tensor) -> Tensor:
            return pos

        def forward_features(self, x: OptTensor, pos: Tensor, batch: Tensor) -> Tensor:
            return pos

    code = features(task, "conftest", DummyModel())

    assert code is not None
    before, after = code.split("model.reset_classifier(num_classes=0)")
    assert "forward_features" in before and "16" not in before
    assert 'features = model(data.get("x"), data["pos"], data["batch"])  # (N, 16)' in after


def test_prompts_cover_every_open_vocabulary_dataset() -> None:
    checkpoints = registered_checkpoints().values()
    datasets = {entry["weights"]["dataset"] for task, entry in checkpoints if task == "open-vocabulary-segmentation"}

    assert datasets == set(PROMPTS)


def test_sample_keys_drop_produced_and_feature_keys(dummy_checkpoint: str) -> None:
    model = create_model(dummy_checkpoint)
    transform = Compose([DummyWritingTransform(), DummyReadingTransform()])

    assert sample_keys(transform, model) == ["pos", "color"]
    assert sample_keys(None, model) == ["pos"]


def test_forward_call_follows_the_signature(dummy_checkpoint: str) -> None:
    model = create_model(dummy_checkpoint)

    assert forward_call(model, "classification") == '    logits = model(data.get("x"), data["pos"], data["batch"])'
    assert forward_call(model, "classification", "forward_features", "features") == (
        '    features = model.forward_features(data.get("x"), data["pos"], data["batch"])'
    )


@pytest.mark.parametrize(
    ("forward", "expected"),
    [
        pytest.param(lambda x, pos, batch: None, "", id="points"),
        pytest.param(lambda voxels, pos_voxel: None, ', batch_from="pos_voxel"', id="voxels"),
        pytest.param(lambda x, batch_voxel: None, ', cat_keys=["pos_voxel"]', id="batch-voxel"),
        pytest.param(lambda pos, ref_pos: None, ', cat_keys=["ref_pos"]', id="registration-pair"),
        pytest.param(
            lambda voxels, batch_inverse: None, ', batch_from="pos_voxel", cat_keys=["inverse"]', id="voxels-inverse"
        ),
    ],
)
def test_collate_arguments(forward: Callable[..., None], expected: str) -> None:
    class Model:
        pass

    model = Model()
    model.forward = forward  # type: ignore[attr-defined]

    assert collate_arguments(model) == expected


def test_base_model_names_the_pretraining_parent() -> None:
    assert (
        base_model("point-mae-base.shapenetpart.yatian-pang", "part-segmentation")
        == "point-mae-base.pretrain.yatian-pang"
    )
    assert base_model("point-mae-base.pretrain.yatian-pang", "pretraining") is None
    assert base_model("pointnet2-ssg.modelnet40.xu-yan", "classification") is None


def test_frontmatter_carries_the_model_index(dummy_checkpoint: str, card_tables: None) -> None:
    _, entry = registered_checkpoints(dummy_checkpoint)[dummy_checkpoint]
    weights = entry["weights"]

    text = frontmatter(dummy_checkpoint, "classification", "conftest", weights, card_metrics(weights))

    assert text.splitlines()[:9] == [
        "---",
        "license: mit",
        "library_name: torch-pointcloud",
        "tags:",
        "- point-cloud",
        "- 3d",
        "- pytorch",
        "- torch-pointcloud",
        "- conftest",
    ]
    assert "datasets:\n- dummyset\n" in text
    assert "base_model" not in text
    assert text.endswith(
        "    - name: OA\n      type: accuracy\n      value: 90.5\n    - name: mAcc\n      type: accuracy\n      value: 88\n---"
    )


def test_citation_orders_architecture_dataset_and_package(dummy_checkpoint: str, card_tables: None) -> None:
    text = citation(dummy_checkpoint, "conftest", "dummyset", BIBTEX)

    assert text.startswith(
        "```bibtex\n@misc{dummy2026, title={Dummy}}\n\n@misc{dummyset2026, title={DummySet}}\n\n@software{"
    )
    assert text.endswith("}\n```")


def test_bibtex_has_an_entry_for_every_bibkey() -> None:
    entries = load_bibtex()
    tables = [*ARCHITECTURES.values(), *DATASETS.values(), *CHECKPOINT_PAPERS.values()]
    bibkeys = {row["bibkey"] for row in tables if "bibkey" in row}

    assert bibkeys <= set(entries)


def test_render_card(dummy_checkpoint: str, card_tables: None) -> None:
    card = render(dummy_checkpoint, "classification", PAPERS, BIBTEX)

    assert card.startswith("---\nlicense: mit\n")
    assert f"# Model card for {dummy_checkpoint}" in card
    assert "A Dummy point cloud classification model (a test double). Trained on DummySet." in card
    assert "- **Model Type:** Point cloud classification" in card
    assert "  - Params (M): 0.0\n  - Input channels: 3\n  - Classes: 4\n  - Features: 3" in card
    assert "- **Metrics:** OA 90.5, mAcc 88" in card
    assert "- **Paper:** [A Dummy Paper](https://example.org/dummy)" in card
    assert "- **Converted from:** [tester/dummy](https://github.com/tester/dummy) (MIT)" in card
    assert f'tp.create_model(\n    "{dummy_checkpoint}",\n    pretrained=True,' in card
    assert '    "pos": torch.randn(num_points, 3),\n    "color": torch.rand(num_points, 3) * 255,\n' in card
    assert 'data = info["transform"](sample)\ndata = collate([data])' in card
    assert "## Feature extraction" in card and "model.reset_classifier(num_classes=0)" in card
    assert card.endswith("```\n")
    for fence in re.findall(r"```python\n(.*?)```", card, flags=re.S):
        compile(fence, "<card>", "exec")


def test_build_writes_the_cards(
    dummy_checkpoint: str, card_tables: None, models_dir: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(build_model_cards, "load_papers", lambda: PAPERS)
    monkeypatch.setattr(build_model_cards, "load_bibtex", lambda: BIBTEX)

    build(tmp_path / "out", "dummy-*")
    build(None, "dummy-*")

    assert (tmp_path / "out" / dummy_checkpoint / "README.md").read_text() == (
        models_dir / dummy_checkpoint / "README.md"
    ).read_text()
