import re
from pathlib import Path
from typing import Any, Callable, Dict

import build_model_cards
import pytest
from build_model_cards import (
    ARCHITECTURES,
    CHECKPOINT_PAPERS,
    DATASETS,
    base_model,
    build,
    card_metrics,
    citation,
    collate_arguments,
    extras,
    forward_call,
    frontmatter,
    install,
    load_bibtex,
    metric_type,
    render,
    sample_keys,
)
from hub_common import registered_checkpoints

from torch_pointcloud.models import create_model
from torch_pointcloud.transforms import Compose, DictTransform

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

    assert extras("conftest", {"use_flash_attn": True}) == ["spconv", "flash-attn"]
    assert install("conftest", {"use_flash_attn": True}).endswith(
        "This checkpoint also needs `spconv` and `flash-attn`, which need a build matching your torch and CUDA: "
        f"see the [installation guide]({build_model_cards.INSTALL_URL})."
    )
    assert install("nowhere", {}) == "```bash\npip install torch-pointcloud\n```"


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
