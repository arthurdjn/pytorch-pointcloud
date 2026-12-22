"""Fixtures of the Hub scripts' tests: a dummy checkpoint in the registry, a temporary models cache and a fake Hub API.

Run with `uv run --no-sync pytest .claude/skills/hf-model-cards/tests`. The scripts are imported from `../scripts`,
the directory they run from; nothing here reaches the network.
"""

import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple
from unittest.mock import Mock

import pytest
from torch import Tensor, nn
from torch_geometric.utils import scatter

from torch_pointcloud.models import ClassificationModel, WeightsDict, register_model
from torch_pointcloud.models._registry import _DEPRECATED_MODELS, _REGISTERED_MODELS
from torch_pointcloud.transforms import Compose, DictTransform
from torch_pointcloud.utils.types import KeyCollection

pytest.importorskip("huggingface_hub")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

PLACEHOLDER_REVISION = "0" * 40


class DummyClassificationModel(ClassificationModel):
    def __init__(self, in_channels: int = 3, num_classes: int = 4) -> None:
        super().__init__(in_channels=in_channels, num_classes=num_classes)
        self.fc = self.configure_head()

    @property
    def num_features(self) -> int:
        return self.in_channels

    def configure_head(self) -> nn.Module:
        return nn.Identity() if self.num_classes == 0 else nn.Linear(self.num_features, self.num_classes)

    def reset_classifier(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.fc = self.configure_head()

    def forward_features(self, x: Tensor, pos: Tensor, batch: Tensor) -> Tensor:
        return x

    def forward_head(self, x: Tensor, batch: Tensor, pre_logits: bool = False) -> Tensor:
        pooled = scatter(x, batch, dim=0, reduce="mean")
        return pooled if pre_logits else self.fc(pooled)

    def forward(self, x: Tensor, pos: Tensor, batch: Tensor) -> Tensor:
        features = self.forward_features(x, pos, batch)
        return self.forward_head(features, batch)


class DummyTransform(DictTransform):
    def __init__(self, keys: KeyCollection = "pos") -> None:
        super().__init__(keys)

    def transform(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return dict(data)


def dummy_classification(**hparams: Any) -> DummyClassificationModel:
    return DummyClassificationModel(**hparams)


@pytest.fixture
def dummy_checkpoint() -> Iterator[str]:
    """Register a classification checkpoint hosted in the organisation and yield its name."""
    name = "dummy-cls.dummyset.tester"
    weights = WeightsDict(
        url=f"hf://torch-pointcloud/{name}/resolve/{PLACEHOLDER_REVISION}/model.safetensors",
        dataset="dummyset",
        metrics={"OA": 90.5, "mAcc": 88.0},
        classes=("a", "b", "c", "d"),
        author="tester",
        license="MIT",
    )
    register_model(
        name,
        task="classification",
        hparams={"in_channels": 3, "num_classes": 4},
        transform=Compose([DummyTransform(keys=("pos", "color"))]),
        weights=weights,
    )(dummy_classification)
    yield name
    _REGISTERED_MODELS["classification"].pop(name)


@pytest.fixture
def kept_checkpoint(monkeypatch: pytest.MonkeyPatch) -> Iterator[Tuple[str, str]]:
    """Register a checkpoint loading the authors' file, with a former name, and yield `(name, former name)`."""
    name, former = "dummy-kept.dummyset.tester", "dummy-old.dummyset.tester"
    weights = WeightsDict(
        url=f"hf://tester/dummy/resolve/{'1' * 40}/model.safetensors",
        dataset="dummyset",
        metrics={"OA": 80.0},
        author="tester",
        license="MIT",
    )
    register_model(name, task="classification", hparams={"in_channels": 3, "num_classes": 4}, weights=weights)(
        dummy_classification
    )
    monkeypatch.setitem(_DEPRECATED_MODELS["classification"], former, name)
    yield name, former
    _REGISTERED_MODELS["classification"].pop(name)


@pytest.fixture
def models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the models cache of the registry and of every script at a temporary directory."""
    import audit_hub
    import build_model_cards
    import build_model_configs
    import hub_common
    import move_repo

    from torch_pointcloud.models import _registry

    directory = tmp_path / "models"
    directory.mkdir()
    for module in (_registry, hub_common, build_model_configs, build_model_cards, audit_hub, move_repo):
        monkeypatch.setattr(module, "MODELS_DIR", str(directory))
    return directory


@pytest.fixture
def card_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    """Add the rows the dummy checkpoint needs to the card builder's tables (its module is this conftest)."""
    import build_model_cards

    monkeypatch.setitem(
        build_model_cards.ARCHITECTURES,
        "conftest",
        {"title": "Dummy", "summary": "a test double", "bibkey": "dummy2026"},
    )
    monkeypatch.setitem(
        build_model_cards.DATASETS, "dummyset", {"title": "DummySet", "tag": "dummyset", "bibkey": "dummyset2026"}
    )
    monkeypatch.setitem(build_model_cards.WEIGHT_SOURCES, "tester", "tester/dummy")
    monkeypatch.setattr(build_model_cards, "paper_key", lambda module: "dummy-paper")


@pytest.fixture
def fake_api() -> Mock:
    """A Hub API that lists no repositories and no collections until a test says otherwise."""
    api = Mock(name="HfApi")
    api.list_models.return_value = []
    api.list_collections.return_value = []
    return api
