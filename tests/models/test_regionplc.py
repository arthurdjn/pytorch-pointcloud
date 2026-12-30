from typing import Callable, Dict, Optional, Tuple

import pytest
import torch
from torch import Tensor, nn
from torch_geometric.nn import MLP

from torch_pointcloud.models import create_model, model_info
from torch_pointcloud.models.regionplc import RegionPLCOpenVocabularySegmentation
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.imports import _PYG_LIB_AVAILABLE, _SPCONV_AVAILABLE

_REQUIRES_SPCONV = pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
_REQUIRES_PYG_LIB = pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")

REGISTERED_MODELS = [
    pytest.param("regionplc-sparseunet16.scannet20.cvmi-lab", id="sparseunet16"),
    pytest.param("regionplc-sparseunet32.scannet20.cvmi-lab", id="sparseunet32"),
    pytest.param("regionplc-sparseunet16-openscene.scannet20.cvmi-lab", id="sparseunet16-openscene"),
    pytest.param("regionplc-sparseunet32-openscene.scannet20.cvmi-lab", id="sparseunet32-openscene"),
]


@pytest.fixture
def data() -> Dict[str, Tensor]:
    torch.manual_seed(42)
    lengths = torch.tensor([256, 512])
    flat = torch.randperm(64**3)[: int(lengths.sum())]  # unique voxels, so submanifold convs are well defined
    pos_grid = torch.stack([flat // 64**2, (flat // 64) % 64, flat % 64], dim=1)
    batch = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
    return dict(x=torch.randn(int(lengths.sum()), 6), pos_grid=pos_grid, batch=batch)


def _model() -> RegionPLCOpenVocabularySegmentation:
    return RegionPLCOpenVocabularySegmentation(
        in_channels=6,
        embed_dim=32,
        channels=(8, 16, 24, 32),
        depths=2,
        head_channels=(16,),
        spatial_padding=64,
    )


@_REQUIRES_SPCONV
def test_regionplc_head_is_an_mlp_adapter() -> None:
    model = _model()
    assert isinstance(model.head, MLP)
    assert model.head.channel_list == [model.num_features, 16, model.embed_dim]
    assert model.num_features == model.channels[0] == 8
    assert not any(key.startswith("head.norms.1.") for key in model.state_dict())


@_REQUIRES_SPCONV
def test_regionplc_forward_returns_unit_embeddings(
    data: Dict[str, Tensor], spconv_to_device: Callable[[nn.Module, str], None]
) -> None:
    model = _model().eval()
    spconv_to_device(model, "cpu")
    with torch.no_grad():
        embeddings = model(data["x"], data["pos_grid"], data["batch"])
    assert embeddings.shape == (data["x"].shape[0], model.embed_dim)
    assert torch.allclose(embeddings.norm(dim=1), torch.ones(embeddings.shape[0]), atol=1e-5)


@_REQUIRES_SPCONV
def test_regionplc_forward_features_decoder_head(
    data: Dict[str, Tensor], spconv_to_device: Callable[[nn.Module, str], None]
) -> None:
    model = _model().eval()
    spconv_to_device(model, "cpu")
    x, pos_grid, batch = data["x"], data["pos_grid"], data["batch"]
    with torch.no_grad():
        sparse_x, skips = model.forward_features(x, pos_grid, batch, return_intermediates=True)
        sparse_x = model.forward_decoder(sparse_x, skips)
        features = model.forward_head(sparse_x, pre_logits=True)
        embeddings = model.forward_head(sparse_x)
    assert [skip["x"].shape[1] for skip in skips] == [8, 16, 24]
    assert torch.equal(features, sparse_x.features)
    assert features.shape == (x.shape[0], model.num_features)
    assert torch.allclose(embeddings, torch.nn.functional.normalize(model.head(features), dim=1))


@_REQUIRES_SPCONV
def test_regionplc_num_classes_returns_plain_logits(
    data: Dict[str, Tensor], spconv_to_device: Callable[[nn.Module, str], None]
) -> None:
    model = _model().eval()
    spconv_to_device(model, "cpu")
    model.reset_classifier(5)
    logits = model(data["x"], data["pos_grid"], data["batch"])
    assert isinstance(model.head, nn.Linear)
    assert model.head.bias is not None
    assert logits.shape == (data["x"].shape[0], 5)
    assert not torch.allclose(logits.norm(dim=1), torch.ones(logits.shape[0]), atol=1e-2)


@_REQUIRES_SPCONV
def test_regionplc_headless_forward_returns_the_pre_logits(
    data: Dict[str, Tensor], spconv_to_device: Callable[[nn.Module, str], None]
) -> None:
    model = _model().eval()
    spconv_to_device(model, "cpu")
    sparse_x, skips = model.forward_features(data["x"], data["pos_grid"], data["batch"], return_intermediates=True)
    sparse_x = model.forward_decoder(sparse_x, skips)
    pre_logits = model.forward_head(sparse_x, pre_logits=True)
    model.reset_classifier(0)
    assert isinstance(model.head, nn.Identity)
    # One decoder output for both: two multithreaded CPU forwards of spconv differ.
    assert torch.equal(model.forward_head(sparse_x), pre_logits)
    features = model(data["x"], data["pos_grid"], data["batch"])
    assert features.shape == (data["x"].shape[0], model.num_features)


@_REQUIRES_SPCONV
@pytest.mark.parametrize(
    "num_classes,head_shapes",
    [
        pytest.param(None, {"head.lins.0.weight": (16, 32), "head.lins.1.weight": (24, 16)}, id="projection"),
        pytest.param(5, {"head.weight": (5, 32)}, id="classifier"),
        pytest.param(0, {}, id="headless"),
    ],
)
def test_regionplc_num_classes_selects_the_head(
    num_classes: Optional[int], head_shapes: Dict[str, Tuple[int, int]]
) -> None:
    model = RegionPLCOpenVocabularySegmentation(
        in_channels=6, embed_dim=24, num_classes=num_classes, head_channels=(16,), norm=None
    )
    assert {key: tuple(value.shape) for key, value in model.state_dict().items() if key in head_shapes} == head_shapes
    assert any(key.startswith("head.") for key in model.state_dict()) is bool(head_shapes)


@_REQUIRES_SPCONV
@pytest.mark.parametrize(
    "num_classes,head_shapes",
    [
        pytest.param(None, {"head.lins.1.weight": (512, 80), "head.norms.1.module.weight": (512,)}, id="projection"),
        pytest.param(13, {"head.weight": (13, 16)}, id="classifier"),
        pytest.param(0, {}, id="headless"),
    ],
)
def test_regionplc_registered_caption_model_selects_the_head(
    num_classes: Optional[int], head_shapes: Dict[str, Tuple[int, ...]]
) -> None:
    """The caption checkpoints end their projection with a norm and an activation, and keep the other heads."""
    model = create_model(
        "regionplc-sparseunet16.scannet20.cvmi-lab", task="open-vocabulary-segmentation", num_classes=num_classes
    )
    assert {key: tuple(value.shape) for key, value in model.state_dict().items() if key in head_shapes} == head_shapes
    assert any(key.startswith("head.") for key in model.state_dict()) is bool(head_shapes)
    model.reset_classifier(5)
    assert isinstance(model.head, nn.Linear)


@_REQUIRES_PYG_LIB
@pytest.mark.parametrize("name", REGISTERED_MODELS)
def test_regionplc_registered_transform_averages_color_and_centered_position(name: str) -> None:
    """Features are the color in [-1, 1] and the position centered on the scene mean, averaged over 2 cm voxels."""
    torch.manual_seed(0)
    pos = torch.rand(3000, 3) * 2.0 + 10.0
    color = torch.randint(0, 256, (3000, 3), dtype=torch.uint8)
    transform = model_info(name, task="open-vocabulary-segmentation")["transform"]
    assert transform is not None
    data = transform({DataKeys.POS: pos, DataKeys.COLOR: color})

    pos_grid, inverse, x = data[DataKeys.POS_GRID], data[DataKeys.INVERSE], data[DataKeys.X]
    assert DataKeys.SEGMENT not in data and torch.equal(data[DataKeys.ORIGIN_POS], pos)
    assert torch.equal(pos_grid.min(dim=0).values, torch.zeros(3, dtype=pos_grid.dtype))
    point_features = torch.cat([color.float() / 127.5 - 1.0, pos - pos.mean(dim=0)], dim=1)
    expected = torch.zeros_like(x).index_add_(0, inverse, point_features)
    expected /= torch.bincount(inverse, minlength=x.shape[0]).unsqueeze(1)
    assert torch.allclose(x, expected, atol=1e-5)


@_REQUIRES_PYG_LIB
def test_regionplc_registered_transform_keeps_the_point_attributes_aligned() -> None:
    """Every attribute of a scene has one row per voxel, taken from the first point of the voxel."""
    torch.manual_seed(0)
    pos = torch.rand(3000, 3)
    attributes = {
        DataKeys.COLOR: torch.randint(0, 256, (3000, 3), dtype=torch.uint8),
        DataKeys.NORMAL: torch.nn.functional.normalize(torch.randn(3000, 3), dim=1),
        DataKeys.SEGMENT: torch.randint(1, 21, (3000,)),
        DataKeys.INSTANCE: torch.arange(3000),
    }
    transform = model_info("regionplc-sparseunet16.scannet20.cvmi-lab", task="open-vocabulary-segmentation")[
        "transform"
    ]
    assert transform is not None
    data = transform({DataKeys.POS: pos, **attributes})

    first = data[DataKeys.INSTANCE]
    assert torch.equal(data[DataKeys.POS], pos[first])
    assert torch.equal(data[DataKeys.NORMAL], attributes[DataKeys.NORMAL][first])
    assert torch.equal(data[DataKeys.SEGMENT], attributes[DataKeys.SEGMENT][first] - 1)
    assert torch.allclose(data[DataKeys.COLOR], attributes[DataKeys.COLOR][first] / 127.5 - 1.0, atol=1e-6)


@pytest.mark.parametrize("name", REGISTERED_MODELS)
def test_regionplc_registered_weights_pin_their_text_space(name: str) -> None:
    """The caption checkpoints prompt CLIP ViT-B/16 with the bare class, the OpenScene-distilled ones ViT-B/32."""
    weights = model_info(name, task="open-vocabulary-segmentation")["weights"]
    assert weights is not None
    if name.startswith("regionplc-sparseunet16-openscene") or name.startswith("regionplc-sparseunet32-openscene"):
        assert (weights.get("text_model"), weights.get("prompt_template")) == (
            "openai/clip-vit-base-patch32",
            "a {} in a scene",
        )
    else:
        assert (weights.get("text_model"), weights.get("prompt_template")) == ("openai/clip-vit-base-patch16", "{}")
