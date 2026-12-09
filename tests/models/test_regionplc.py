from typing import Dict

import pytest
import torch
from torch import Tensor
from torch_geometric.nn import MLP

from torch_pointcloud.models import model_info
from torch_pointcloud.models.regionplc import RegionPLCOpenVocabularySegmentation
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _PYG_LIB_AVAILABLE, _SPCONV_AVAILABLE

_REQUIRES_CUDA = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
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


def _model(head_plain_last: bool) -> RegionPLCOpenVocabularySegmentation:
    return RegionPLCOpenVocabularySegmentation(
        in_channels=6,
        embed_dim=32,
        channels=(8, 16, 24, 32),
        depths=2,
        head_channels=(16,),
        head_plain_last=head_plain_last,
        spatial_padding=64,
    )


@_REQUIRES_SPCONV
@pytest.mark.parametrize("head_plain_last", [pytest.param(True, id="plain"), pytest.param(False, id="norm-act")])
def test_regionplc_head_is_an_mlp_adapter(head_plain_last: bool) -> None:
    model = _model(head_plain_last)
    assert isinstance(model.head, MLP)
    assert model.head.channel_list == [model.num_features, 16, model.embed_dim]
    assert model.num_features == model.channels[0] == 8
    # The released caption checkpoints end the adapter with a normalization and an activation.
    assert any(key.startswith("head.norms.1.") for key in model.state_dict()) is not head_plain_last


@_REQUIRES_CUDA
@_REQUIRES_SPCONV
@pytest.mark.parametrize("head_plain_last", [pytest.param(True, id="plain"), pytest.param(False, id="norm-act")])
def test_regionplc_forward_returns_unit_embeddings(head_plain_last: bool, data: Dict[str, Tensor]) -> None:
    model = _model(head_plain_last).cuda().eval()
    with torch.no_grad():
        embeddings = model(data["x"].cuda(), data["pos_grid"].cuda(), data["batch"].cuda())
    assert embeddings.shape == (data["x"].shape[0], model.embed_dim)
    assert torch.allclose(embeddings.norm(dim=1), torch.ones(embeddings.shape[0], device="cuda"), atol=1e-5)
    if not head_plain_last:
        assert (embeddings >= 0).all()


@_REQUIRES_CUDA
@_REQUIRES_SPCONV
def test_regionplc_forward_features_decoder_head(data: Dict[str, Tensor]) -> None:
    model = _model(head_plain_last=False).cuda().eval()
    x, pos_grid, batch = data["x"].cuda(), data["pos_grid"].cuda(), data["batch"].cuda()
    with torch.no_grad():
        sparse_x, skips = model.forward_features(x, pos_grid, batch, return_intermediates=True)
        sparse_x = model.forward_decoder(sparse_x, skips)
        features = model.forward_head(sparse_x, pre_logits=True)
        embeddings = model.forward_head(sparse_x)
    assert [skip["x"].shape[1] for skip in skips] == [8, 16, 24]
    assert torch.equal(features, sparse_x.features)
    assert features.shape == (x.shape[0], model.num_features)
    assert torch.allclose(embeddings, torch.nn.functional.normalize(model.head(features), dim=1))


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
