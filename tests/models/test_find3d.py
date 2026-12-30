from typing import Dict, Optional, Tuple

import pytest
import torch
from torch import Tensor, nn
from torch_geometric.nn import MLP

from torch_pointcloud.models import model_info
from torch_pointcloud.models.find3d import Find3DOpenVocabularySegmentation, checkpoint_filter_fn
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _PYG_LIB_AVAILABLE, _SPCONV_AVAILABLE

_REQUIRES_CUDA = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
_REQUIRES_SPCONV = pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
_REQUIRES_PYG_LIB = pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")

NAME = "find3d.objaverse.ziqi-ma"


@pytest.fixture
def data() -> Dict[str, Tensor]:
    torch.manual_seed(42)
    lengths = torch.tensor([256, 384])
    flat = torch.randperm(32**3)[: int(lengths.sum())]  # unique voxels, as after voxelization
    pos_grid = torch.stack([flat // 32**2, (flat // 32) % 32, flat % 32], dim=1)
    batch = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
    return dict(x=torch.randn(int(lengths.sum()), 6), pos_grid=pos_grid, batch=batch)


@pytest.fixture
def model() -> Find3DOpenVocabularySegmentation:
    return Find3DOpenVocabularySegmentation(
        in_channels=6,
        embed_dim=24,
        head_channels=(16, 16),
        encoder_depths=(1, 1, 1),
        encoder_channels=(8, 16, 32),
        encoder_num_heads=(1, 2, 4),
        encoder_patch_size=(64, 64, 64),
        strides=(2, 2),
        decoder_depths=(1, 1),
        decoder_channels=(16, 16),
        decoder_num_heads=(2, 2),
        decoder_patch_size=(64, 64),
        use_flash_attn=False,
    )


@_REQUIRES_SPCONV
def test_find3d_head_projects_into_the_text_space(model: Find3DOpenVocabularySegmentation) -> None:
    assert isinstance(model.head, MLP)
    assert model.head.channel_list == [model.num_features, 16, 16, model.embed_dim]
    assert model.num_features == model.decoder_channels[-1] == 16


@_REQUIRES_CUDA
@_REQUIRES_SPCONV
def test_find3d_forward_returns_unit_embeddings(
    model: Find3DOpenVocabularySegmentation, data: Dict[str, Tensor]
) -> None:
    model.cuda().eval()
    with torch.no_grad():
        embeddings = model(data["x"].cuda(), data["pos_grid"].cuda(), data["batch"].cuda())
    assert embeddings.shape == (data["x"].shape[0], model.embed_dim)
    assert torch.allclose(embeddings.norm(dim=1), torch.ones(embeddings.shape[0], device="cuda"), atol=1e-5)


@_REQUIRES_CUDA
@_REQUIRES_SPCONV
def test_find3d_forward_features_decoder_head(model: Find3DOpenVocabularySegmentation, data: Dict[str, Tensor]) -> None:
    model.cuda().eval()
    x, pos_grid, batch = data["x"].cuda(), data["pos_grid"].cuda(), data["batch"].cuda()
    with torch.no_grad():
        encoded, _, _, intermediates = model.forward_features(x, pos_grid, batch, return_intermediates=True)
        features, _, _ = model.forward_decoder(encoded, intermediates)
        embeddings = model.forward_head(features)
        pre_logits = model.forward_head(features, pre_logits=True)
    assert len(intermediates) == 2
    assert torch.equal(pre_logits, features)
    assert features.shape == (x.shape[0], model.num_features)
    assert torch.allclose(embeddings, torch.nn.functional.normalize(model.head(features), dim=1))


@_REQUIRES_CUDA
@_REQUIRES_SPCONV
def test_find3d_num_classes_returns_plain_logits(
    model: Find3DOpenVocabularySegmentation, data: Dict[str, Tensor]
) -> None:
    model.reset_classifier(5)
    model.cuda().eval()
    with torch.no_grad():
        logits = model(data["x"].cuda(), data["pos_grid"].cuda(), data["batch"].cuda())
    assert isinstance(model.head, nn.Linear)
    assert model.head.bias is not None
    assert logits.shape == (data["x"].shape[0], 5)
    assert not torch.allclose(logits.norm(dim=1), torch.ones(logits.shape[0], device="cuda"), atol=1e-2)


@_REQUIRES_CUDA
@_REQUIRES_SPCONV
def test_find3d_headless_forward_returns_the_pre_logits(
    model: Find3DOpenVocabularySegmentation, data: Dict[str, Tensor]
) -> None:
    model.cuda().eval()
    x, pos_grid, batch = data["x"].cuda(), data["pos_grid"].cuda(), data["batch"].cuda()
    with torch.no_grad():
        encoded, _, _, intermediates = model.forward_features(x, pos_grid, batch, return_intermediates=True)
        decoded, _, _ = model.forward_decoder(encoded, intermediates)
        pre_logits = model.forward_head(decoded, pre_logits=True)
        model.reset_classifier(0)
        features = model(x, pos_grid, batch)
    assert isinstance(model.head, nn.Identity)
    assert torch.equal(model.forward_head(decoded), pre_logits)
    assert features.shape == (x.shape[0], model.num_features)


@_REQUIRES_SPCONV
@pytest.mark.parametrize(
    "num_classes,head_shapes",
    [
        pytest.param(None, {"head.lins.0.weight": (16, 64), "head.lins.1.weight": (32, 16)}, id="projection"),
        pytest.param(5, {"head.weight": (5, 64)}, id="classifier"),
        pytest.param(0, {}, id="headless"),
    ],
)
def test_find3d_num_classes_selects_the_head(
    num_classes: Optional[int], head_shapes: Dict[str, Tuple[int, int]]
) -> None:
    model = Find3DOpenVocabularySegmentation(
        in_channels=6, embed_dim=32, num_classes=num_classes, head_channels=(16,), use_flash_attn=False
    )
    weights = {key: tuple(value.shape) for key, value in model.head.state_dict(prefix="head.").items()}
    assert {key: shape for key, shape in weights.items() if key.endswith("weight")} == head_shapes


@_REQUIRES_SPCONV
def test_find3d_checkpoint_filter_fn_maps_the_released_keys(model: Find3DOpenVocabularySegmentation) -> None:
    """`extractor.` maps through the Point Transformer V3 table, `fc1`-`fc4` onto the head, and the logit scale goes."""
    state = model.state_dict()
    released = {
        "extractor.embedding.stem.conv.weight": state["encoder.stem.stem.weight"],
        "extractor.embedding.stem.norm.weight": state["encoder.stem.norm.module.weight"],
        "extractor.enc.enc1.down.proj.weight": state["encoder.blocks.1.downsample.proj.weight"],
        "extractor.enc.enc0.block0.mlp.0.fc1.weight": state["encoder.blocks.0.blocks.0.mlp.0.weight"],
        "extractor.dec.dec0.up.proj.0.weight": state["decoder.blocks.1.upsample.proj.weight"],
        "extractor.dec.dec1.block0.attn.qkv.weight": state["decoder.blocks.0.blocks.0.attn.qkv.weight"],
        "fc1.weight": state["head.lins.0.weight"],
        "fc3.bias": state["head.lins.2.bias"],
        "ln_logit_scale": torch.tensor(2.66),
    }
    converted = checkpoint_filter_fn(released, model)

    assert set(converted) == {
        "encoder.stem.stem.weight",
        "encoder.stem.norm.module.weight",
        "encoder.blocks.1.downsample.proj.weight",
        "encoder.blocks.0.blocks.0.mlp.0.weight",
        "decoder.blocks.1.upsample.proj.weight",
        "decoder.blocks.0.blocks.0.attn.qkv.weight",
        "head.lins.0.weight",
        "head.lins.2.bias",
    }
    for key, value in converted.items():
        assert value.shape == state[key].shape, key


def test_find3d_registered_weights_name_the_authors_file_and_text_space() -> None:
    weights = model_info(NAME, task="open-vocabulary-segmentation")["weights"]
    assert weights is not None
    assert weights["url"] == (
        "hf://ziqima/find3d-checkpt0/resolve/ecc7fee6f5cc8a8cc71a3433fdc07e4067b86516/model.safetensors"
    )
    assert weights.get("pretrained_filter_fn") is checkpoint_filter_fn
    assert weights.get("text_model") == "google/siglip-base-patch16-224"
    assert weights.get("prompt_template", "").format("leg", "chair") == "leg of a chair"


@_REQUIRES_PYG_LIB
def test_find3d_registered_transform_turns_y_up_objects_z_up() -> None:
    """The object stands on z, centered in x and y, with color and the stored normals as features."""
    torch.manual_seed(0)
    pos = torch.rand(2000, 3) * torch.tensor([0.4, 1.0, 0.6])  # tall along y
    normal = torch.nn.functional.normalize(torch.randn(2000, 3), dim=1)
    color = torch.randint(0, 256, (2000, 3), dtype=torch.uint8)
    transform = model_info(NAME, task="open-vocabulary-segmentation")["transform"]
    assert transform is not None
    data = transform({DataKeys.POS: pos, DataKeys.NORMAL: normal, DataKeys.COLOR: color})

    origin = data[DataKeys.ORIGIN_POS]
    assert torch.allclose(origin[:, 2].min(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(origin[:, 2].max() - origin[:, 2].min(), pos[:, 1].max() - pos[:, 1].min(), atol=1e-5)
    assert torch.allclose(origin[:, :2].min(0).values + origin[:, :2].max(0).values, torch.zeros(2), atol=1e-5)
    num_voxels = data[DataKeys.POS_GRID].shape[0]
    assert data[DataKeys.X].shape == (num_voxels, 6)
    assert data[DataKeys.X][:, :3].abs().max() <= 1.0
    assert data[DataKeys.INVERSE].shape == (2000,)
    # Each voxel keeps the stored normal of one of its points, not rotated with the positions.
    matches = (data[DataKeys.X][:, None, 3:] == normal[None]).all(dim=2)
    assert matches.any(dim=1).all()
