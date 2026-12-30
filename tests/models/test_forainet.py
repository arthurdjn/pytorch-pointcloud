from pathlib import Path
from typing import Any, Dict, Tuple
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor

from torch_pointcloud.models import create_model
from torch_pointcloud.models._registry import cache_path
from torch_pointcloud.models.forainet import (
    ForAINetInstanceSegmentation,
    ForAINetOutput,
    ForAINetResidualBlock,
    ForAINetUNet,
)
from torch_pointcloud.utils.conversion import convert_to_spconv_tensor
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _PYG_LIB_AVAILABLE, _SPCONV_AVAILABLE

_REQUIRES_SPCONV = pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
_REQUIRES_CUDA = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
_REQUIRES_PYG_LIB = pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")


def _model(**kwargs: Any) -> ForAINetInstanceSegmentation:
    torch.manual_seed(0)
    hparams: Dict[str, Any] = dict(
        num_classes=1,
        num_semantic_classes=3,
        stuff_classes=[0],
        channels=(8, 16, 24),
        strides=(1, 2, 2),
        decoder_channels=(16, 8, 8),
        decoder_strides=(2, 2, 1),
        num_blocks=1,
        scorer_channels=(16,),
        scorer_decoder_channels=(8,),
    )
    hparams.update(kwargs)
    return ForAINetInstanceSegmentation(4, **hparams).cuda().eval()


def _voxels() -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Two scenes filling blocks of 8 x 6 x 4 and 10 x 6 x 4 voxels, with positions at the voxel centres."""
    grids, batches = [], []
    for scene, length in enumerate((8, 10)):
        grids.append(torch.cartesian_prod(torch.arange(length), torch.arange(6), torch.arange(4)))
        batches.append(torch.full((length * 24,), scene))
    pos_grid, batch = torch.cat(grids), torch.cat(batches)
    pos = (pos_grid.float() + 0.5) * 0.2
    x = torch.cat([pos, pos[:, 2:]], dim=1)
    return x.cuda(), pos.cuda(), pos_grid.cuda(), batch.cuda()


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
def test_residual_block_adds_the_projected_input_after_the_activation() -> None:
    x, _, pos_grid, batch = _voxels()
    sparse_x = convert_to_spconv_tensor(x, pos_grid, batch)
    block = ForAINetResidualBlock(4, 6, indice_key="subm").cuda().eval()
    out = block(sparse_x)

    branch = block.conv1(sparse_x)
    branch = branch.replace_feature(block.act(block.norm1(branch.features)))
    branch = block.conv2(branch)
    expected = block.act(block.norm2(branch.features)) + block.proj(sparse_x).features
    torch.testing.assert_close(out.features, expected)


def test_unet_rejects_unbalanced_strides() -> None:
    with pytest.raises(ValueError, match="upsample"):
        ForAINetUNet(4, (8, 16), (1, 2), (8, 8), (1, 1))
    with pytest.raises(ValueError, match="one block per encoder block"):
        ForAINetUNet(4, (8, 16), (1, 2), (8,), (2,))


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
def test_unet_returns_the_input_voxels_in_order() -> None:
    x, _, pos_grid, batch = _voxels()
    unet = ForAINetUNet(4, (8, 16, 24), (1, 2, 2), (16, 8, 8), (2, 2, 1), num_blocks=1).cuda().eval()
    sparse_x = convert_to_spconv_tensor(x, pos_grid, batch, padding=1)
    with torch.no_grad():
        out = unet(sparse_x)
    assert torch.equal(out.indices, sparse_x.indices)
    assert out.features.shape == (len(x), 8)


@_REQUIRES_SPCONV
def test_norm_reaches_the_unets_and_the_voxel_heads() -> None:
    model = ForAINetInstanceSegmentation(4, 1, 3, norm="group_norm", norm_kwargs=dict(num_groups=4))
    assert not any(isinstance(module, torch.nn.BatchNorm1d) for module in model.modules())
    for head in (model.semantic_head, model.offset_head, model.embedding_head):
        assert [m.num_groups for m in head.modules() if isinstance(m, torch.nn.GroupNorm)] == [4]


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
def test_forward_predicts_every_voxel() -> None:
    model = _model()
    x, pos, pos_grid, batch = _voxels()
    with torch.no_grad():
        out = model(x, pos, pos_grid, batch)
    assert model.num_features == 8
    assert out["semantic_logits"].shape == (len(x), 3)
    assert out["offset"].shape == (len(x), 3)
    assert out["embedding"].shape == (len(x), 5)
    assert out["features"].shape == (len(x), 8)
    assert out["pos"] is pos and out["batch"] is batch


def _output(model: ForAINetInstanceSegmentation) -> ForAINetOutput:
    """Two scenes whose instance voxels fill the far end of their block, their embeddings split in two along y."""
    x, pos, pos_grid, batch = _voxels()
    with torch.no_grad():
        out = model(x, pos, pos_grid, batch)
    blob = pos[:, 0] > 1.0
    logits = torch.zeros_like(out["semantic_logits"])
    logits[:, 1] = blob.float()
    embedding = torch.zeros_like(out["embedding"])
    embedding[:, 0] = 5.0 * (pos[:, 1] > 0.6).float()
    return {
        "semantic_logits": logits,
        "offset": torch.zeros_like(pos),
        "embedding": embedding,
        "features": out["features"],
        "pos": pos,
        "pos_grid": pos_grid,
        "batch": batch,
    }


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
@_REQUIRES_PYG_LIB
def test_decode_proposes_regions_and_modes_of_each_scene() -> None:
    model = _model(cluster_radius=0.5, min_cluster_size=5)
    output = _output(model)
    instances = model.decode(output)
    mask_index, batch = instances["mask_index"], instances["batch"]
    thing = output["semantic_logits"][:, 1] > 0
    masks = torch.zeros(len(batch), len(thing), dtype=torch.bool, device=thing.device)
    masks[mask_index[0], mask_index[1]] = True

    # every scene: one grown region over its instance voxels, which the mean shift splits by their embedding
    assert masks.shape == (6, len(thing))
    assert torch.equal(mask_index, masks.nonzero().t())
    assert batch.tolist() == [0, 1, 0, 0, 1, 1]
    assert not (masks & ~thing).any()
    for mask, scene in zip(masks, batch.tolist()):
        assert (output["batch"][mask] == scene).all()
    assert torch.equal(masks[:2].any(dim=0), thing)
    assert torch.equal(masks[2:].any(dim=0), thing)
    assert ((instances["scores"] > 0) & (instances["scores"] < 1)).all()
    assert (instances["labels"] == 0).all()
    assert instances["semantic_logits"] is output["semantic_logits"]


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
@_REQUIRES_PYG_LIB
def test_decode_proposes_the_only_instance_voxel_of_a_scene() -> None:
    """One voxel is too small a region, but still a mean shift cluster."""
    model = _model(cluster_radius=0.5, min_cluster_size=5)
    output = _output(model)
    first = (output["batch"] == 0) & (output["semantic_logits"][:, 1] > 0)
    output["semantic_logits"][first.nonzero()[1:], 1] = 0.0
    instances = model.decode(output)
    assert instances["batch"].tolist() == [1, 0, 1, 1]
    assert instances["mask_index"][1][instances["mask_index"][0] == 1].tolist() == [int(first.nonzero()[0])]


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
@_REQUIRES_PYG_LIB
def test_decode_without_instance_voxels() -> None:
    model = _model()
    output = _output(model)
    output["semantic_logits"] = torch.zeros_like(output["semantic_logits"])
    output["semantic_logits"][:, 0] = 1.0
    instances = model.decode(output)
    assert instances["mask_index"].shape == (2, 0)
    assert instances["scores"].shape == instances["labels"].shape == instances["batch"].shape == (0,)


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
@_REQUIRES_PYG_LIB
def test_decode_gives_every_proposal_its_most_confident_class(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(num_classes=3, cluster_radius=0.5, min_cluster_size=5)
    output = _output(model)
    confidences = torch.tensor(
        [[0.1, 0.2, 0.9], [0.8, 0.2, 0.1], [0.1, 0.7, 0.3], [0.3, 0.6, 0.1], [0.5, 0.4, 0.3], [0.2, 0.3, 0.4]],
        device="cuda",
    )
    monkeypatch.setattr(model, "score", Mock(return_value=confidences))
    instances = model.decode(output)
    assert instances["labels"].tolist() == [2, 0, 1, 1, 0, 2]
    assert torch.equal(instances["scores"], confidences.amax(dim=1))


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
@_REQUIRES_PYG_LIB
def test_forward_and_decode_with_several_instance_classes() -> None:
    """Three instance classes over five semantic ones, which all hold instances."""
    model = _model(num_classes=3, num_semantic_classes=5, stuff_classes=())
    with torch.no_grad():
        output = model(*_voxels())
        instances = model.decode(output)
        num_proposals = instances["batch"].numel()
        confidences = model.score(output["features"], output["pos_grid"], instances["mask_index"], num_proposals)
    assert output["semantic_logits"].shape[1] == 5
    assert confidences.shape == (num_proposals, 3)
    assert torch.equal(instances["labels"], confidences.argmax(dim=1))
    torch.testing.assert_close(instances["scores"], confidences.amax(dim=1), atol=1e-4, rtol=1e-4)


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
def test_reset_classifier_rebuilds_the_score_head_only() -> None:
    model = _model()
    scorer, semantic_head = model.scorer, model.semantic_head
    model.reset_classifier(4)
    assert model.num_classes == model.score_head.out_features == 4
    assert model.scorer is scorer and model.semantic_head is semantic_head
    with pytest.raises(ValueError, match="at least one class"):
        model.reset_classifier(0)


@_REQUIRES_SPCONV
@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize("model_name", ["forainet.for-instance.prs-eth", "segment-any-tree.for-instance.nibio"])
@pytest.mark.parametrize(
    "overrides,head",
    [
        pytest.param({"num_classes": 3}, "score_head", id="instance-classes"),
        pytest.param({"num_semantic_classes": 7, "stuff_classes": (0,)}, "semantic_head.lins.1", id="semantic-classes"),
    ],
)
def test_create_model_pretrained_class_overrides_keep_the_other_weights(
    model_name: str,
    overrides: Dict[str, Any],
    head: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The weights file holds a random initialization of the registered model, so that nothing is downloaded."""
    monkeypatch.setattr("torch_pointcloud.models._registry.MODELS_DIR", tmp_path)
    registered, info = create_model(model_name, task="instance-segmentation", return_info=True)
    assert info["weights"] is not None and isinstance(info["weights"]["url"], str)
    state_dict = registered.state_dict()
    path = cache_path(info["weights"]["url"])
    path.parent.mkdir(parents=True)
    save_file(state_dict, path)

    model = create_model(model_name, task="instance-segmentation", pretrained=True, **overrides)
    fresh = {key for key, value in model.state_dict().items() if not torch.equal(value, state_dict[key])}
    assert fresh == {f"{head}.weight", f"{head}.bias"}
    assert {key: getattr(model, key) for key in overrides} == overrides


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
def test_score_is_invariant_to_the_proposal_order() -> None:
    model = _model()
    x, pos, pos_grid, batch = _voxels()
    with torch.no_grad():
        features = model(x, pos, pos_grid, batch)["features"]
        masks = torch.stack([batch == 0, batch == 1, pos[:, 0] > 1.0])
        scores = model.score(features, pos_grid, masks.nonzero().t(), 3)
        flipped = model.score(features, pos_grid, masks.flip(0).nonzero().t(), 3)
    torch.testing.assert_close(scores, flipped.flip(0), atol=1e-4, rtol=1e-4)
