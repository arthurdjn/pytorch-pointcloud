from typing import Any, Dict, List

import pytest
import torch
from torch import Tensor

from torch_pointcloud.models import model_info
from torch_pointcloud.models.spformer import SPFormerInstanceSegmentation, SPFormerOutput, SPFormerQueryDecoder
from torch_pointcloud.utils.data import DataKeys, collate, select_inputs
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _PYG_LIB_AVAILABLE, _SPCONV_AVAILABLE
from torch_pointcloud.utils.types import InstanceSegmentation3D

_REQUIRES_SPCONV = pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
_REQUIRES_CUDA = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
_REQUIRES_PYG_LIB = pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")


def _decoder() -> SPFormerQueryDecoder:
    torch.manual_seed(0)
    return SPFormerQueryDecoder(8, 3, num_queries=5, embed_dim=16, num_layers=2, num_heads=2, mlp_dim=32).eval()


def _model(**kwargs: Any) -> SPFormerInstanceSegmentation:
    torch.manual_seed(0)
    hparams: Dict[str, Any] = dict(
        channels=(8, 16),
        depths=1,
        spatial_padding=8,
        num_queries=4,
        embed_dim=16,
        num_layers=1,
        num_heads=2,
        mlp_dim=32,
        num_instances=5,
    )
    hparams.update(kwargs)
    return SPFormerInstanceSegmentation(6, 3, **hparams).eval()


def _dense_masks(instances: InstanceSegmentation3D, num_points: int) -> Tensor:
    masks = torch.zeros(instances["labels"].shape[0], num_points, dtype=torch.bool, device=instances["labels"].device)
    masks[tuple(instances["mask_index"])] = True
    return masks


def _scenes() -> List[Dict[str, Tensor]]:
    """Two voxelized scenes sharing the grid corner (7, 7, 7), so they get one spatial shape alone or collated."""
    torch.manual_seed(0)
    scenes = []
    for num_voxels, num_points in ((40, 70), (60, 90)):
        flat = torch.cat([torch.randperm(8**3 - 1)[: num_voxels - 1], torch.tensor([8**3 - 1])])
        scene: Dict[str, Tensor] = {
            DataKeys.X: torch.randn(num_voxels, 6),
            DataKeys.POS_GRID: torch.stack([flat // 64, flat // 8 % 8, flat % 8], dim=1),
            DataKeys.SUPERPOINT: torch.randint(0, 9, (num_points,)),
            DataKeys.INVERSE: torch.randint(0, num_voxels, (num_points,)),
        }
        scenes.append(scene)
    return scenes


def _inputs(scenes: List[Dict[str, Tensor]]) -> List[Tensor]:
    data = collate(scenes, batch_from=DataKeys.POS_GRID, cat_keys=[DataKeys.INVERSE])
    input_keys = model_info("spformer.scannet.jiahao-sun", task="instance-segmentation")["input_keys"]
    return [value.cuda() for value in select_inputs(data, input_keys)]


def test_query_decoder_predicts_after_every_layer() -> None:
    decoder = _decoder()
    x = torch.randn(11, 8)
    batch = torch.tensor([0] * 7 + [1] * 4)
    predictions = decoder(x, batch)
    assert len(predictions) == 3
    for prediction in predictions:
        assert prediction["class_logits"].shape == (2, 5, 4)
        assert prediction["scores"].shape == (2, 5)
        assert prediction["mask_logits"].shape == (5, 11)


def test_query_decoder_predicts_from_the_normalized_queries() -> None:
    """Mask logits are the product of the normalized queries with the mask embeddings; negative logits block."""
    decoder = _decoder()
    queries = torch.randn(2, 5, decoder.embed_dim)
    mask_features = [torch.randn(7, decoder.embed_dim), torch.randn(4, decoder.embed_dim)]
    with torch.no_grad():
        prediction, attn_masks = decoder.predict(queries, mask_features)
        normalized = decoder.norm(queries)
        mask_logits = [normalized[scene] @ mask_features[scene].T for scene in range(2)]
        torch.testing.assert_close(prediction["mask_logits"], torch.cat(mask_logits, dim=1))
        torch.testing.assert_close(prediction["class_logits"], decoder.class_head(normalized))
        torch.testing.assert_close(prediction["scores"], decoder.score_head(normalized).squeeze(-1))
    for attn_mask, logits in zip(attn_masks, mask_logits):
        assert torch.equal(attn_mask, logits < 0)


def test_query_decoder_reset_classifier() -> None:
    decoder = _decoder()
    score_head = decoder.score_head
    decoder.reset_classifier(6)
    assert decoder.num_classes == 6
    assert decoder(torch.randn(4, 8), torch.zeros(4, dtype=torch.long))[-1]["class_logits"].shape == (1, 5, 7)
    assert decoder.score_head is score_head


def test_query_decoder_scenes_are_independent() -> None:
    """A scene's predictions do not depend on the other scenes of the batch."""
    decoder = _decoder()
    x = torch.randn(11, 8)
    batch = torch.tensor([0] * 7 + [1] * 4)
    with torch.no_grad():
        together = decoder(x, batch)[-1]
        alone = decoder(x[7:], torch.zeros(4, dtype=torch.long))[-1]
    torch.testing.assert_close(together["class_logits"][1:], alone["class_logits"])
    torch.testing.assert_close(together["scores"][1:], alone["scores"])
    torch.testing.assert_close(together["mask_logits"][:, 7:], alone["mask_logits"])


@_REQUIRES_PYG_LIB
def test_registered_transform_runs_without_labels() -> None:
    """The checkpoint's transform voxelizes a scene that carries no `segment` or `instance`."""
    transform = model_info("spformer.scannet.jiahao-sun", task="instance-segmentation")["transform"]
    assert transform is not None
    torch.manual_seed(0)
    sample = {
        DataKeys.POS: torch.rand(500, 3) * 4,
        DataKeys.COLOR: torch.randint(0, 256, (500, 3)).float(),
        DataKeys.SUPERPOINT: torch.randint(0, 20, (500,)),
    }
    data = transform(sample)
    assert {DataKeys.X, DataKeys.POS_GRID, DataKeys.INVERSE, DataKeys.SUPERPOINT} <= set(data)
    assert DataKeys.ORIGIN_INSTANCE not in data
    assert data[DataKeys.INVERSE].shape == (500,)
    assert data[DataKeys.X].shape == (data[DataKeys.POS_GRID].shape[0], 6)


@_REQUIRES_PYG_LIB
def test_registered_transform_keeps_the_labels_per_point() -> None:
    """`segment` and `instance` stay at the resolution of `superpoint` and of the decoded masks."""
    transform = model_info("spformer.scannet.jiahao-sun", task="instance-segmentation")["transform"]
    assert transform is not None
    torch.manual_seed(0)
    sample = {
        DataKeys.POS: torch.rand(500, 3) * 0.1,
        DataKeys.COLOR: torch.randint(0, 256, (500, 3)).float(),
        DataKeys.SUPERPOINT: torch.randint(0, 20, (500,)),
        DataKeys.SEGMENT: torch.randint(0, 21, (500,)),
        DataKeys.INSTANCE: torch.randint(-1, 10, (500,)),
    }
    data = transform(sample)
    assert data[DataKeys.X].shape[0] < 500
    assert torch.equal(data[DataKeys.INSTANCE], sample[DataKeys.INSTANCE])
    expected = torch.where(sample[DataKeys.SEGMENT] >= 3, sample[DataKeys.SEGMENT] - 3, -1)
    assert torch.equal(data[DataKeys.SEGMENT], expected)


@_REQUIRES_SPCONV
def test_decode_keeps_the_best_pairs_of_every_scene() -> None:
    """Hand-built output: 2 scenes of 3 and 2 superpoints, 4 queries, 3 classes."""
    model = _model()
    class_logits = torch.full((2, 4, 4), -10.0)
    class_logits[0, 0, 1] = 10.0  # scene 0, query 0: class 1
    class_logits[1, 2, 2] = 10.0  # scene 1, query 2: class 2
    mask_logits = torch.full((4, 5), -10.0)
    mask_logits[0, :2] = 10.0  # scene 0, query 0 covers its superpoints 0 and 1
    mask_logits[0, 2] = 0.0  # a zero logit is outside the mask
    mask_logits[2, 4] = 10.0  # scene 1, query 2 covers its superpoint 1 (packed index 4)
    output: SPFormerOutput = {
        "class_logits": class_logits,
        "scores": torch.full((2, 4), 0.5),
        "mask_logits": mask_logits,
        "superpoint_index": torch.tensor([0, 0, 1, 2, 3, 4, 4]),
        "superpoint_batch": torch.tensor([0, 0, 0, 1, 1]),
        "aux_outputs": [],
    }
    instances = model.decode(output)
    masks = _dense_masks(instances, 7)
    assert masks.shape == (10, 7)
    assert instances["batch"].tolist() == [0] * 5 + [1] * 5
    assert instances["labels"][[0, 5]].tolist() == [1, 2]
    torch.testing.assert_close(instances["scores"][[0, 5]], torch.full((2,), 0.5), atol=1e-3, rtol=0)
    assert masks[0].tolist() == [True, True, True, False, False, False, False]
    assert masks[5].tolist() == [False, False, False, False, False, True, True]
    assert not masks[:5, 4:].any() and not masks[5:, :4].any()


@_REQUIRES_SPCONV
def test_decode_equals_the_scene_by_scene_decoding() -> None:
    """The sparse masks are the positive-logit superpoints of every kept pair, expanded to their points."""
    model = _model(num_instances=6)
    torch.manual_seed(0)
    superpoint_batch = torch.tensor([0] * 5 + [1] * 3 + [2] * 4)
    superpoint = torch.cat([torch.randint(0, 5, (30,)), torch.randint(5, 8, (20,)), torch.randint(8, 12, (25,))])
    superpoint = superpoint[torch.randperm(superpoint.numel())]
    output: SPFormerOutput = {
        "class_logits": torch.randn(3, 4, 4),
        "scores": torch.rand(3, 4),
        "mask_logits": torch.randn(4, 12),
        "superpoint_index": superpoint,
        "superpoint_batch": superpoint_batch,
        "aux_outputs": [],
    }
    instances = model.decode(output)

    class_scores = output["class_logits"].softmax(dim=-1)[..., :-1] * output["scores"][..., None]
    expected = torch.zeros(18, 12, dtype=torch.bool)
    labels, scores = [], []
    for scene in range(3):
        score, pair = class_scores[scene].flatten().topk(6)
        columns = superpoint_batch == scene
        mask_logits = output["mask_logits"][pair // 3][:, columns]
        expected[6 * scene : 6 * (scene + 1), columns] = mask_logits > 0
        mask_score = (mask_logits.sigmoid() * (mask_logits > 0)).sum(dim=1) / ((mask_logits > 0).sum(dim=1) + 1e-6)
        labels.append(pair % 3)
        scores.append(score * mask_score)
    assert torch.equal(_dense_masks(instances, superpoint.numel()), expected[:, superpoint])
    assert torch.equal(instances["labels"], torch.cat(labels))
    torch.testing.assert_close(instances["scores"], torch.cat(scores))
    assert instances["mask_index"].shape[1] == expected[:, superpoint].sum()
    assert (instances["mask_index"][0].diff() >= 0).all()
    assert torch.equal(instances["batch"], torch.arange(3).repeat_interleave(6))


@_REQUIRES_SPCONV
def test_decode_scores_half_precision_masks_in_single_precision() -> None:
    """One query over 600 superpoints of logit 1 scores sigmoid(1): a half-precision sum misses the fourth decimal."""
    model = _model(num_instances=1)
    class_logits = torch.full((1, 4, 4), -30.0, dtype=torch.float16)
    class_logits[0, 0, 0] = 30.0
    mask_logits = torch.full((4, 600), -10.0, dtype=torch.float16)
    mask_logits[0] = 1.0
    output: SPFormerOutput = {
        "class_logits": class_logits,
        "scores": torch.ones(1, 4, dtype=torch.float16),
        "mask_logits": mask_logits,
        "superpoint_index": torch.arange(600),
        "superpoint_batch": torch.zeros(600, dtype=torch.long),
        "aux_outputs": [],
    }
    instances = model.decode(output)
    assert instances["labels"].tolist() == [0]
    assert instances["mask_index"].shape == (2, 600)
    assert instances["scores"].item() == pytest.approx(torch.tensor(1.0).sigmoid().item(), abs=5e-5)


@_REQUIRES_SPCONV
def test_reset_classifier_rebuilds_the_class_head_only() -> None:
    model = _model()
    mask_proj = model.head.mask_proj
    model.reset_classifier(7)
    assert model.num_classes == model.head.num_classes == 7
    prediction = model.head(torch.randn(3, model.num_features), torch.zeros(3, dtype=torch.long))[-1]
    assert prediction["class_logits"].shape == (1, 4, 8)
    assert model.head.mask_proj is mask_proj
    with pytest.raises(ValueError, match="at least one class"):
        model.reset_classifier(0)


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
def test_forward_and_decode() -> None:
    model = _model().cuda()
    points = [70, 90]
    with torch.no_grad():
        output = model(*_inputs(_scenes()))
        instances = model.decode(output)

    num_superpoints = output["superpoint_batch"].shape[0]
    assert output["class_logits"].shape == (2, 4, 4)
    assert output["mask_logits"].shape == (4, num_superpoints)
    assert output["superpoint_index"].shape == (sum(points),)
    assert len(output["aux_outputs"]) == 1
    masks = _dense_masks(instances, sum(points))
    assert not masks[instances["batch"] == 0, points[0] :].any()
    assert not masks[instances["batch"] == 1, : points[0]].any()


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
def test_forward_scenes_are_independent() -> None:
    """Collated through the registered input keys, a scene predicts what it predicts alone."""
    model = _model().cuda()
    scenes = _scenes()
    with torch.no_grad():
        together = model(*_inputs(scenes))
        alone = model(*_inputs(scenes[1:]))
    num_superpoints = int((together["superpoint_batch"] == 0).sum())
    torch.testing.assert_close(together["class_logits"][1:], alone["class_logits"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(together["scores"][1:], alone["scores"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(together["mask_logits"][:, num_superpoints:], alone["mask_logits"], atol=1e-4, rtol=1e-4)
