from pathlib import Path
from typing import Any, Dict, List, Set

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor

from torch_pointcloud.models import create_model, model_info
from torch_pointcloud.models._registry import cache_path
from torch_pointcloud.models.softgroup import SoftGroupInstanceSegmentation, SoftGroupOutput, _proposal_grid
from torch_pointcloud.utils.data import DataKeys, collate, select_inputs
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _PYG_LIB_AVAILABLE, _SPCONV_AVAILABLE
from torch_pointcloud.utils.types import InstanceSegmentation3D

_REQUIRES_SPCONV = pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
_REQUIRES_CUDA = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
_REQUIRES_PYG_LIB = pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")


def _model(**kwargs: Any) -> SoftGroupInstanceSegmentation:
    torch.manual_seed(0)
    hparams: Dict[str, Any] = dict(
        channels=(8, 16),
        depths=1,
        spatial_padding=8,
        refine_channels=(8, 16),
        stuff_classes=[0],
        cluster_radius=0.5,
        min_cluster_size=2,
    )
    hparams.update(kwargs)
    return SoftGroupInstanceSegmentation(6, 3, 4, **hparams).eval()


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
            DataKeys.ORIGIN_POS: torch.rand(num_points, 3),
            DataKeys.INVERSE: torch.randint(0, num_voxels, (num_points,)),
        }
        scenes.append(scene)
    return scenes


def _inputs(scenes: List[Dict[str, Tensor]]) -> List[Tensor]:
    data = collate(scenes, batch_from=DataKeys.POS_GRID, cat_keys=[DataKeys.INVERSE])
    input_keys = model_info("softgroup.scannet.thang-vu", task="instance-segmentation")["input_keys"]
    return [value.cuda() for value in select_inputs(data, input_keys)]


def test_proposal_grid_fits_every_proposal_in_the_grid() -> None:
    torch.manual_seed(0)
    pos = torch.cat([torch.rand(50, 3) * 4, torch.rand(30, 3) * 0.1 + 5])
    proposal = torch.cat([torch.zeros(50, dtype=torch.long), torch.ones(30, dtype=torch.long)])

    grid = _proposal_grid(pos, proposal, 2, size=20, scale=50.0)

    assert grid.min() >= 0 and grid.max() < 20
    # The large proposal fills the grid along its longest side; the small one is capped at `scale` cells per unit.
    assert grid[:50].max() == 19
    assert grid[50:].max() <= 5


def test_proposal_grid_does_not_depend_on_the_unit_of_the_positions() -> None:
    """A 30 m object fills the same cells in meters and, with `scale` in cells per centimeter, in centimeters."""
    torch.manual_seed(0)
    pos = torch.rand(500, 3, dtype=torch.float64) * 30
    proposal = torch.zeros(500, dtype=torch.long)

    meters = _proposal_grid(pos, proposal, 1, size=20, scale=50.0)
    centimeters = _proposal_grid(pos * 100, proposal, 1, size=20, scale=0.5)

    assert meters.max() == 19
    assert torch.equal(meters, centimeters)


def test_proposal_grid_stays_in_the_grid_far_from_the_origin() -> None:
    """At 10,000 units from the origin the far corner rounds onto cell `size`."""
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.45, 0.45, 0.45]]) + 10_000

    grid = _proposal_grid(pos, torch.tensor([0, 0]), 1, size=20, scale=50.0)

    assert grid.tolist() == [[0, 0, 0], [19, 19, 19]]


@_REQUIRES_SPCONV
@_REQUIRES_PYG_LIB
def test_group_grows_one_proposal_per_blob_and_class() -> None:
    """Two blobs of class 1 and one of class 2, over two scenes; class 0 is stuff."""
    model = _model()
    pos = torch.cat([torch.zeros(4, 3), torch.full((3, 3), 5.0), torch.full((5, 3), 1.0)])
    batch = torch.tensor([0] * 4 + [1] * 3 + [1] * 5)
    logits = torch.full((12, 4), -10.0)
    logits[:7, 1] = 10.0
    logits[7:, 2] = 10.0
    logits[:2, 0] = 20.0  # stuff points, never grouped

    proposal_index, proposal_batch = model.group(logits, torch.zeros(12, 3), pos, batch)

    assert proposal_index.tolist() == [[0, 0, 1, 1, 1, 2, 2, 2, 2, 2], [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]]
    assert proposal_batch.tolist() == [0, 1, 1]


@_REQUIRES_SPCONV
@_REQUIRES_PYG_LIB
def test_group_drops_the_regions_below_the_cluster_size_of_their_class() -> None:
    """Three points of class 1 at one place of each scene, and three of class 2 in the second one."""
    pos = torch.cat([torch.zeros(6, 3), torch.ones(3, 3)])
    batch = torch.tensor([0] * 3 + [1] * 6)
    logits = torch.full((9, 4), -10.0)
    logits[:6, 1] = 10.0
    logits[6:, 2] = 10.0

    proposal_index, proposal_batch = _model(min_cluster_size=3).group(logits, torch.zeros(9, 3), pos, batch)
    assert proposal_index.tolist() == [[0, 0, 0, 1, 1, 1, 2, 2, 2], [0, 1, 2, 3, 4, 5, 6, 7, 8]]
    assert proposal_batch.tolist() == [0, 1, 1]

    # The points of the two scenes never add up to one region of class 1.
    proposal_index, proposal_batch = _model(min_cluster_size=(1, 4, 3, 1)).group(logits, torch.zeros(9, 3), pos, batch)
    assert proposal_index.tolist() == [[0, 0, 0], [6, 7, 8]]
    assert proposal_batch.tolist() == [1]

    proposal_index, proposal_batch = _model(min_cluster_size=4).group(logits, torch.zeros(9, 3), pos, batch)
    assert proposal_index.shape == (2, 0)
    assert proposal_batch.numel() == 0


@_REQUIRES_SPCONV
def test_min_cluster_size_takes_one_value_per_semantic_class() -> None:
    assert _model(min_cluster_size=5).min_cluster_size == (5, 5, 5, 5)
    with pytest.raises(ValueError, match="one per semantic class"):
        _model(min_cluster_size=(1, 2, 3))


@_REQUIRES_SPCONV
def test_decode_keeps_the_confident_pairs_and_mask_points() -> None:
    """Two proposals over 5 points; proposal 0 is class 1, proposal 1 is class 0 or 2."""
    model = _model(class_score_threshold=0.2, mask_threshold=0.5)
    class_logits = torch.tensor([[-10.0, 10.0, -10.0, -10.0], [0.0, -10.0, 0.0, -10.0]])
    mask_logits = torch.full((5, 4), -1.0)
    mask_logits[:2, 1] = 1.0  # proposal 0 keeps its first two points for class 1
    mask_logits[3:, 0] = 1.0  # proposal 1 keeps its two points for class 0
    output: SoftGroupOutput = {
        "semantic_logits": torch.zeros(6, 4),
        "offsets": torch.zeros(6, 3),
        "proposal_index": torch.tensor([[0, 0, 0, 1, 1], [0, 1, 2, 4, 5]]),
        "proposal_batch": torch.tensor([0, 1]),
        "class_logits": class_logits,
        "iou_scores": torch.tensor([[0.5, 0.9, 0.5, 0.0], [0.8, 0.5, 2.0, 0.0]]),
        "mask_logits": mask_logits,
    }
    instances = model.decode(output)
    assert instances["labels"].tolist() == [0, 1, 2]
    assert instances["batch"].tolist() == [1, 0, 1]
    torch.testing.assert_close(instances["scores"], torch.tensor([0.4, 0.9, 0.5]), atol=1e-3, rtol=0)
    assert _dense_masks(instances, 6).tolist() == [
        [False, False, False, False, True, True],
        [True, True, False, False, False, False],
        [False, False, False, False, False, False],
    ]


@_REQUIRES_SPCONV
def test_reset_classifier_rebuilds_the_proposal_heads() -> None:
    model = _model()
    offset_head = model.offset_head
    model.reset_classifier(7)
    assert model.num_classes == 7
    assert model.offset_head is offset_head
    x = torch.randn(3, model.num_features)
    assert model.head(x).shape == model.iou_head(x).shape == model.mask_head(x).shape == (3, 8)
    with pytest.raises(ValueError, match="at least one class"):
        model.reset_classifier(0)


@_REQUIRES_SPCONV
@pytest.mark.filterwarnings("error::UserWarning")
@pytest.mark.parametrize(
    "overrides,fresh",
    [
        pytest.param({"num_classes": 3}, {"head", "iou_head", "mask_head.lins.0", "mask_head.lins.1"}, id="instance"),
        pytest.param(
            {"num_semantic_classes": 7, "stuff_classes": (0,), "min_cluster_size": (50,) * 7},
            {"semantic_head.lins.1"},
            id="semantic",
        ),
    ],
)
def test_create_model_pretrained_class_overrides_keep_the_other_weights(
    overrides: Dict[str, Any],
    fresh: Set[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The weights file holds a random initialization of the registered model, so that nothing is downloaded."""
    monkeypatch.setattr("torch_pointcloud.models._registry.MODELS_DIR", tmp_path)
    model_name = "softgroup.scannet.thang-vu"
    registered, info = create_model(model_name, task="instance-segmentation", return_info=True)
    assert info["weights"] is not None and isinstance(info["weights"]["url"], str)
    state_dict = registered.state_dict()
    path = cache_path(info["weights"]["url"])
    path.parent.mkdir(parents=True)
    save_file(state_dict, path)

    model = create_model(model_name, task="instance-segmentation", pretrained=True, **overrides)
    changed = {key for key, value in model.state_dict().items() if not torch.equal(value, state_dict[key])}
    assert changed == {f"{name}.{param}" for name in fresh for param in ("weight", "bias")}
    assert {key: getattr(model, key) for key in overrides} == overrides


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
@_REQUIRES_PYG_LIB
def test_forward_and_decode() -> None:
    model = _model().cuda()
    points = [70, 90]
    with torch.no_grad():
        output = model(*_inputs(_scenes()))
        instances = model.decode(output)

    num_proposals = output["proposal_batch"].shape[0]
    assert num_proposals > 0
    assert output["semantic_logits"].shape == (sum(points), 4)
    assert output["offsets"].shape == (sum(points), 3)
    assert output["class_logits"].shape == output["iou_scores"].shape == (num_proposals, 4)
    assert output["mask_logits"].shape == (output["proposal_index"].shape[1], 4)
    masks = _dense_masks(instances, sum(points))
    assert not masks[instances["batch"] == 0, points[0] :].any()
    assert not masks[instances["batch"] == 1, : points[0]].any()


@_REQUIRES_SPCONV
@_REQUIRES_CUDA
@_REQUIRES_PYG_LIB
def test_forward_scenes_are_independent() -> None:
    """Collated through the registered input keys, a scene predicts what it predicts alone."""
    model = _model().cuda()
    scenes = _scenes()
    with torch.no_grad():
        together = model(*_inputs(scenes))
        alone = model(*_inputs(scenes[1:]))
    torch.testing.assert_close(together["semantic_logits"][70:], alone["semantic_logits"], atol=1e-4, rtol=1e-4)
    second = together["proposal_batch"] == 1
    torch.testing.assert_close(together["class_logits"][second], alone["class_logits"], atol=1e-4, rtol=1e-4)


@_REQUIRES_PYG_LIB
def test_registered_transform_keeps_the_centered_turned_points() -> None:
    """The points are grouped centered and turned by 0.35 pi about z, as the authors test."""
    transform = model_info("softgroup.scannet.thang-vu", task="instance-segmentation")["transform"]
    assert transform is not None
    torch.manual_seed(0)
    pos = torch.rand(500, 3) * 0.2 + 3
    data = transform({DataKeys.POS: pos, DataKeys.COLOR: torch.randint(0, 256, (500, 3)).float()})
    angle = torch.tensor(0.35 * torch.pi)
    rotation = torch.tensor([[angle.cos(), -angle.sin(), 0], [angle.sin(), angle.cos(), 0], [0, 0, 1]])
    torch.testing.assert_close(data[DataKeys.ORIGIN_POS], (pos - pos.mean(dim=0)) @ rotation.T)
    assert data[DataKeys.INVERSE].shape == (500,)
    assert data[DataKeys.X].shape == (data[DataKeys.POS_GRID].shape[0], 6)
