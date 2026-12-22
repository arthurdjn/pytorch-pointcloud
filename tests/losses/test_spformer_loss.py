from typing import Any, Dict

import pytest
import torch
import torch.nn.functional as F

from torch_pointcloud.losses import SPFormerLoss
from torch_pointcloud.utils.data import DataKeys

_REQUIRES_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")


def _output(mask_logits: torch.Tensor, class_logits: torch.Tensor) -> Dict[str, Any]:
    """Two scenes of 3 and 2 superpoints (one point each), 3 queries, 2 classes."""
    prediction = {
        "class_logits": class_logits,
        "scores": torch.zeros(2, 3, requires_grad=True),
        "mask_logits": mask_logits,
    }
    return {
        **prediction,
        "superpoint_index": torch.arange(5),
        "superpoint_batch": torch.tensor([0, 0, 0, 1, 1]),
        "aux_outputs": [prediction],
    }


def _data() -> Dict[str, Any]:
    # Scene 0: instance 4 (class 1) on superpoints 0-1; scene 1: instance 0 (class 0) on its superpoint 1.
    return {
        DataKeys.INSTANCE: torch.tensor([4, 4, -1, -1, 0]),
        DataKeys.SEGMENT: torch.tensor([1, 1, -1, 0, 0]),
    }


def test_spformer_loss_terms_and_gradients() -> None:
    torch.manual_seed(0)
    mask_logits = torch.randn(3, 5, requires_grad=True)
    class_logits = torch.randn(2, 3, 3, requires_grad=True)
    output = _output(mask_logits, class_logits)
    losses = SPFormerLoss(num_classes=2)(output, _data())
    assert set(losses) == {"loss", "class_loss", "mask_loss", "dice_loss", "score_loss"}
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert mask_logits.grad is not None and mask_logits.grad.abs().sum() > 0
    assert class_logits.grad is not None and class_logits.grad.abs().sum() > 0


def test_spformer_loss_perfect_prediction() -> None:
    """Query 1 predicts scene 0's instance and query 0 scene 1's: the mask terms vanish and the score term
    regresses the IoU of 1 from the zero scores."""
    mask_logits = torch.full((3, 5), -20.0)
    mask_logits[1, :2] = 20.0
    mask_logits[0, 4] = 20.0
    class_logits = torch.full((2, 3, 3), -20.0)
    class_logits[:, :, 2] = 20.0
    class_logits[0, 1] = torch.tensor([-20.0, 20.0, -20.0])
    class_logits[1, 0] = torch.tensor([20.0, -20.0, -20.0])
    losses = SPFormerLoss(num_classes=2)(_output(mask_logits, class_logits), _data())
    assert losses["class_loss"] < 1e-6
    assert losses["mask_loss"] < 1e-6
    assert losses["dice_loss"] < 1e-6
    torch.testing.assert_close(losses["score_loss"], torch.tensor(0.5))


def test_spformer_loss_equals_the_explicit_terms_with_custom_weights() -> None:
    """Scene 0's assignment needs the mask terms of the cost and scene 1's its class term; every weight differs.

    Both scenes hold 3 superpoints and one instance on the first two, of class 1 in scene 0 and class 0 in scene 1.
    The two decoder layers predict the same, so the total doubles every term but the dice one, summed over the scenes
    in the last layer and averaged over them in the other.
    """
    mask_logits = torch.tensor(
        [
            [-2.0, -2.0, 2.0, 3.0, 3.0, -3.0],
            [3.0, 3.0, -3.0, 2.0, -2.0, 2.0],
            [0.5, -0.5, 0.5, -3.0, 2.9, -1.0],
        ]
    )
    class_logits = torch.tensor(
        [
            [[0.0, 2.0, 0.0], [0.0, 1.0, 0.5], [0.0, 0.0, 2.0]],
            [[0.0, 1.0, 1.0], [0.0, 0.0, 2.0], [3.0, 0.0, 0.0]],
        ]
    )
    scores = torch.tensor([[0.2, 0.6, 0.1], [0.3, 0.5, 0.8]])
    prediction = {"class_logits": class_logits, "scores": scores, "mask_logits": mask_logits}
    output = {
        **prediction,
        "superpoint_index": torch.arange(6),
        "superpoint_batch": torch.tensor([0, 0, 0, 1, 1, 1]),
        "aux_outputs": [prediction],
    }
    data = {
        DataKeys.INSTANCE: torch.tensor([4, 4, -1, 0, 0, -1]),
        DataKeys.SEGMENT: torch.tensor([1, 1, -1, 0, 0, -1]),
    }
    criterion = SPFormerLoss(
        num_classes=2,
        class_weight=0.7,
        mask_weight=1.3,
        dice_weight=1.7,
        score_weight=0.9,
        class_cost=5.0,
        mask_cost=2.0,
        dice_cost=0.6,
        no_object_weight=0.2,
        score_iou_threshold=0.6,
    )
    losses = criterion(output, data)

    mask = torch.tensor([1.0, 1.0, 0.0])
    class_target = torch.full((2, 3), 2)
    matched, class_only, mask_only = [], [], []
    mask_loss, dice, score_loss = torch.zeros(()), torch.zeros(()), torch.zeros(())
    for scene, label in enumerate([1, 0]):
        logits = mask_logits[:, 3 * scene : 3 * scene + 3]
        prob = logits.sigmoid()
        class_term = -class_logits[scene].softmax(dim=-1)[:, label]
        bce = F.binary_cross_entropy_with_logits(logits, mask.expand(3, 3), reduction="none").mean(dim=1)
        dice_term = 1 - (2 * (prob * mask).sum(dim=1) + 1) / (prob.sum(dim=1) + mask.sum() + 1)
        query = int((5.0 * class_term + 2.0 * bce + 0.6 * dice_term).argmin())
        matched.append(query)
        class_only.append(int(class_term.argmin()))
        mask_only.append(int((2.0 * bce + 0.6 * dice_term).argmin()))

        class_target[scene, query] = label
        mask_loss = mask_loss + bce[query]
        dice = dice + dice_term[query]
        binary = (prob[query] >= 0.5).float()
        intersection = (binary * mask).sum()
        iou = intersection / (binary.sum() + mask.sum() - intersection + 1e-6)
        if iou > 0.6:
            score_loss = score_loss + (scores[scene, query] - iou) ** 2
    assert (matched, class_only, mask_only) == ([1, 2], [0, 2], [1, 0])

    class_weights = torch.tensor([1.0, 1.0, 0.2])[class_target]
    log_prob = class_logits.log_softmax(dim=-1).gather(2, class_target[..., None]).squeeze(-1)
    class_loss = -(class_weights * log_prob).sum() / class_weights.sum()
    torch.testing.assert_close(losses["class_loss"], 0.7 * class_loss)
    torch.testing.assert_close(losses["mask_loss"], 1.3 * mask_loss / 2)
    torch.testing.assert_close(losses["dice_loss"], 1.7 * dice)
    torch.testing.assert_close(losses["score_loss"], 0.9 * score_loss / 2)
    assert losses["score_loss"] > 0
    layer = 0.7 * class_loss + 1.3 * mask_loss / 2 + 0.9 * score_loss / 2
    torch.testing.assert_close(losses["loss"], 2 * layer + 1.7 * dice * 1.5)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int16, torch.uint8])
def test_spformer_loss_integer_label_dtypes(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    output = _output(torch.randn(3, 5), torch.randn(2, 3, 3))
    data = {DataKeys.INSTANCE: torch.tensor([4, 4, -1, -1, 0]), DataKeys.SEGMENT: torch.tensor([1, 1, 2, 0, 0])}
    criterion = SPFormerLoss(num_classes=2, ignore_index=2)
    expected = criterion(output, data)
    cast = {DataKeys.INSTANCE: data[DataKeys.INSTANCE].int(), DataKeys.SEGMENT: data[DataKeys.SEGMENT].to(dtype)}
    torch.testing.assert_close(criterion(output, cast), expected)


def test_spformer_loss_runs_in_the_precision_of_the_criterion() -> None:
    torch.manual_seed(0)
    mask_logits, class_logits = torch.randn(3, 5), torch.randn(2, 3, 3)
    expected = SPFormerLoss(num_classes=2)(_output(mask_logits, class_logits), _data())
    losses = SPFormerLoss(num_classes=2).double()(_output(mask_logits.double(), class_logits.double()), _data())
    assert losses["loss"].dtype == torch.float64
    torch.testing.assert_close(losses["loss"].float(), expected["loss"])


@pytest.mark.parametrize(
    ("device", "dtype"),
    [
        pytest.param("cpu", torch.bfloat16, id="cpu-bfloat16"),
        pytest.param("cuda", torch.float16, id="cuda-float16", marks=_REQUIRES_CUDA),
    ],
)
def test_spformer_loss_in_an_autocast_region(device: str, dtype: torch.dtype) -> None:
    """A scene of 4000 superpoints with large logits, whose matching cost overflows in float16."""
    generator = torch.Generator().manual_seed(0)
    prediction = {
        "class_logits": torch.randn(1, 8, 3, generator=generator).to(device, dtype),
        "scores": torch.rand(1, 8, generator=generator).to(device, dtype),
        "mask_logits": (60 * torch.randn(8, 4000, generator=generator)).to(device, dtype),
    }
    index = torch.arange(4000, device=device)
    output = {**prediction, "superpoint_index": index, "superpoint_batch": index * 0, "aux_outputs": [prediction]}
    data = {DataKeys.INSTANCE: index % 5, DataKeys.SEGMENT: index % 5 % 2}
    criterion = SPFormerLoss(num_classes=2).to(device)
    expected = criterion(output, data)
    with torch.autocast(device, dtype=dtype):
        losses = criterion(output, data)
    assert losses["loss"].dtype == torch.float32
    torch.testing.assert_close(losses, expected)


def test_spformer_loss_scene_without_instance_supervises_its_classes_only() -> None:
    """Scene 1 has no instance: the mask terms are scene 0's, averaged over both scenes (the dice term summed)."""
    torch.manual_seed(0)
    mask_logits = torch.randn(3, 5, requires_grad=True)
    class_logits = torch.randn(2, 3, 3, requires_grad=True)
    data = {DataKeys.INSTANCE: torch.tensor([4, 4, -1, -1, -1]), DataKeys.SEGMENT: torch.tensor([1, 1, -1, 0, 0])}
    losses = SPFormerLoss(num_classes=2)(_output(mask_logits, class_logits), data)
    losses["loss"].backward()
    assert mask_logits.grad is not None and class_logits.grad is not None
    assert mask_logits.grad[:, :3].abs().sum() > 0
    assert mask_logits.grad[:, 3:].abs().sum() == 0
    assert class_logits.grad[1].abs().sum() > 0

    alone = _output(mask_logits.detach()[:, :3], class_logits.detach()[:1])
    alone.update(superpoint_index=torch.arange(3), superpoint_batch=torch.zeros(3, dtype=torch.long))
    alone["scores"] = alone["aux_outputs"][0]["scores"] = torch.zeros(1, 3)
    expected = SPFormerLoss(num_classes=2)(alone, {key: value[:3] for key, value in data.items()})
    torch.testing.assert_close(losses["mask_loss"], expected["mask_loss"] / 2)
    torch.testing.assert_close(losses["dice_loss"], expected["dice_loss"])
    torch.testing.assert_close(losses["score_loss"], expected["score_loss"] / 2)


def test_spformer_loss_batch_without_instances_is_the_no_object_class_loss() -> None:
    """Without any instance every query is assigned the no-object slot, in both decoder layers."""
    torch.manual_seed(0)
    mask_logits = torch.randn(3, 5, requires_grad=True)
    class_logits = torch.randn(2, 3, 3, requires_grad=True)
    data = {DataKeys.INSTANCE: torch.full((5,), -1), DataKeys.SEGMENT: torch.tensor([1, 1, -1, 0, 0])}
    criterion = SPFormerLoss(num_classes=2)
    losses = criterion(_output(mask_logits, class_logits), data)
    no_object = torch.full((2, 3), 2)
    class_loss = 0.5 * F.cross_entropy(class_logits.transpose(1, 2), no_object, criterion.class_weights)
    torch.testing.assert_close(losses["class_loss"], class_loss)
    torch.testing.assert_close(losses["loss"], 2 * class_loss)
    assert (losses["mask_loss"], losses["dice_loss"], losses["score_loss"]) == (0, 0, 0)
    losses["loss"].backward()
    assert mask_logits.grad is None or mask_logits.grad.abs().sum() == 0
