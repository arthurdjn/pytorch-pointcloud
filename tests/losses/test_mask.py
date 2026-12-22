import pytest
import torch
import torch.nn.functional as F

from torch_pointcloud.losses import (
    DiceLoss,
    dice_loss,
    mask_matching_cost,
    mask_score_loss,
    pairwise_binary_cross_entropy_with_logits,
    pairwise_dice_loss,
)

_REQUIRES_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")


def test_dice_loss_hand_checked() -> None:
    """Sigmoid $p = 0.5$ everywhere against two of four positives: $1 - (2 + 1) / (2 + 2 + 1)$."""
    loss = dice_loss(torch.zeros(1, 4), torch.tensor([[1.0, 1.0, 0.0, 0.0]]))
    torch.testing.assert_close(loss, torch.tensor([0.4]))


def test_dice_loss_module_averages_masks() -> None:
    logits = torch.randn(3, 10)
    targets = (torch.rand(3, 10) > 0.5).float()
    torch.testing.assert_close(DiceLoss(smooth=2.0)(logits, targets), dice_loss(logits, targets, smooth=2.0).mean())


def test_dice_loss_module_reductions() -> None:
    logits = torch.randn(3, 10)
    targets = (torch.rand(3, 10) > 0.5).float()
    per_mask = dice_loss(logits, targets)
    torch.testing.assert_close(DiceLoss(reduction="none")(logits, targets), per_mask)
    torch.testing.assert_close(DiceLoss(reduction="sum")(logits, targets), per_mask.sum())
    with pytest.raises(ValueError, match="reduction"):
        DiceLoss(reduction="max")  # type: ignore[arg-type]


def test_pairwise_losses_match_the_elementwise_losses() -> None:
    torch.manual_seed(0)
    logits = torch.randn(5, 30)
    targets = (torch.rand(3, 30) > 0.5).float()
    dice = pairwise_dice_loss(logits, targets)
    bce = pairwise_binary_cross_entropy_with_logits(logits, targets)
    assert dice.shape == bce.shape == (5, 3)
    for q in range(5):
        for i in range(3):
            torch.testing.assert_close(dice[q, i], dice_loss(logits[q], targets[i]))
            torch.testing.assert_close(bce[q, i], F.binary_cross_entropy_with_logits(logits[q], targets[i]))


@pytest.mark.parametrize(
    ("device", "dtype"),
    [
        pytest.param("cpu", torch.bfloat16, id="cpu-bfloat16"),
        pytest.param("cuda", torch.float16, id="cuda-float16", marks=_REQUIRES_CUDA),
    ],
)
def test_mask_losses_sum_long_half_precision_masks_in_single_precision(device: str, dtype: torch.dtype) -> None:
    """70000 elements overflow a float16 sum, and autocast runs matrix products in half precision."""
    logits = torch.full((2, 70000), 5.0, device=device)
    logits[1] = -4.0
    targets = torch.ones_like(logits)
    targets[1, 30000:] = 0.0
    dice, pairwise_dice = dice_loss(logits, targets), pairwise_dice_loss(logits, targets)
    bce = pairwise_binary_cross_entropy_with_logits(logits, targets)
    with torch.autocast(device, dtype=dtype):
        half = logits.to(dtype)
        torch.testing.assert_close(dice_loss(half, targets.to(dtype)), dice)
        torch.testing.assert_close(pairwise_dice_loss(half, targets), pairwise_dice)
        torch.testing.assert_close(pairwise_binary_cross_entropy_with_logits(half, targets), bce)


def test_mask_matching_cost_sums_the_weighted_terms() -> None:
    torch.manual_seed(0)
    class_prob = torch.rand(5, 4).softmax(dim=-1)
    logits = torch.randn(5, 30)
    targets = (torch.rand(3, 30) > 0.5).float()
    labels = torch.tensor([2, 0, 2])
    cost = mask_matching_cost(class_prob, logits, targets, labels, class_weight=0.5, mask_weight=2.0, dice_weight=3.0)
    expected = (
        -0.5 * class_prob[:, labels]
        + 2.0 * pairwise_binary_cross_entropy_with_logits(logits, targets)
        + 3.0 * pairwise_dice_loss(logits, targets)
    )
    torch.testing.assert_close(cost, expected)


def test_pairwise_losses_accept_boolean_targets() -> None:
    torch.manual_seed(0)
    class_prob = torch.rand(5, 4).softmax(dim=-1)
    logits = torch.randn(5, 30)
    targets = torch.rand(3, 30) > 0.5
    labels = torch.tensor([2, 0, 2])
    torch.testing.assert_close(pairwise_dice_loss(logits, targets), pairwise_dice_loss(logits, targets.float()))
    torch.testing.assert_close(
        pairwise_binary_cross_entropy_with_logits(logits, targets),
        pairwise_binary_cross_entropy_with_logits(logits, targets.float()),
    )
    torch.testing.assert_close(
        mask_matching_cost(class_prob, logits, targets, labels),
        mask_matching_cost(class_prob, logits, targets.float(), labels),
    )


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int16, torch.int32])
def test_mask_matching_cost_reads_integer_labels_as_classes(dtype: torch.dtype) -> None:
    """Three `uint8` labels over three classes must index the classes, not mask them."""
    torch.manual_seed(0)
    class_prob = torch.rand(5, 3).softmax(dim=-1)
    logits = torch.randn(5, 30)
    targets = (torch.rand(3, 30) > 0.5).float()
    labels = torch.tensor([1, 2, 1])
    expected = mask_matching_cost(class_prob, logits, targets, labels)
    torch.testing.assert_close(mask_matching_cost(class_prob, logits, targets, labels.to(dtype)), expected)


def test_mask_score_loss_supervises_the_well_matched_masks_only() -> None:
    """Mask 0 (IoU 2/3) supervises its score; mask 1 (IoU 0) and the empty mask 2 do not."""
    logits = torch.tensor([[10.0, 10.0, -10.0, -10.0], [10.0, -10.0, -10.0, -10.0], [-10.0, -10.0, -10.0, -10.0]])
    logits.requires_grad_()
    targets = torch.tensor([[1.0, 1.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    scores = torch.tensor([0.5, 0.9, 0.3], requires_grad=True)
    loss = mask_score_loss(scores, logits, targets)
    loss.backward()
    iou = 2.0 / (3.0 + 1e-6)
    assert loss.item() == pytest.approx((0.5 - iou) ** 2)
    assert scores.grad is not None and scores.grad.tolist() == pytest.approx([2 * (0.5 - iou), 0.0, 0.0])
    assert logits.grad is None
    assert mask_score_loss(scores, logits, targets, iou_threshold=0.7).item() == 0.0
