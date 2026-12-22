import pytest
import torch

from torch_pointcloud.losses.focal import gaussian_focal_loss, sigmoid_focal_loss


@pytest.mark.parametrize(
    "dtype",
    [pytest.param(torch.float16, id="float16"), pytest.param(torch.bfloat16, id="bfloat16")],
)
def test_gaussian_focal_loss_half_precision_saturated_prediction_is_finite(dtype: torch.dtype) -> None:
    pred = torch.tensor([[1.0, 0.0], [0.5, 1.0]])
    target = torch.tensor([[1.0, 0.0], [0.3, 0.0]])

    loss = gaussian_focal_loss(pred.to(dtype), target.to(dtype))

    assert torch.isfinite(loss)
    torch.testing.assert_close(loss.float(), gaussian_focal_loss(pred, target), rtol=1e-2, atol=1e-3)


def test_sigmoid_focal_loss_gradient_at_a_zero_logit() -> None:
    logits = torch.zeros(1, 2, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda x: sigmoid_focal_loss(x, targets), logits)


def test_sigmoid_focal_loss_broadcasts_the_targets() -> None:
    logits = torch.randn(3, 2, 4, generator=torch.Generator().manual_seed(0))
    targets = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    assert torch.equal(sigmoid_focal_loss(logits, targets), sigmoid_focal_loss(logits, targets.expand(3, 2, 4)))
