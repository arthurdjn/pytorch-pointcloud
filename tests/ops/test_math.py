import pytest
import torch

from torch_pointcloud.ops.math import hard_softmax, safe_divide, stable_scatter
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE


def test_hard_softmax_is_one_hot_with_softmax_gradient() -> None:
    logits = torch.tensor([[0.1, 2.0, -1.0], [3.0, 0.0, 1.0]], requires_grad=True)
    out = hard_softmax(logits)
    assert out.tolist() == [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    weights = torch.randn(2, 3)
    (out * weights).sum().backward()
    soft = logits.detach().softmax(dim=-1)
    expected = soft * (weights - (soft * weights).sum(dim=-1, keepdim=True))
    assert logits.grad is not None and torch.allclose(logits.grad, expected)


def test_safe_divide_default_replaces_zero_denominators() -> None:
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([1.0, 0.0, 2.0])
    assert torch.equal(safe_divide(a, b, default=0.0), torch.tensor([1.0, 0.0, 1.5]))
    assert safe_divide(a, b)[1].isnan()


def test_safe_divide_tensor_default() -> None:
    a = torch.tensor([1, 2, 3])
    b = torch.tensor([1, 0, 1])
    out = safe_divide(a, b, default=torch.tensor([7, 8, 9]))
    assert out.dtype == torch.float32
    assert torch.equal(out, torch.tensor([1.0, 8.0, 3.0]))


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.float16, id="float16"),
        pytest.param(torch.float32, id="float32"),
        pytest.param(torch.float64, id="float64"),
    ],
)
def test_safe_divide_keeps_the_input_dtype(dtype: torch.dtype) -> None:
    a = torch.ones(3, dtype=dtype)
    b = torch.tensor([1, 0, 2], dtype=dtype)
    assert safe_divide(a, b).dtype == dtype
    assert safe_divide(a, b, default=0.0).dtype == dtype


def test_safe_divide_gradient_is_zero_at_a_zero_denominator() -> None:
    a = torch.tensor([1.0, 1.0], requires_grad=True)
    b = torch.tensor([2.0, 0.0], requires_grad=True)
    safe_divide(a, b, default=0.0).sum().backward()
    assert a.grad is not None and a.grad.tolist() == [0.5, 0.0]
    assert b.grad is not None and b.grad.tolist() == [-0.25, 0.0]


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="half-precision sums only lose rows on CUDA")
@pytest.mark.parametrize(
    "dtype", [pytest.param(torch.float16, id="float16"), pytest.param(torch.bfloat16, id="bfloat16")]
)
def test_stable_scatter_mean_keeps_every_row_of_a_large_group(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    x = torch.rand(10_000, 3, device="cuda", dtype=dtype) + 1.0
    index = torch.arange(2, device="cuda").repeat_interleave(torch.tensor([9_990, 10], device="cuda"))

    out = stable_scatter(x, index, reduce="mean")

    assert out.dtype == dtype
    expected = torch.stack([x[:9_990].double().mean(dim=0), x[9_990:].double().mean(dim=0)])
    assert torch.allclose(out.double(), expected, rtol=torch.finfo(dtype).eps)
