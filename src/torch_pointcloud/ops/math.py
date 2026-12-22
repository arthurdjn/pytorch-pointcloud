"""Tensor math: division with a default for zero denominators, a scatter that stays exact in half precision and a
straight-through hard softmax."""

from typing import Optional, Union

import torch
from torch import Tensor
from torch_geometric.utils import scatter


def safe_divide(a: Tensor, b: Tensor, /, default: Union[float, Tensor] = float("nan")) -> Tensor:
    """Safely divide two tensors, returning a default value if the denominator is zero.

    !!! note
        If the inputs are not floating point numbers,
        they will be converted to floating point numbers (float32).

    Args:
        a: The numerator tensor.
        b: The denominator tensor.
        default: The default value to return if the denominator is zero.

    Returns:
        The result of the division.

    Example:
        ```pycon
        >>> safe_divide(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 0.0, 1.0]))
        tensor([1., nan, 3.])
        >>> safe_divide(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 0.0, 1.0]), default=0.0)
        tensor([1., 0., 3.])
        >>> safe_divide(torch.tensor([1, 2, 3]), torch.tensor([1, 0, 1]), default=torch.tensor([0, 0, 0]))
        tensor([1., 0., 3.])

        ```
    """
    a = a if torch.is_floating_point(a) else a.float()
    b = b if torch.is_floating_point(b) else b.float()
    if isinstance(default, Tensor) and not torch.is_floating_point(default):
        default = default.float()
    # The inner `where` keeps the gradient finite: that of `a / 0` is NaN even where the outer one discards it.
    return torch.where(b != 0, a / torch.where(b != 0, b, 1), default)


def stable_scatter(
    x: Tensor,
    index: Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
    reduce: str = "sum",
) -> Tensor:
    r"""`torch_geometric.utils.scatter` that reduces half-precision values in single precision.

    A scatter adds the rows of a group one by one in the dtype of `x`. In half precision the running sum and the count
    of a mean stop growing, at $256$ rows in `bfloat16` and $2048$ in `float16`. Use this function for a `"sum"` or a
    `"mean"` over groups of any size, such as whole clouds, in code that can run under autocast. Other dtypes are
    reduced as they are.

    Args:
        x: Values to reduce, shape $(N, *)$.
        index: Group of every row, shape $(N,)$.
        dim: Dimension along which to reduce.
        dim_size: Number of groups $G$. `None` infers it from `index`.
        reduce: Reduction, one of those of `torch_geometric.utils.scatter` (`"sum"`, `"mean"`, `"max"`, ...).

    Returns:
        The reduced values, in the dtype of `x`.

    Shape:
        - x: $(N, *)$
        - index: $(N,)$
        - output: $(G, *)$

    Example:
        ```pycon
        >>> x = torch.ones(1000, 2, dtype=torch.bfloat16)
        >>> stable_scatter(x, torch.zeros(1000, dtype=torch.long), reduce="mean")
        tensor([[1., 1.]], dtype=torch.bfloat16)

        ```
    """
    if x.dtype in (torch.float16, torch.bfloat16):
        return scatter(x.float(), index, dim=dim, dim_size=dim_size, reduce=reduce).to(x.dtype)
    return scatter(x, index, dim=dim, dim_size=dim_size, reduce=reduce)


def hard_softmax(logits: Tensor, dim: int = -1) -> Tensor:
    r"""One-hot of the largest logit in the forward pass, with the softmax gradient (straight-through estimator).

    Args:
        logits: Unnormalized scores.
        dim: Dimension to normalize.

    Returns:
        A one-hot tensor shaped like `logits`.

    Shape:
        Input: $(*, k)$
        Output: $(*, k)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.ops.math import hard_softmax
        >>> hard_softmax(torch.tensor([[0.1, 2.0, -1.0]])).tolist()
        [[0.0, 1.0, 0.0]]

        ```
    """
    soft = logits.softmax(dim=dim)
    hard = torch.zeros_like(soft).scatter_(dim, soft.argmax(dim=dim, keepdim=True), 1.0)
    return (hard - soft).detach() + soft
