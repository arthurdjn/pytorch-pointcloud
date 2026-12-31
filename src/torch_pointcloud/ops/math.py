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
    src: Tensor,
    index: Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
    reduce: str = "sum",
) -> Tensor:
    r"""`torch_geometric.utils.scatter`, with the same arguments, that reduces half-precision values in float32.

    A scatter adds the values of a group in their own dtype. In half precision a sum can leave the range of `float16`,
    and on CUDA, which adds the values one by one, the running sum and the count of a mean stop growing, at $256$ ones
    in `bfloat16` and $2048$ in `float16`. Use this function for a `"sum"` or a `"mean"` over large groups, such as
    whole clouds, in code that can run under autocast.

    The result is cast back to the dtype of `src`: a `float16` sum above $65504$ is still infinite.

    Args:
        src: Values to reduce.
        index: Group of every slice of `src` along `dim`, shape $(N,)$.
        dim: Dimension along which to reduce.
        dim_size: Number of groups $G$. `None` infers it from `index`.
        reduce: Reduction: `"sum"`, `"mean"`, `"mul"`, `"min"` or `"max"`.

    Returns:
        The reduced values, in the dtype of `src`.

    Shape:
        - src: $(N, *)$ for `dim=0`
        - index: $(N,)$
        - output: $(G, *)$

    Example:
        ```pycon
        >>> import torch
        >>> from torch_geometric.utils import scatter
        >>> from torch_pointcloud.ops.math import stable_scatter
        >>> src = torch.full((1000, 1), 100.0, dtype=torch.float16)
        >>> index = torch.zeros(1000, dtype=torch.long)
        >>> scatter(src, index, reduce="mean")
        tensor([[inf]], dtype=torch.float16)
        >>> stable_scatter(src, index, reduce="mean")
        tensor([[100.]], dtype=torch.float16)

        ```
    """
    if src.dtype in (torch.float16, torch.bfloat16):
        return scatter(src.float(), index, dim=dim, dim_size=dim_size, reduce=reduce).to(src.dtype)
    return scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)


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
