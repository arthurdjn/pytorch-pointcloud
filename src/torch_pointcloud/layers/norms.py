r"""Normalization factory wrapper with spatial dimensionality support.

PyG's `normalization_resolver` covers graph-aware norms and `nn.BatchNorm1d`
but does not register the `nn.BatchNorm2d` / `nn.BatchNorm3d` variants needed
by convolutional stacks. `create_norm` adds a `dim` parameter that selects the
matching `nn.*Nd` class for the common families when `dim > 1`, and defers to
PyG's resolver otherwise.
"""

from typing import Any, Callable, Dict, Optional, Sequence, Type, Union

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn.norm import InstanceNorm as GraphInstanceNorm
from torch_geometric.nn.norm import LayerNorm as GraphLayerNorm
from torch_geometric.nn.resolver import normalization_resolver, normalize_string
from torch_geometric.utils import scatter

_BATCH_NORM_NDS: Dict[int, Type[nn.Module]] = {
    1: nn.BatchNorm1d,
    2: nn.BatchNorm2d,
    3: nn.BatchNorm3d,
}
_INSTANCE_NORM_NDS: Dict[int, Type[nn.Module]] = {
    1: nn.InstanceNorm1d,
    2: nn.InstanceNorm2d,
    3: nn.InstanceNorm3d,
}


def is_graph_layer_norm(norm: Union[str, Callable, None]) -> bool:
    """Whether `norm` is the graph `LayerNorm`, given as a name, a class or an instance.

    That layer normalizes over every node of a graph unless it is built with `mode="node"`.

    Args:
        norm: Norm name, class, instance, or `None`.

    Returns:
        `True` for a name `create_norm` resolves to the graph `LayerNorm` with `dim == 1`, such as `"layer_norm"`,
        and for that class, its subclasses and their instances. `False` otherwise, `nn.LayerNorm` included.
    """
    if isinstance(norm, str):
        name = normalize_string(GraphLayerNorm.__name__)
        return normalize_string(norm) in (name, name.removesuffix("norm"))

    if isinstance(norm, type):
        return issubclass(norm, GraphLayerNorm)

    return isinstance(norm, GraphLayerNorm)


def create_norm(
    norm: Union[str, Callable, None],
    channels: int,
    *,
    dim: int = 1,
    conditions: Optional[Sequence[str]] = None,
    **norm_kwargs: Any,
) -> Optional[nn.Module]:
    r"""Resolve a normalization layer with a spatial dimensionality hint.

    For `dim == 1`, defers to PyG's `normalization_resolver` (graph-aware norms
    plus `BatchNorm1d`), except `"group_norm"` and `"instance_norm"`, which resolve
    to the packed `GroupNorm` and `InstanceNorm`. The PyG `LayerNorm` is built with `mode="node"`,
    which normalizes every point alone as `nn.LayerNorm` does; `mode="graph"` selects
    its statistics over all the points of a batch element. Blocks built on the PyG `MLP` resolve the name
    themselves and need `norm_kwargs={"mode": "node"}` to normalize every point alone. For `dim`
    $\in \{2, 3\}$, maps common norm names to the matching `nn.*Nd` variant. Pass a class or an existing
    instance to bypass string resolution. When `conditions` is given, the resolved norm is
    wrapped in a per-condition `PDNorm` for multi-dataset (prompt-driven) training.

    Args:
        norm: Norm name (`"batch_norm"`, `"instance_norm"`, `"group_norm"`,
            `"layer_norm"`), a class, an instance, or `None`. `"layer_norm"` is only resolved for `dim == 1`.
        channels: Number of feature channels.
        dim: Spatial dimensionality of the feature map. $1$ for packed / graph
            tensors $(N, C)$, $2$ for $(B, C, H, W)$, $3$ for $(B, C, H, W, D)$.
        conditions: Ordered dataset condition names. When set (and `norm` is not
            `None`), returns a `PDNorm` holding one inner `norm` per condition.
        **norm_kwargs: Forwarded to the norm constructor.

    Returns:
        The instantiated norm module, or `None` if `norm is None`.

    Raises:
        ValueError: If `norm` is a name that has no variant for `dim`.
    """
    if norm is None:
        return None

    if conditions is not None:
        # NOTE: import pdnorm here to avoid circular import
        from .pdnorm import PDNorm

        return PDNorm(channels, conditions=conditions, norm=norm, dim=dim, **norm_kwargs)

    if isinstance(norm, nn.Module):
        return norm

    if dim == 1 and is_graph_layer_norm(norm):
        norm_kwargs = {"mode": "node", **norm_kwargs}

    if isinstance(norm, str):
        key = norm.lower().replace("-", "_")
        if dim == 1:
            if key in {"group_norm", "groupnorm", "gn"}:
                return GroupNorm(num_channels=channels, **norm_kwargs)
            if key in {"instance_norm", "instancenorm", "in"}:
                return InstanceNorm(channels, **norm_kwargs)
            return normalization_resolver(norm, channels, **norm_kwargs)

        if key in {"batch_norm", "batchnorm", "bn"}:
            return _BATCH_NORM_NDS[dim](channels, **norm_kwargs)

        if key in {"instance_norm", "instancenorm", "in"}:
            return _INSTANCE_NORM_NDS[dim](channels, **norm_kwargs)

        if key in {"group_norm", "groupnorm", "gn"}:
            return nn.GroupNorm(num_channels=channels, **norm_kwargs)

        if key in {"layer_norm", "layernorm", "ln"}:
            raise ValueError(
                f"{norm!r} is not supported for dim={dim}: `nn.LayerNorm` normalizes the last axis, not the channel "
                "axis of a channel-first feature map. Pass a class / callable instead."
            )

        raise ValueError(
            f"Unknown norm string {norm!r} for dim={dim}. Use 'batch_norm', 'instance_norm', "
            "'group_norm', or pass a class / callable."
        )

    return norm(channels, **norm_kwargs)


class GroupNorm(nn.GroupNorm):
    r"""`torch.nn.GroupNorm` for packed point features, with statistics per batch element.

    Every group of channels is normalized by its mean and variance over the points of one batch element, or over all
    the points without `batch`. `torch.nn.GroupNorm` would read the $N$ rows as $N$ samples and normalize each point
    alone. The arguments and the parameters are those of the torch layer, the batch index comes as in the PyG
    normalizations, `norm(x, batch, batch_size)`, and the statistics are computed in at least float32.

    Shape:
        - Input: $(N, C)$ features, an optional $(N,)$ batch index and the optional number of batch elements.
        - Output: $(N, C)$.

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.layers.norms import GroupNorm
        >>> norm = GroupNorm(num_groups=4, num_channels=8)
        >>> x = torch.randn(10, 8)
        >>> norm(x, torch.tensor([0] * 6 + [1] * 4), batch_size=2).shape
        torch.Size([10, 8])

        ```
    """

    def forward(self, input: Tensor, batch: Optional[Tensor] = None, batch_size: Optional[int] = None) -> Tensor:
        if batch is None:
            batch, batch_size = torch.zeros(input.size(0), dtype=torch.long, device=input.device), 1

        # A sum over many points in half precision loses its small terms.
        x = input.to(torch.promote_types(input.dtype, torch.float32))
        x = x.view(-1, self.num_groups, self.num_channels // self.num_groups)
        mean = scatter(x.mean(dim=2), batch, dim=0, dim_size=batch_size, reduce="mean")
        x = x - mean.index_select(0, batch).unsqueeze(2)
        var = scatter(x.pow(2).mean(dim=2), batch, dim=0, dim_size=batch_size, reduce="mean")
        x = x / torch.sqrt(var + self.eps).index_select(0, batch).unsqueeze(2)
        x = x.view_as(input)
        if self.affine:
            x = x * self.weight + self.bias
        return x.to(input.dtype)


class InstanceNorm(GraphInstanceNorm):
    r"""`torch_geometric.nn.InstanceNorm` with statistics computed in at least float32.

    Every channel is normalized by its mean and variance over the points of one batch element, or over all the points
    without `batch`. The arguments and the parameters are those of the :pyg: PyG layer, whose sums over many points
    lose their small terms under half-precision autocast.

    Args:
        in_channels: Number of channels $C$.
        eps: Added to the variance for numerical stability.
        momentum: Momentum of the running statistics.
        affine: Whether to learn a scale and a shift per channel.
        track_running_stats: Whether to track running statistics and normalize with them in evaluation mode.

    Shape:
        - Input: $(N, C)$ features, an optional $(N,)$ batch index and the optional number of batch elements.
        - Output: $(N, C)$.

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.layers.norms import InstanceNorm
        >>> norm = InstanceNorm(8)
        >>> x = torch.randn(10, 8)
        >>> norm(x, torch.tensor([0] * 6 + [1] * 4), batch_size=2).shape
        torch.Size([10, 8])

        ```
    """

    def forward(self, x: Tensor, batch: Optional[Tensor] = None, batch_size: Optional[int] = None) -> Tensor:
        dtype = torch.promote_types(x.dtype, torch.float32)
        return super().forward(x.to(dtype), batch, batch_size).to(x.dtype)
