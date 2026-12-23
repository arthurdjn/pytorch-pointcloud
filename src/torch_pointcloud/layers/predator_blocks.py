"""Predator blocks: edge convolutions within a cloud and cross-attention between two clouds."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import MLP

from torch_pointcloud.ops.cluster import knn_table

from .norms import create_norm


class EdgeConvBlock(nn.Module):
    r"""Two edge convolutions over the $k$ nearest points of every point of a cloud, fused by a linear layer.

    Each edge convolution maps $[x_i, x_j - x_i]$ over the $k$ nearest points $j$ of $i$, itself excluded, through a
    linear layer, an instance normalization over the edges of the cloud and a leaky ReLU of slope 0.2, then takes the
    maximum over the neighbors. The input, the first and the second outputs are concatenated and mixed back to
    `channels` by a linear layer, an instance normalization over the points and a leaky ReLU. The normalizations have
    no affine parameters and the linear layers no bias. A cloud of $k$ points or fewer uses all its other points as
    neighbors.

    Args:
        channels: Feature width $C$.
        k: Number of neighbors.

    Shape:
        - Input: $(N, C)$ features and $(N, 3)$ positions of one cloud of at least two points.
        - Output: $(N, C)$.

    Example:
        ```python
        import torch
        from torch_pointcloud.layers import EdgeConvBlock

        block = EdgeConvBlock(64, k=10)
        x, pos = torch.randn(200, 64), torch.rand(200, 3)
        out = block(x, pos)
        print(out.shape)
        ```
    """

    def __init__(self, channels: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.lin1 = nn.Linear(2 * channels, channels, bias=False)
        self.norm1 = create_norm("instance_norm", channels) or nn.Identity()
        self.lin2 = nn.Linear(2 * channels, 2 * channels, bias=False)
        self.norm2 = create_norm("instance_norm", 2 * channels) or nn.Identity()
        self.lin3 = nn.Linear(4 * channels, channels, bias=False)
        self.norm3 = create_norm("instance_norm", channels) or nn.Identity()

    def forward(self, x: Tensor, pos: Tensor) -> Tensor:
        if x.size(0) < 2:
            raise ValueError(f"An edge convolution needs a cloud of at least two points, got {x.size(0)}.")

        k = min(self.k, x.size(0) - 1)
        table = knn_table(pos, pos, k + 1)[:, 1:]  # (N, k), the point itself dropped

        center = x.unsqueeze(1).expand(-1, k, -1)
        edges = self.lin1(torch.cat([center, x[table] - center], dim=2))  # (N, k, C)
        edges = F.leaky_relu(self.norm1(edges.flatten(0, 1)), negative_slope=0.2)
        x1 = edges.view(-1, k, edges.size(1)).amax(dim=1)

        center = x1.unsqueeze(1).expand(-1, k, -1)
        edges = self.lin2(torch.cat([center, x1[table] - center], dim=2))  # (N, k, 2C)
        edges = F.leaky_relu(self.norm2(edges.flatten(0, 1)), negative_slope=0.2)
        x2 = edges.view(-1, k, edges.size(1)).amax(dim=1)

        out = self.norm3(self.lin3(torch.cat([x, x1, x2], dim=1)))
        return F.leaky_relu(out, negative_slope=0.2)


class CrossAttentionBlock(nn.Module):
    r"""Cross-attention update of a cloud from another: multi-head attention from its points to the points of the
    other cloud, then a two-layer `MLP` on the features concatenated with the attended message.

    The block returns the update, which the caller adds to the features. The hidden layer of the `MLP` is followed
    by an instance normalization over the points of the cloud.

    Args:
        channels: Feature width $C$, a multiple of `num_heads`.
        num_heads: Number of attention heads.

    Shape:
        - Input: $(N, C)$ features of a cloud and $(M, C)$ features of the cloud it attends to.
        - Output: $(N, C)$.

    Example:
        ```python
        import torch
        from torch_pointcloud.layers import CrossAttentionBlock

        block = CrossAttentionBlock(64, num_heads=4)
        x, memory = torch.randn(200, 64), torch.randn(150, 64)
        x = x + block(x, memory)
        print(x.shape)
        ```
    """

    def __init__(self, channels: int, num_heads: int) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(channels, num_heads)
        self.mlp = MLP([2 * channels, 2 * channels, channels], act="relu", norm="instance_norm", plain_last=True)

    def forward(self, x: Tensor, memory: Tensor) -> Tensor:
        message, _ = self.attention(x, memory, memory, need_weights=False)
        return self.mlp(torch.cat([x, message], dim=1))
