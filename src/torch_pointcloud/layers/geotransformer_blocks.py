"""GeoTransformer blocks: the geometric structure embedding of a superpoint set and the attention layers using it."""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import MLP

from torch_pointcloud.utils.types import OptTensor

from .positional_encoding import PositionEmbeddingSine


class GeometricStructureEmbedding(nn.Module):
    r"""Geometric structure embedding of a superpoint set: pair-wise distances and triplet-wise angles.

    For every pair of superpoints $(i, j)$ the embedding sums a projection of the sinusoidal embedding of their
    distance $d_{ij} / \sigma_d$ and a projection of the sinusoidal embedding of the angles between
    $\vec{p_i p_j}$ and the vectors from $p_i$ to its $k$ nearest superpoints, scaled by $\sigma_a$ and reduced
    over the $k$ neighbors. A set of fewer than `angle_k + 1` superpoints measures the angles against all the
    others, and a single superpoint has no angular term. The distances lose precision far from the origin: center the
    points first when their coordinates are large next to their extent.

    Args:
        embed_dim: Embedding width $C$.
        sigma_d: Distance temperature, in the unit of the coordinates.
        sigma_a: Angle temperature, in degrees.
        angle_k: Number of nearest superpoints $k$ the angles are measured against.

    Shape:
        - Input: $(B, N, 3)$ superpoints.
        - Output: $(B, N, N, C)$.

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.layers import GeometricStructureEmbedding
        >>> embedding = GeometricStructureEmbedding(32, sigma_d=0.2, sigma_a=15.0, angle_k=3)
        >>> embedding(torch.rand(1, 20, 3)).shape
        torch.Size([1, 20, 20, 32])

        ```
    """

    def __init__(
        self,
        embed_dim: int,
        sigma_d: float,
        sigma_a: float,
        angle_k: int,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.sigma_d = sigma_d
        self.factor_a = 180.0 / (sigma_a * math.pi)
        self.angle_k = angle_k
        self.index_embedding = PositionEmbeddingSine(embed_dim, spatial_dim=1)
        self.proj_d = nn.Linear(embed_dim, embed_dim)
        self.proj_a = nn.Linear(embed_dim, embed_dim)

    @torch.no_grad()
    def embedding_indices(self, points: Tensor) -> Tuple[Tensor, Tensor]:
        r"""Distance indices $(B, N, N)$ and angular indices $(B, N, N, k)$ of a superpoint set."""
        batch_size, num_points, _ = points.shape
        dist_map = torch.cdist(points, points)  # (B, N, N)
        d_indices = dist_map / self.sigma_d

        k = min(self.angle_k, num_points - 1)
        knn_indices = dist_map.topk(k=k + 1, dim=2, largest=False)[1][:, :, 1:]  # (B, N, k)
        knn_indices = knn_indices.unsqueeze(3).expand(batch_size, num_points, k, 3)
        expanded_points = points.unsqueeze(1).expand(batch_size, num_points, num_points, 3)
        knn_points = torch.gather(expanded_points, dim=2, index=knn_indices)  # (B, N, k, 3)
        ref_vectors = knn_points - points.unsqueeze(2)  # (B, N, k, 3)
        anc_vectors = points.unsqueeze(1) - points.unsqueeze(2)  # (B, N, N, 3)
        ref_vectors = ref_vectors.unsqueeze(2).expand(batch_size, num_points, num_points, k, 3)
        anc_vectors = anc_vectors.unsqueeze(3).expand(batch_size, num_points, num_points, k, 3)
        sin_values = torch.linalg.norm(torch.cross(ref_vectors, anc_vectors, dim=-1), dim=-1)  # (B, N, N, k)
        cos_values = torch.sum(ref_vectors * anc_vectors, dim=-1)
        a_indices = torch.atan2(sin_values, cos_values) * self.factor_a
        return d_indices, a_indices

    def forward(self, points: Tensor) -> Tensor:
        d_indices, a_indices = self.embedding_indices(points)
        d_embeddings = self.proj_d(self.index_embedding(d_indices.unsqueeze(-1)))
        if a_indices.size(3) == 0:
            return d_embeddings
        a_embeddings = self.proj_a(self.index_embedding(a_indices.unsqueeze(-1))).amax(dim=3)
        return d_embeddings + a_embeddings


class GeometricAttention(nn.Module):
    r"""Multi-head attention over dense token sets, with an optional relative positional term.

    With `pos_embed`, the logits are $(q_i \cdot k_j + q_i \cdot p_{ij}) / \sqrt{d}$ where $p_{ij}$ is the
    projected pair-wise embedding, the geometric self-attention of GeoTransformer; without it the layer is plain
    scaled dot-product cross-attention.

    Args:
        embed_dim: Token width $C$, a multiple of `num_heads`.
        num_heads: Number of attention heads.
        relative_pos: Whether the layer projects and attends to a pair-wise positional embedding.

    Shape:
        - Input: $(B, N, C)$ queries, $(B, M, C)$ keys and values and an optional $(B, N, M, C)$ positional embedding.
        - Output: $(B, N, C)$.

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.layers import GeometricAttention
        >>> attention = GeometricAttention(32, num_heads=4, relative_pos=True)
        >>> x = torch.randn(1, 20, 32)
        >>> attention(x, x, x, pos_embed=torch.randn(1, 20, 20, 32)).shape
        torch.Size([1, 20, 32])

        ```
    """

    def __init__(self, embed_dim: int, num_heads: int, relative_pos: bool = False) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"`embed_dim` ({embed_dim}) must be a multiple of `num_heads` ({num_heads}).")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.proj_q = nn.Linear(embed_dim, embed_dim)
        self.proj_k = nn.Linear(embed_dim, embed_dim)
        self.proj_v = nn.Linear(embed_dim, embed_dim)
        self.proj_p: Optional[nn.Linear] = nn.Linear(embed_dim, embed_dim) if relative_pos else None

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        pos_embed: OptTensor = None,
    ) -> Tensor:
        batch_size, num_queries, _ = query.shape
        num_keys = key.size(1)
        q = self.proj_q(query).view(batch_size, num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.proj_k(key).view(batch_size, num_keys, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.proj_v(value).view(batch_size, num_keys, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.einsum("bhnc,bhmc->bhnm", q, k)
        if self.proj_p is not None:
            if pos_embed is None:
                raise ValueError("The relative positional attention needs `pos_embed`.")

            p = self.proj_p(pos_embed).view(batch_size, num_queries, num_keys, self.num_heads, self.head_dim)
            scores = scores + torch.einsum("bhnc,bnmhc->bhnm", q, p)
        scores = F.softmax(scores / self.head_dim**0.5, dim=-1)

        out = torch.matmul(scores, v)  # (B, H, N, C / H)
        return out.transpose(1, 2).reshape(batch_size, num_queries, self.embed_dim)


class GeometricTransformerLayer(nn.Module):
    r"""Post-norm transformer layer of GeoTransformer: attention, residual and norm, then a two-layer MLP, residual
    and norm.

    Args:
        embed_dim: Token width $C$.
        num_heads: Number of attention heads.
        relative_pos: Whether the attention takes the pair-wise positional embedding (the self-attention layers).

    Shape:
        - Input: $(B, N, C)$ tokens, $(B, M, C)$ memory tokens and an optional $(B, N, M, C)$ positional embedding.
        - Output: $(B, N, C)$.

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.layers import GeometricTransformerLayer
        >>> layer = GeometricTransformerLayer(32, num_heads=4)
        >>> layer(torch.randn(1, 20, 32), torch.randn(1, 15, 32)).shape
        torch.Size([1, 20, 32])

        ```
    """

    def __init__(self, embed_dim: int, num_heads: int, relative_pos: bool = False) -> None:
        super().__init__()
        self.attention = GeometricAttention(embed_dim, num_heads, relative_pos=relative_pos)
        self.linear = nn.Linear(embed_dim, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.mlp = MLP([embed_dim, embed_dim * 2, embed_dim], act="relu", norm=None, plain_last=True)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: Tensor,
        memory: Tensor,
        pos_embed: OptTensor = None,
    ) -> Tensor:
        hidden = self.attention(x, memory, memory, pos_embed=pos_embed)
        x = self.norm1(x + self.linear(hidden))
        return self.norm2(x + self.mlp(x))
