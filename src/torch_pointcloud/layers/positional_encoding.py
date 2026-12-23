"""Fixed positional embeddings of continuous coordinates."""

import math
from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class PositionEmbeddingSine(nn.Module):
    r"""Parameter-free sinusoidal positional embedding of continuous coordinates.

    Each of the $n$ coordinate axes is multiplied by `scale` and expanded into $F / 2$ frequencies
    $\omega_i = \text{temperature}^{-2i / F}$, with $F = 2 \lfloor d / 2n \rfloor$ channels per axis, as interleaved
    $\sin(\omega_i p), \cos(\omega_i p)$ pairs; the axes are concatenated and the channels left over when $d$ is not a
    multiple of $2n$ are zero-padded.

    Args:
        embed_dim: The output embedding dimension $d$.
        spatial_dim: The number of input coordinate dimensions $n$.
        temperature: The frequency base of the geometric progression.
        scale: The factor multiplying the coordinates before the embedding.

    Shape:
        - Input: $(*, n)$.
        - Output: $(*, d)$.

    Example:
        ```python
        import torch
        from torch_pointcloud.layers import PositionEmbeddingSine

        pe = PositionEmbeddingSine(384)
        center = torch.randn(2, 64, 3)
        emb = pe(center)
        print(emb.shape)
        ```
    """

    def __init__(
        self,
        embed_dim: int,
        spatial_dim: int = 3,
        temperature: float = 10000.0,
        scale: float = 1.0,
    ) -> None:
        if embed_dim < 2 * spatial_dim:
            raise ValueError(
                f"`embed_dim` must be at least `2 * spatial_dim` = {2 * spatial_dim} to hold one sine / cosine pair "
                f"per axis, got {embed_dim}."
            )

        super().__init__()
        self.spatial_dim = spatial_dim
        self.embed_dim = embed_dim
        self.num_pos_feats = embed_dim // spatial_dim // 2 * 2
        self.temperature = temperature
        self.padding = embed_dim - self.num_pos_feats * spatial_dim
        self.scale = scale

    def forward(self, pos: Tensor) -> Tensor:
        if pos.size(-1) != self.spatial_dim:
            raise ValueError(
                f"`pos` must have {self.spatial_dim} coordinates in its last dimension, got {pos.size(-1)}."
            )

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=pos.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode="trunc") / self.num_pos_feats)

        pos = pos * self.scale
        pos_divided = pos.unsqueeze(-1) / dim_t
        pos_sin = pos_divided[..., 0::2].sin()
        pos_cos = pos_divided[..., 1::2].cos()
        emb = torch.stack([pos_sin, pos_cos], dim=-1).reshape(*pos.shape[:-1], -1)
        return F.pad(emb, (0, self.padding)).to(pos.dtype)


class PositionEmbeddingFourier(nn.Module):
    r"""Random Fourier-feature positional embedding of continuous coordinates, normalized against a range.

    The coordinates are min-max normalized to $[0, 1]$ against `input_range`, scaled by $2 \pi$ and projected by a
    fixed Gaussian matrix $B \in \mathbb{R}^{n \times d / 2}$ drawn at construction; the embedding is
    $[\sin(2 \pi p B), \cos(2 \pi p B)]$, as in
    :arxiv: [Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional
    Domains](https://arxiv.org/abs/2006.10739). $B$ is a buffer, so a checkpoint restores it.

    Args:
        embed_dim: The output embedding dimension $d$ (even).
        spatial_dim: The number of input coordinate dimensions $n$.

    Shape:
        - Input: positions $(*, n)$ and the `(min, max)` corners of the range, each broadcastable to them.
        - Output: $(*, d)$.

    Example:
        ```python
        import torch
        from torch_pointcloud.layers import PositionEmbeddingFourier

        pe = PositionEmbeddingFourier(256)
        pos = torch.rand(100, 3)
        emb = pe(pos, (pos.min(dim=0).values, pos.max(dim=0).values))
        print(emb.shape)  # torch.Size([100, 256])
        ```
    """

    gauss_b: Tensor

    def __init__(self, embed_dim: int, spatial_dim: int = 3) -> None:
        if embed_dim % 2 != 0:
            raise ValueError(f"`embed_dim` must be even, got {embed_dim}.")

        super().__init__()
        self.embed_dim = embed_dim
        self.spatial_dim = spatial_dim
        self.register_buffer("gauss_b", torch.empty(spatial_dim, embed_dim // 2).normal_())

    @torch.no_grad()
    def forward(self, pos: Tensor, input_range: Tuple[Tensor, Tensor]) -> Tensor:
        if pos.size(-1) != self.spatial_dim:
            raise ValueError(
                f"`pos` must have {self.spatial_dim} coordinates in its last dimension, got {pos.size(-1)}."
            )

        lo, hi = input_range
        # A range flat along one axis has no extent there.
        pos = (pos - lo) / (hi - lo).clamp(min=1e-6) * (2 * math.pi)
        proj = torch.mm(pos.reshape(-1, self.spatial_dim), self.gauss_b).view(*pos.shape[:-1], -1)
        return torch.cat([proj.sin(), proj.cos()], dim=-1)
