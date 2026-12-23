"""Source refinement layer with per-scene attention to the queries, for interleaved mask-predicting set decoders."""

from typing import List, Sequence

import torch.nn as nn
from torch import Tensor


class SourceRefinementLayer(nn.Module):
    r"""Source refinement layer: the sources of each scene attend to its queries, then to each other.

    The counterpart of `MaskedQueryDecoderLayer` for decoders that update their sources (e.g. superpoint features)
    between two query updates. Both attentions are post-normalized residuals; the position embedding of the sources is
    added to the attention queries, and to the self-attention keys.

    Args:
        embed_dim: Source and query embedding dimension.
        num_heads: Number of attention heads.
        dropout: Dropout probability of the attention weights and of every residual.

    Shape:
        - Input: the sources $(S_b, D)$ and their position embeddings $(S_b, D)$ of each scene, and the queries
          $(B, Q, D)$.
        - Output: the refined sources $(S_b, D)$ of each scene.

    Example:
        ```pycon
        >>> import torch
        >>> layer = SourceRefinementLayer(16, num_heads=2)
        >>> sources = [torch.randn(7, 16), torch.randn(4, 16)]
        >>> pos = [torch.randn(7, 16), torch.randn(4, 16)]
        >>> [source.shape for source in layer(sources, pos, torch.randn(2, 5, 16))]
        [torch.Size([7, 16]), torch.Size([4, 16])]

        ```
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm0 = nn.LayerNorm(embed_dim)
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, sources: Sequence[Tensor], pos: Sequence[Tensor], queries: Tensor) -> List[Tensor]:
        refined = []
        for query, source, pos_embed in zip(queries, sources, pos, strict=True):
            target = (source + pos_embed)[None]
            out = self.cross_attn(target, query[None], query[None], need_weights=False)[0]
            source = self.norm0(self.dropout(out[0]) + source)

            target = (source + pos_embed)[None]
            out = self.self_attn(target, target, source[None], need_weights=False)[0]
            refined.append(self.norm1(self.dropout(out[0]) + source))
        return refined
