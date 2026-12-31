r"""Transformer building blocks for point-cloud backbones and detectors."""

from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.nn import MLP

from torch_pointcloud.layers.act import create_act
from torch_pointcloud.layers.dropouts import DropPath
from torch_pointcloud.layers.norms import create_norm, is_graph_layer_norm
from torch_pointcloud.utils.imports import _FLASH_ATTN_GITHUB_URL, optional_import
from torch_pointcloud.utils.types import OptTensor

if TYPE_CHECKING:
    import flash_attn


flash_attn, _FLASH_ATTN_AVAILABLE = optional_import("flash_attn", url=_FLASH_ATTN_GITHUB_URL)


class Attention(nn.Module):
    r"""Multi-head self-attention over a dense token sequence.

    Computes scaled dot-product attention with a single fused `qkv` projection and an
    output `proj`. An optional additive `mask` is added to the pre-softmax attention
    logits, which supports local / windowed attention (masked positions get a large
    negative bias).

    Args:
        dim: Token dimension $C$. Must be divisible by `num_heads`.
        num_heads: Number of attention heads $h$.
        qkv_bias: Whether the fused query/key/value projection uses a bias.
        qk_scale: Override for the $1/\sqrt{d_\text{head}}$ logit scale. Defaults to
            $d_\text{head}^{-1/2}$ when `None`.
        attn_dropout: Dropout applied to the attention weights.
        proj_dropout: Dropout applied to the output projection.

    Shape:
        - Input: $(B, N, C)$ tokens and an optional `mask` broadcastable to
            $(B, h, N, N)$.
        - Output: $(B, N, C)$.

    Example:
        ```python
        import torch
        from torch_pointcloud.layers import Attention

        attn = Attention(384, num_heads=6)
        x = torch.randn(2, 64, 384)
        y = attn(x)
        print(y.shape)
        ```
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(self, x: Tensor, mask: OptTensor = None) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn = attn + mask

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossAttention(nn.Module):
    r"""Multi-head cross-attention from a query sequence to a key / value sequence.

    Queries are projected from `x` and keys / values from `y`, so a few global tokens can attend over a long
    local token sequence without entering it. The query and key / value projections mirror the fused `qkv` of
    `Attention`, followed by the same output `proj`.

    Args:
        dim: Token dimension $C$. Must be divisible by `num_heads`.
        num_heads: Number of attention heads $h$.
        qkv_bias: Whether the query and key / value projections use a bias.
        qk_scale: Override for the $1/\sqrt{d_\text{head}}$ logit scale. Defaults to
            $d_\text{head}^{-1/2}$ when `None`.
        attn_dropout: Dropout applied to the attention weights.
        proj_dropout: Dropout applied to the output projection.

    Shape:
        - Input: $(B, N_q, C)$ queries and $(B, N_{kv}, C)$ keys / values.
        - Output: $(B, N_q, C)$.

    Example:
        ```python
        import torch
        from torch_pointcloud.layers import CrossAttention

        attn = CrossAttention(384, num_heads=6)
        queries = torch.randn(2, 3, 384)
        tokens = torch.randn(2, 64, 384)
        y = attn(queries, tokens)
        print(y.shape)
        ```
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        B, N, C = x.shape
        M = y.shape[1]
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)
        kv = self.kv(y).reshape(B, M, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class TransformerBlock(nn.Module):
    r"""Pre-norm transformer block: residual multi-head attention then a residual MLP.

    Applies $x \leftarrow x + \text{DropPath}(\text{Attn}(\text{Norm}(x)))$ followed by
    $x \leftarrow x + \text{DropPath}(\text{MLP}(\text{Norm}(x)))$. The feed-forward is a
    plain-last `torch_geometric.nn.MLP` of hidden size $\lfloor C \cdot \text{mlp\_ratio}
    \rfloor$, so activation and dropout are configurable through the resolver API.

    Args:
        dim: Token dimension $C$.
        num_heads: Number of attention heads.
        mlp_ratio: Hidden-to-input ratio of the feed-forward MLP.
        qkv_bias: Whether the attention `qkv` projection uses a bias.
        qk_scale: Override for the attention logit scale.
        dropout: Dropout used in the MLP and the attention output projection.
        attn_dropout: Dropout applied to the attention weights.
        drop_path: Stochastic-depth rate for the two residual branches.
        act: Activation for the feed-forward MLP.
        act_kwargs: Extra arguments for the activation.
        norm: Normalization applied before attention and before the MLP; `"layer_norm"` resolves to a per-token
            `LayerNorm`.
        norm_kwargs: Extra arguments for the normalization.

    Shape:
        - Input: $(B, N, C)$ tokens and an optional `mask` broadcastable to
            $(B, h, N, N)$.
        - Output: $(B, N, C)$.

    Example:
        ```python
        import torch
        from torch_pointcloud.layers import TransformerBlock

        block = TransformerBlock(384, num_heads=6, drop_path=0.1)
        x = torch.randn(2, 64, 384)
        y = block(x)
        print(y.shape)
        ```
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        drop_path: float = 0.0,
        act: Union[str, Callable, None] = "gelu",
        act_kwargs: Optional[Dict[str, Any]] = None,
        norm: Union[str, Callable, None] = nn.LayerNorm,
        norm_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        if is_graph_layer_norm(norm):
            # PyG resolves "layer_norm" to a graph LayerNorm, which normalizes over every token of the batch.
            norm_kwargs = {"mode": "node", **(norm_kwargs or {})}

        def make_norm() -> nn.Module:
            module = create_norm(norm, dim, **(norm_kwargs or {}))
            if module is None:
                raise ValueError("TransformerBlock requires a normalization layer, got norm=None.")

            return module

        self.norm1 = make_norm()
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )
        self.drop_path = DropPath(drop_path)
        self.norm2 = make_norm()
        self.mlp = MLP(
            [dim, int(dim * mlp_ratio), dim],
            act=act,
            act_kwargs=act_kwargs,
            norm=None,
            dropout=dropout,
            plain_last=True,
        )

    def forward(self, x: Tensor, mask: OptTensor = None) -> Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PackedAttention(nn.Module):
    r"""Multi-head self-attention over every sample of a packed token batch.

    Each token attends to every token of its own sample and to none of the others. Queries and keys are optionally
    layer-normalized per head (`qk_norm`), then rotated from the token positions by `rope`, a rotary position embedding
    called as `rope(q, k, pos)` (`AxialRoPE`, `Point3DRoPE`). The samples are given in the variable-length layout of
    flash attention: `cu_seqlens` holds the cumulative token counts $[0, n_0, n_0 + n_1, \ldots]$ of the contiguous
    samples and `max_seqlen` the largest count, which both paths trust (build them once from a sorted batch index with
    `batch_to_cu_seqlens`). With `use_flash_attn`, attention runs the variable-length flash attention kernel in the
    half precision of the tokens (float32 tokens are rounded to bfloat16 when gradients are recorded, to float16
    otherwise), which needs the `flash-attn` package and CUDA tensors; otherwise `scaled_dot_product_attention` over the
    samples padded to `max_seqlen`, in the input precision (in float32, several times slower than the flash kernel on a
    GPU).

    Args:
        embed_dim: Token dimension $C$, divisible by `num_heads`.
        num_heads: Number of attention heads $h$.
        qkv_bias: Whether the fused query/key/value projection uses a bias.
        qk_norm: Whether queries and keys go through a `LayerNorm` over the head channels.
        rope: Rotary position embedding of head dimension $C / h$, or `None` to attend without positions.
        use_flash_attn: Whether to run the flash attention kernel.

    Shape:
        - Input: $(N, C)$ tokens, $(B + 1,)$ `int32` `cu_seqlens`, the integer `max_seqlen` and, with `rope`, $(N, 3)$
          positions.
        - Output: $(N, C)$.

    Example:
        ```python
        import torch
        from torch_pointcloud.layers import AxialRoPE, PackedAttention
        from torch_pointcloud.utils.conversion import batch_to_cu_seqlens

        attn = PackedAttention(64, num_heads=2, rope=AxialRoPE((6, 6, 4), base=100.0), use_flash_attn=False)
        batch = torch.tensor([0] * 30 + [1] * 50)
        x = attn(torch.randn(80, 64), batch_to_cu_seqlens(batch).int(), 50, pos=torch.randint(0, 16, (80, 3)))
        ```
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        rope: Optional[nn.Module] = None,
        use_flash_attn: bool = True,
    ) -> None:
        if embed_dim % num_heads != 0:
            raise ValueError(f"`embed_dim` ({embed_dim}) must be divisible by `num_heads` ({num_heads}).")

        if use_flash_attn and not _FLASH_ATTN_AVAILABLE:
            raise ImportError(
                "`flash_attn` is required when `use_flash_attn=True`. Install with `pip install flash-attn` "
                "or pass `use_flash_attn=False`."
            )

        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.use_flash_attn = use_flash_attn

        head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=qkv_bias)
        self.q_norm: nn.Module = nn.LayerNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm: nn.Module = nn.LayerNorm(head_dim) if qk_norm else nn.Identity()
        self.rope = rope
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: Tensor, cu_seqlens: Tensor, max_seqlen: int, pos: OptTensor = None) -> Tensor:
        if self.use_flash_attn and not x.is_cuda:
            raise ValueError("The flash attention kernel needs CUDA tensors; pass `use_flash_attn=False` on the CPU.")

        N, C = x.shape
        q, k, v = self.qkv(x).view(N, 3, self.num_heads, C // self.num_heads).unbind(dim=1)
        q, k = self.q_norm(q).to(q.dtype), self.k_norm(k).to(k.dtype)
        if self.rope is not None:
            if pos is None:
                raise ValueError("`pos` is required to rotate the queries and keys with `rope`.")

            q, k = self.rope(q, k, pos)

        qkv = torch.stack([q, k, v], dim=1)  # (N, 3, H, D)
        if self.use_flash_attn:
            if qkv.dtype == torch.float32:
                # float16 rounds less, bfloat16 keeps the small gradients that underflow in float16.
                qkv = qkv.to(torch.bfloat16 if qkv.requires_grad else torch.float16)
            out = flash_attn.flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen=max_seqlen)
            out = out.reshape(N, C).to(x.dtype)
        else:
            # Index-based padding, sized from `x` and `max_seqlen`, keeps the fallback free of host synchronizations.
            lengths = cu_seqlens.diff().long()
            batch_size = lengths.numel()
            batch = torch.repeat_interleave(torch.arange(batch_size, device=x.device), lengths, output_size=N)
            index = torch.arange(N, device=x.device) - cu_seqlens.long()[batch] + batch * max_seqlen
            padded = qkv.new_zeros(batch_size * max_seqlen, *qkv.shape[1:])
            padded[index] = qkv
            q, k, v = padded.view(batch_size, max_seqlen, *qkv.shape[1:]).permute(2, 0, 3, 1, 4)  # (B, H, L, D)
            mask = torch.arange(max_seqlen, device=x.device) < lengths[:, None]
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
            out = out.transpose(1, 2).flatten(0, 1).index_select(0, index).flatten(1)

        return self.proj(out)


class PackedTransformerBlock(nn.Module):
    r"""Pre-norm transformer block over a packed token batch: global attention within each sample, then an MLP.

    Applies $x \leftarrow x + \text{DropPath}(\text{Attn}(\text{Norm}(x)))$ with `PackedAttention`, then
    $x \leftarrow x + \text{DropPath}(\text{MLP}(\text{Norm}(x)))$ with a two-layer `torch_geometric.nn.MLP` of hidden
    size $\lfloor C \cdot \text{mlp\_ratio} \rfloor$.

    Args:
        embed_dim: Token dimension $C$.
        num_heads: Number of attention heads.
        mlp_ratio: Hidden-to-input ratio of the MLP.
        qkv_bias: Whether the attention `qkv` projection uses a bias.
        qk_norm: Whether queries and keys are layer-normalized per head.
        drop_path: Stochastic-depth rate of the two residual branches.
        act: Activation of the MLP.
        act_kwargs: Extra arguments for the activation.
        norm: Normalization applied to every token before attention and before the MLP; `"layer_norm"` resolves to a
            per-token `LayerNorm`.
        norm_kwargs: Extra arguments for the normalization.
        rope: Rotary position embedding of the attention, see `PackedAttention`.
        use_flash_attn: Whether attention runs the flash attention kernel.

    Shape:
        - Input: $(N, C)$ tokens, $(B + 1,)$ `int32` `cu_seqlens`, the integer `max_seqlen` and, with `rope`, $(N, 3)$
          positions.
        - Output: $(N, C)$.

    Example:
        ```python
        import torch
        from torch_pointcloud.layers import AxialRoPE, PackedTransformerBlock
        from torch_pointcloud.utils.conversion import batch_to_cu_seqlens

        block = PackedTransformerBlock(64, 2, rope=AxialRoPE((6, 6, 4), base=100.0), use_flash_attn=False)
        batch = torch.tensor([0] * 30 + [1] * 50)
        x = block(torch.randn(80, 64), batch_to_cu_seqlens(batch).int(), 50, pos=torch.randint(0, 16, (80, 3)))
        ```
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_norm: bool = False,
        drop_path: float = 0.0,
        act: Union[str, Callable, None] = "gelu",
        act_kwargs: Optional[Dict[str, Any]] = None,
        norm: Union[str, Callable] = nn.LayerNorm,
        norm_kwargs: Optional[Dict[str, Any]] = None,
        rope: Optional[nn.Module] = None,
        use_flash_attn: bool = True,
    ) -> None:
        super().__init__()
        if is_graph_layer_norm(norm):
            # PyG resolves "layer_norm" to a graph LayerNorm, which normalizes over every sample of the packed batch.
            norm_kwargs = {"mode": "node", **(norm_kwargs or {})}

        def make_norm() -> nn.Module:
            module = create_norm(norm, embed_dim, **(norm_kwargs or {}))
            assert module is not None
            return module

        self.norm1 = make_norm()
        self.attn = PackedAttention(
            embed_dim,
            num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            rope=rope,
            use_flash_attn=use_flash_attn,
        )
        self.drop_path = DropPath(drop_path)
        self.norm2 = make_norm()
        self.mlp = MLP(
            [embed_dim, int(embed_dim * mlp_ratio), embed_dim],
            act=act,
            act_kwargs=act_kwargs,
            norm=None,
            plain_last=True,
        )

    def forward(self, x: Tensor, cu_seqlens: Tensor, max_seqlen: int, pos: OptTensor = None) -> Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), cu_seqlens, max_seqlen, pos=pos))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class TransformerEncoderLayer(nn.Module):
    r"""DETR-style transformer encoder layer: self-attention with positional embeddings added to the query and key,
    then a feed-forward block, each wrapped in a residual.

    Tokens are sequence-first, $(S, B, C)$, as `nn.MultiheadAttention` expects. With `norm_first` the layer norms
    are applied to the input of each sub-block (pre-norm); otherwise after each residual sum (post-norm).

    Args:
        embed_dim: Token embedding dimension.
        num_heads: Number of attention heads.
        mlp_dim: Hidden width of the feed-forward block.
        dropout: Dropout probability.
        act: Activation type or callable for the feed-forward block.
        act_kwargs: Extra activation arguments.
        norm_first: Whether to normalize the input of each sub-block rather than its residual sum.

    Shape:
        Input: $(S, B, C)$ tokens, an optional $(S, S)$ attention mask, $(B, S)$ key padding mask and $(S, B, C)$ positions
        Output: $(S, B, C)$ tokens
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_dim: int,
        dropout: float,
        *,
        act: Union[str, Callable, None] = "relu",
        act_kwargs: Optional[Dict[str, Any]] = None,
        norm_first: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.norm_first = norm_first
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.linear1 = nn.Linear(embed_dim, mlp_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(mlp_dim, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = create_act(act, **(act_kwargs or {})) or nn.ReLU()

    def _self_attention(self, x: Tensor, pos: OptTensor, attn_mask: OptTensor, key_padding_mask: OptTensor) -> Tensor:
        q = k = x if pos is None else x + pos
        return self.self_attn(q, k, value=x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)[0]

    def _feed_forward(self, x: Tensor) -> Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))

    def forward(
        self,
        src: Tensor,
        src_mask: OptTensor = None,
        src_key_padding_mask: OptTensor = None,
        pos: OptTensor = None,
    ) -> Tensor:
        if self.norm_first:
            src = src + self.dropout1(self._self_attention(self.norm1(src), pos, src_mask, src_key_padding_mask))
            return src + self.dropout2(self._feed_forward(self.norm2(src)))

        src = self.norm1(src + self.dropout1(self._self_attention(src, pos, src_mask, src_key_padding_mask)))
        return self.norm2(src + self.dropout2(self._feed_forward(src)))


class TransformerDecoderLayer(nn.Module):
    r"""DETR-style transformer decoder layer: self-attention over the queries, cross-attention onto the memory and a
    feed-forward block, each wrapped in a residual.

    Query positions are added to the self-attention query and key and to the cross-attention query; memory
    positions are added to the cross-attention key. With `pos_in_value` both are added to the attention values as
    well. Tokens are sequence-first, $(S, B, C)$. With `norm_first` the layer norms are applied to the input of each
    sub-block (pre-norm); otherwise after each residual sum (post-norm).

    Args:
        embed_dim: Token embedding dimension.
        num_heads: Number of attention heads.
        mlp_dim: Hidden width of the feed-forward block.
        dropout: Dropout probability.
        act: Activation type or callable for the feed-forward block.
        act_kwargs: Extra activation arguments.
        norm_first: Whether to normalize the input of each sub-block rather than its residual sum.
        pos_in_value: Whether the positional embeddings are also added to the attention values.

    Shape:
        Input: $(T, B, C)$ queries, $(S, B, C)$ memory, $(S, B, C)$ memory positions, $(T, B, C)$ query positions and
            an optional $(B, S)$ memory key padding mask
        Output: $(T, B, C)$ queries
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_dim: int,
        dropout: float,
        *,
        act: Union[str, Callable, None] = "relu",
        act_kwargs: Optional[Dict[str, Any]] = None,
        norm_first: bool = True,
        pos_in_value: bool = False,
    ) -> None:
        super().__init__()
        self.norm_first = norm_first
        self.pos_in_value = pos_in_value
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.linear1 = nn.Linear(embed_dim, mlp_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(mlp_dim, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = create_act(act, **(act_kwargs or {})) or nn.ReLU()

    def _self_attention(self, x: Tensor, query_pos: OptTensor) -> Tensor:
        q = k = x if query_pos is None else x + query_pos
        value = q if self.pos_in_value else x
        return self.self_attn(q, k, value=value)[0]

    def _cross_attention(
        self,
        x: Tensor,
        memory: Tensor,
        pos: OptTensor,
        query_pos: OptTensor,
        memory_key_padding_mask: OptTensor,
    ) -> Tensor:
        query = x if query_pos is None else x + query_pos
        key = memory if pos is None else memory + pos
        value = key if self.pos_in_value else memory
        return self.multihead_attn(query=query, key=key, value=value, key_padding_mask=memory_key_padding_mask)[0]

    def _feed_forward(self, x: Tensor) -> Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))

    def forward(
        self,
        tgt: Tensor,
        memory: Tensor,
        *,
        pos: OptTensor = None,
        query_pos: OptTensor = None,
        memory_key_padding_mask: OptTensor = None,
    ) -> Tensor:
        if self.norm_first:
            tgt = tgt + self.dropout1(self._self_attention(self.norm1(tgt), query_pos))
            tgt = tgt + self.dropout2(
                self._cross_attention(self.norm2(tgt), memory, pos, query_pos, memory_key_padding_mask)
            )
            return tgt + self.dropout3(self._feed_forward(self.norm3(tgt)))

        tgt = self.norm1(tgt + self.dropout1(self._self_attention(tgt, query_pos)))
        tgt = self.norm2(
            tgt + self.dropout2(self._cross_attention(tgt, memory, pos, query_pos, memory_key_padding_mask))
        )
        return self.norm3(tgt + self.dropout3(self._feed_forward(tgt)))


class TransformerCrossEncoderLayer(nn.Module):
    r"""Pre-norm transformer layer over two token sets: self-attention within each set, cross-attention between
    them, then a feed-forward `MLP`, each a residual update of its normalized input.

    Fixed parts: a `LayerNorm` before each sub-block, a ReLU in the `MLP`, and no dropout.

    The positional embeddings are added to the queries, keys and values of both attentions. The two sets share the
    weights of every sub-block, and the two cross-attention updates both read the sets as they were before it.
    Tokens are batch-first, $(B, N, C)$, or unbatched, $(N, C)$.

    Args:
        embed_dim: Token embedding dimension $C$.
        num_heads: Number of attention heads.
        mlp_dim: Hidden width of the feed-forward `MLP`.

    Shape:
        - Input: $(B, N, C)$ and $(B, M, C)$ tokens, their positional embeddings of the same shapes and the
          optional $(B, N)$ and $(B, M)$ key padding masks, `True` on the padding; or $(N, C)$ and $(M, C)$ tokens.
        - Output: the updated tokens, of the shapes of the inputs.

    Example:
        ```python
        import torch
        from torch_pointcloud.layers import TransformerCrossEncoderLayer

        layer = TransformerCrossEncoderLayer(256, num_heads=8, mlp_dim=1024)
        src, ref = torch.randn(2, 64, 256), torch.randn(2, 48, 256)
        src, ref = layer(src, ref, torch.randn(2, 64, 256), torch.randn(2, 48, 256))
        print(src.shape, ref.shape)
        ```
    """

    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.mlp = MLP([embed_dim, mlp_dim, embed_dim], act="relu", norm=None, plain_last=True)

    def forward(
        self,
        src: Tensor,
        ref: Tensor,
        src_pos_embed: Tensor,
        ref_pos_embed: Tensor,
        src_key_padding_mask: OptTensor = None,
        ref_key_padding_mask: OptTensor = None,
    ) -> Tuple[Tensor, Tensor]:
        src_tokens = self.norm1(src) + src_pos_embed
        ref_tokens = self.norm1(ref) + ref_pos_embed
        src_update, _ = self.self_attn(
            src_tokens,
            src_tokens,
            src_tokens,
            key_padding_mask=src_key_padding_mask,
            need_weights=False,
        )
        ref_update, _ = self.self_attn(
            ref_tokens,
            ref_tokens,
            ref_tokens,
            key_padding_mask=ref_key_padding_mask,
            need_weights=False,
        )
        src, ref = src + src_update, ref + ref_update

        src_tokens = self.norm2(src) + src_pos_embed
        ref_tokens = self.norm2(ref) + ref_pos_embed
        src_update, _ = self.cross_attn(
            src_tokens,
            ref_tokens,
            ref_tokens,
            key_padding_mask=ref_key_padding_mask,
            need_weights=False,
        )
        ref_update, _ = self.cross_attn(
            ref_tokens,
            src_tokens,
            src_tokens,
            key_padding_mask=src_key_padding_mask,
            need_weights=False,
        )
        src, ref = src + src_update, ref + ref_update

        src = src + self.mlp(self.norm3(src))
        ref = ref + self.mlp(self.norm3(ref))
        return src, ref
