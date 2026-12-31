"""Serialized attention variants used by Point Transformer V3 and descendants."""

import math
from typing import TYPE_CHECKING, Optional, TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torch_pointcloud.layers.rope import Point3DRoPE
from torch_pointcloud.transforms.functional import divisible_pad
from torch_pointcloud.transforms.voxelization import PadMode
from torch_pointcloud.utils.conversion import batch_to_offset
from torch_pointcloud.utils.imports import _FLASH_ATTN_GITHUB_URL, optional_import
from torch_pointcloud.utils.types import OptTensor

if TYPE_CHECKING:
    import flash_attn


flash_attn, _FLASH_ATTN_AVAILABLE = optional_import("flash_attn", url=_FLASH_ATTN_GITHUB_URL)


@torch.no_grad()
def split_batch(batch: Tensor, max_size: int) -> Tensor:
    """Split batches into multiple sub-batches of a given size.

    Note:
        The batch is only splitted if it is larger than the given size.
        If not, the batch is returned as is.

    Note:
        If you want to split batches smaller than the given size,
        you can use the `divisible_pad` function before splitting the batch.

    Args:
        batch: The batch indices of the points.
        max_size: The maximum size of the sub-batches.

    Returns:
        The sub-batch indices.

    Examples:
        ```pycon
        >>> import torch
        >>> batch = torch.tensor([0, 0, 0, 1, 1, 1, 1, 2, 2, 3])
        >>> split_batch(batch, max_size=2)
        tensor([0, 0, 1, 2, 2, 3, 3, 4, 4, 5])

        ```
    """
    device = batch.device
    _, counts = torch.unique(batch, return_counts=True)
    sub_counts = torch.div(counts + max_size - 1, max_size, rounding_mode="floor")
    sub_offsets = torch.cumsum(sub_counts, dim=0) - sub_counts
    start = torch.cumsum(counts, dim=0) - counts
    group = torch.repeat_interleave(torch.arange(counts.numel(), device=device), counts, output_size=batch.numel())
    position = torch.arange(batch.numel(), device=device) - start[group]
    return sub_offsets[group] + torch.div(position, max_size, rounding_mode="floor")


class PatchLayout(TypedDict):
    r"""Padding and patch offsets of one point set for serialized attention.

    Every block of a stage attends over the same points, so the encoder builds this once per stage with
    `patch_layout` and hands it to its blocks instead of recomputing it in every attention call.

    Attributes:
        padded_indices: Row of every padded slot, shape $(N_p,)$.
        unpadded_indices: Padded slot of every row, shape $(N,)$.
        padded_batch: Batch index of every padded slot, shape $(N_p,)$.
        cu_seqlens: Cumulative patch lengths as `int32`, shape $(P + 1,)$, the layout flash attention takes.
        repeated: Whether every padded slot repeats a row of its own patch, shape $(N_p,)$, or `None` when no slot does.
            Dense attention masks these slots, so a sample smaller than the patch attends to each of its points once.
    """

    padded_indices: Tensor
    unpadded_indices: Tensor
    padded_batch: Tensor
    cu_seqlens: Tensor
    repeated: OptTensor


def patch_layout(batch: Tensor, patch_size: int, mode: PadMode) -> PatchLayout:
    r"""Pad every sample to whole patches of `patch_size` points and derive the patch offsets.

    Flash attention handles a sample smaller than the patch as a short variable-length patch, so it only pads
    samples at or above the patch size (`mode="above"`); the dense reshape needs every sample padded to a full
    patch (`mode="all"`). Padding, never shrinking, keeps the patches of one sample independent of its co-batched
    neighbors.

    Args:
        batch: Batch index of every point, sorted, shape $(N,)$.
        patch_size: Number of points per attention patch.
        mode: Which samples to pad, see `divisible_pad`.

    Returns:
        The `PatchLayout` of the points.
    """
    padded_indices, unpadded_indices, padded_batch = divisible_pad(
        batch,
        patch_size,
        mode=mode,
        pad_fill="replicate",
        return_inverse=True,
    )
    offset = batch_to_offset(split_batch(padded_batch, patch_size))
    cu_seqlens = torch.cat([offset.new_zeros(1), offset]).int()
    repeated: OptTensor = None
    if mode != "above":
        # The padding of a sample of several patches copies the slots exactly one patch earlier: only the copies inside
        # the single patch of a smaller sample are nearer to their original.
        slots = torch.arange(padded_indices.numel(), device=batch.device)
        copies = (slots - unpadded_indices[padded_indices]) % patch_size > 0
        repeated = copies if copies.any() else None

    return {
        "padded_indices": padded_indices,
        "unpadded_indices": unpadded_indices,
        "padded_batch": padded_batch,
        "cu_seqlens": cu_seqlens,
        "repeated": repeated,
    }


class RelativePositionalEncoding(nn.Module):
    r"""Table-based relative position bias added to the attention logits of a serialized patch.

    Each axis of the clamped relative grid coordinates indexes its own slice of a shared table, and the three
    per-head biases are summed. Clamping leaves $\text{rpe\_num}^3$ distinct offsets, so the three rows are
    summed once per *combination* into a lookup table and the bias is a single gather. Summing them per point
    pair instead would hold $(\text{pairs}, 3)$ offsets and $(\text{pairs}, 3, H)$ gathered rows, which on a
    large cloud is the peak allocation of the whole model.

    Args:
        patch_size: Number of points attending to each other, setting the clamping boundary.
        num_heads: Number of attention heads.

    Shape:
        - Input: $(P, K, 3)$ integer grid coordinates, $K$ points per patch.
        - Output: $(P, H, K, K)$ bias, aligned with the attention logits.

    Example:
        ```python
        import torch

        from torch_pointcloud.layers import RelativePositionalEncoding

        rpe = RelativePositionalEncoding(patch_size=8, num_heads=4)
        bias = rpe(torch.randint(0, 16, (2, 8, 3)))
        bias.shape  # (2, 4, 8, 8)
        ```
    """

    def __init__(self, patch_size: int, num_heads: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.pos_boundary = int(math.pow(4 * patch_size, 1 / 3) * 2)
        self.rpe_num = 2 * self.pos_boundary + 1
        self.rpe_table = nn.Parameter(torch.zeros(3 * self.rpe_num, num_heads))
        nn.init.trunc_normal_(self.rpe_table, std=0.02)

    def _relative_index(self, pos: Tensor) -> Tensor:
        r"""Clamped relative offset of every point pair along one axis. $(P, K) \to (P, K, K)$."""
        relative = pos.unsqueeze(2) - pos.unsqueeze(1)
        return relative.clamp(-self.pos_boundary, self.pos_boundary) + self.pos_boundary

    def forward(self, pos_grid: Tensor) -> Tensor:
        table = self.rpe_table.view(3, self.rpe_num, self.num_heads)
        combined = table[0].view(-1, 1, 1, self.num_heads) + table[1].view(1, -1, 1, self.num_heads)
        combined = combined + table[2].view(1, 1, -1, self.num_heads)

        x, y, z = pos_grid.unbind(dim=-1)
        idx = self._relative_index(x) * self.rpe_num + self._relative_index(y)
        idx = idx * self.rpe_num + self._relative_index(z)

        encodings = combined.view(-1, self.num_heads).index_select(0, idx.reshape(-1))
        encodings = encodings.view(idx.shape + (self.num_heads,))

        return encodings.permute(0, 3, 1, 2)

    def extra_repr(self) -> str:
        return f"patch_size={self.patch_size}, num_heads={self.num_heads}"


def _flash_attend_qkv(
    qkv_packed: Tensor,
    cu_seqlens: Tensor,
    patch_size: int,
    scale: float,
    attn_drop: float,
    training: bool,
) -> Tensor:
    """Variable-length flash attention over the patches of a `PatchLayout`."""
    return flash_attn.flash_attn_varlen_qkvpacked_func(
        qkv_packed,
        cu_seqlens,
        max_seqlen=patch_size,
        dropout_p=attn_drop if training else 0,
        softmax_scale=scale,
    )


class SerializedAttention(nn.Module):
    r"""Vanilla serialized attention from
    :arxiv: [Point Transformer V3](https://arxiv.org/abs/2312.10035).

    No positional information is added inside attention itself: relative
    structure comes from the conditional position embedding (CPE) applied
    around each block.

    Flash Attention attends in the half precision of the projected features. Features in another precision are rounded
    to bfloat16 when gradients are recorded, to float16 otherwise.

    Note:
        The input must be batch-blocked: each sample's points contiguous (a sorted `batch`), and
        any `serialized_order` must keep samples contiguous (the serialization codes embed the
        batch index). Otherwise patches silently mix points from different samples and attention
        leaks across the batch.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_flash_attn: bool = True,
        upcast_attn: bool = True,
        upcast_softmax: bool = True,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads}).")

        if use_flash_attn:
            if not _FLASH_ATTN_AVAILABLE:
                raise ImportError(
                    "`flash_attn` is required when `use_flash_attn=True`. Install with `pip install flash-attn` "
                    "or pass `use_flash_attn=False`."
                )

            if upcast_attn:
                raise ValueError("Upcasting attention is not supported with Flash Attention.")

            if upcast_softmax:
                raise ValueError("Upcasting softmax is not supported with Flash Attention.")

        self.channels = channels
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.scale = qk_scale or (channels // num_heads) ** -0.5
        self.attn_drop = attn_drop
        self.proj_drop = proj_drop
        self.use_flash_attn = use_flash_attn
        self.pad_mode: PadMode = "above" if use_flash_attn else "all"
        self.upcast_attn = upcast_attn
        self.upcast_softmax = upcast_softmax

        self.qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        self.proj = nn.Linear(channels, channels)

    def patch_layout(self, batch: Tensor) -> PatchLayout:
        """The `PatchLayout` this layer needs for `batch`; build it once per stage and pass it to `forward`."""
        return patch_layout(batch, self.patch_size, self.pad_mode)

    def forward(
        self,
        x: Tensor,
        pos_grid: OptTensor,
        batch: Tensor,
        serialized_order: OptTensor = None,
        serialized_inverse: OptTensor = None,
        pos: OptTensor = None,
        patch_layout: Optional[PatchLayout] = None,
    ) -> Tensor:
        H, C = self.num_heads, self.channels
        patch_size = self.patch_size
        layout = patch_layout or self.patch_layout(batch)
        padded_indices, unpadded_indices = layout["padded_indices"], layout["unpadded_indices"]

        order = serialized_order[padded_indices] if serialized_order is not None else padded_indices
        inverse = unpadded_indices[serialized_inverse] if serialized_inverse is not None else unpadded_indices
        qkv = self.qkv(x)[order]

        if self.use_flash_attn:
            dtype = qkv.dtype
            if dtype not in (torch.float16, torch.bfloat16):
                # float16 rounds less, bfloat16 keeps the small gradients that underflow in float16.
                dtype = torch.bfloat16 if qkv.requires_grad else torch.float16
            qkv_packed = qkv.to(dtype).reshape(-1, 3, H, C // H)
            feat = _flash_attend_qkv(
                qkv_packed, layout["cu_seqlens"], patch_size, self.scale, self.attn_drop, self.training
            )
            feat = feat.reshape(-1, C).to(qkv.dtype)
        else:
            K = patch_size
            q, k, v = qkv.reshape(-1, K, 3, H, C // H).permute(2, 0, 3, 1, 4).unbind(dim=0)
            if self.upcast_attn:
                q = q.float()
                k = k.float()

            attn = (q * self.scale) @ k.transpose(-2, -1)
            if self.upcast_softmax:
                attn = attn.float()

            if layout["repeated"] is not None:
                attn.masked_fill_(layout["repeated"].view(-1, 1, 1, K), -math.inf)

            attn = attn.softmax(dim=-1)
            attn = F.dropout(attn, p=self.attn_drop, training=self.training).to(qkv.dtype)
            feat = (attn @ v).transpose(1, 2).reshape(-1, C)

        feat = feat[inverse]
        feat = self.proj(feat)
        return F.dropout(feat, p=self.proj_drop, training=self.training)


class SerializedAttentionRPE(nn.Module):
    r"""Serialized attention with a learned relative position bias.

    Adds a learned per-head bias indexed by the integer voxel-grid offset
    between query and key inside each patch. Flash Attention does not support
    arbitrary attention biases, so this variant always uses the manual softmax
    path.

    Note:
        The input must be batch-blocked: each sample's points contiguous (a sorted `batch`), and
        any `serialized_order` must keep samples contiguous (the serialization codes embed the
        batch index). Otherwise patches silently mix points from different samples and attention
        leaks across the batch.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        upcast_attn: bool = True,
        upcast_softmax: bool = True,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads}).")

        self.channels = channels
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.scale = qk_scale or (channels // num_heads) ** -0.5
        self.attn_drop = attn_drop
        self.proj_drop = proj_drop
        self.use_flash_attn = False
        self.pad_mode: PadMode = "all"
        self.upcast_attn = upcast_attn
        self.upcast_softmax = upcast_softmax

        self.qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        self.proj = nn.Linear(channels, channels)
        self.rpe = RelativePositionalEncoding(patch_size, num_heads)

    def patch_layout(self, batch: Tensor) -> PatchLayout:
        """The `PatchLayout` this layer needs for `batch`; build it once per stage and pass it to `forward`."""
        return patch_layout(batch, self.patch_size, self.pad_mode)

    def forward(
        self,
        x: Tensor,
        pos_grid: OptTensor,
        batch: Tensor,
        serialized_order: OptTensor = None,
        serialized_inverse: OptTensor = None,
        pos: OptTensor = None,
        patch_layout: Optional[PatchLayout] = None,
    ) -> Tensor:
        if pos_grid is None:
            raise ValueError("`pos_grid` must be provided for SerializedAttentionRPE.")

        H, C = self.num_heads, self.channels
        patch_size = self.patch_size
        layout = patch_layout or self.patch_layout(batch)
        padded_indices, unpadded_indices = layout["padded_indices"], layout["unpadded_indices"]

        order = serialized_order[padded_indices] if serialized_order is not None else padded_indices
        inverse = unpadded_indices[serialized_inverse] if serialized_inverse is not None else unpadded_indices
        qkv = self.qkv(x)[order]
        pos_grid_ordered = pos_grid[order]

        K = patch_size
        q, k, v = qkv.reshape(-1, K, 3, H, C // H).permute(2, 0, 3, 1, 4).unbind(dim=0)
        if self.upcast_attn:
            q = q.float()
            k = k.float()

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn + self.rpe(pos_grid_ordered.reshape(-1, K, 3))
        if self.upcast_softmax:
            attn = attn.float()

        if layout["repeated"] is not None:
            attn.masked_fill_(layout["repeated"].view(-1, 1, 1, K), -math.inf)

        attn = attn.softmax(dim=-1)
        attn = F.dropout(attn, p=self.attn_drop, training=self.training).to(qkv.dtype)
        feat = (attn @ v).transpose(1, 2).reshape(-1, C)

        feat = feat[inverse]
        feat = self.proj(feat)
        return F.dropout(feat, p=self.proj_drop, training=self.training)


class SerializedAttentionRoPE(nn.Module):
    r"""Serialized attention with 3D rotary position embedding from
    :arxiv: [Utonia](https://arxiv.org/abs/2603.03283).

    Rotates $Q$, $K$ via [`Point3DRoPE`](rope.md) using the real-valued metric
    position of each token. Flash Attention is supported and attends in bfloat16,
    or in `qkv_dtype`.

    Args:
        channels: Feature width $C$, divisible by `num_heads`.
        num_heads: Number of attention heads.
        patch_size: Number of points per attention patch.
        qkv_bias: Whether the QKV projection has a bias.
        qk_scale: Attention logit scale; `None` uses $1 / \sqrt{\text{head\_dim}}$.
        attn_drop: Dropout on the attention weights.
        proj_drop: Dropout after the output projection.
        use_flash_attn: Whether attention runs through flash attention, which requires `flash-attn` and a CUDA device.
        upcast_attn: Whether the manual attention path computes the logits in fp32; must be `False` with flash
            attention.
        upcast_softmax: Whether the manual attention path computes the softmax in fp32; must be `False` with flash
            attention.
        rope_base: Frequency base of the rotary position embedding.
        qkv_dtype: `torch.float16` or `torch.bfloat16`: flash attention rounds $Q$, $K$, $V$ to it before the
            rotation, rotates them in float32 and attends in it; training in float16 needs a loss scale. `None` attends
            in bfloat16 without the rounding. The manual attention path ignores it.

    Note:
        The input must be batch-blocked: each sample's points contiguous (a sorted `batch`), and
        any `serialized_order` must keep samples contiguous (the serialization codes embed the
        batch index). Otherwise patches silently mix points from different samples and attention
        leaks across the batch.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_flash_attn: bool = True,
        upcast_attn: bool = True,
        upcast_softmax: bool = True,
        rope_base: float = 10.0,
        qkv_dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads}).")

        if qkv_dtype not in (None, torch.float16, torch.bfloat16):
            raise ValueError(f"`qkv_dtype` must be torch.float16, torch.bfloat16 or None, got {qkv_dtype}.")

        if use_flash_attn:
            if not _FLASH_ATTN_AVAILABLE:
                raise ImportError(
                    "`flash_attn` is required when `use_flash_attn=True`. Install with `pip install flash-attn` "
                    "or pass `use_flash_attn=False`."
                )

            if upcast_attn:
                raise ValueError("Upcasting attention is not supported with Flash Attention.")

            if upcast_softmax:
                raise ValueError("Upcasting softmax is not supported with Flash Attention.")

        self.channels = channels
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.scale = qk_scale or (channels // num_heads) ** -0.5
        self.attn_drop = attn_drop
        self.proj_drop = proj_drop
        self.use_flash_attn = use_flash_attn
        self.pad_mode: PadMode = "above" if use_flash_attn else "all"
        self.upcast_attn = upcast_attn
        self.upcast_softmax = upcast_softmax
        self.qkv_dtype = qkv_dtype

        self.qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        self.proj = nn.Linear(channels, channels)
        self.rope = Point3DRoPE(head_dim=channels // num_heads, base=rope_base)

    def patch_layout(self, batch: Tensor) -> PatchLayout:
        """The `PatchLayout` this layer needs for `batch`; build it once per stage and pass it to `forward`."""
        return patch_layout(batch, self.patch_size, self.pad_mode)

    def forward(
        self,
        x: Tensor,
        pos_grid: OptTensor,
        batch: Tensor,
        serialized_order: OptTensor = None,
        serialized_inverse: OptTensor = None,
        pos: OptTensor = None,
        patch_layout: Optional[PatchLayout] = None,
    ) -> Tensor:
        if pos is None:
            raise ValueError("`pos` must be provided for SerializedAttentionRoPE.")

        H, C = self.num_heads, self.channels
        patch_size = self.patch_size
        layout = patch_layout or self.patch_layout(batch)
        padded_indices, unpadded_indices = layout["padded_indices"], layout["unpadded_indices"]

        order = serialized_order[padded_indices] if serialized_order is not None else padded_indices
        inverse = unpadded_indices[serialized_inverse] if serialized_inverse is not None else unpadded_indices
        qkv = self.qkv(x)[order]
        pos_ordered = pos[order]

        q, k, v = qkv.reshape(-1, 3, H, C // H).unbind(dim=1)
        if self.use_flash_attn and self.qkv_dtype is not None:
            q, k = q.to(self.qkv_dtype).float(), k.to(self.qkv_dtype).float()
        q, k = self.rope(q, k, pos_ordered)

        if self.use_flash_attn:
            dtype = self.qkv_dtype or torch.bfloat16
            qkv_packed = torch.stack([q.to(dtype), k.to(dtype), v.to(dtype)], dim=1)
            feat = _flash_attend_qkv(
                qkv_packed, layout["cu_seqlens"], patch_size, self.scale, self.attn_drop, self.training
            )
            feat = feat.reshape(-1, C).to(qkv.dtype)
        else:
            K = patch_size
            q = q.reshape(-1, K, H, C // H).permute(0, 2, 1, 3)
            k = k.reshape(-1, K, H, C // H).permute(0, 2, 1, 3)
            v = v.reshape(-1, K, H, C // H).permute(0, 2, 1, 3)
            if self.upcast_attn:
                q = q.float()
                k = k.float()

            attn = (q * self.scale) @ k.transpose(-2, -1)
            if self.upcast_softmax:
                attn = attn.float()

            if layout["repeated"] is not None:
                attn.masked_fill_(layout["repeated"].view(-1, 1, 1, K), -math.inf)

            attn = attn.softmax(dim=-1)
            attn = F.dropout(attn, p=self.attn_drop, training=self.training).to(qkv.dtype)
            feat = (attn @ v).transpose(1, 2).reshape(-1, C)

        feat = feat[inverse]
        feat = self.proj(feat)
        return F.dropout(feat, p=self.proj_drop, training=self.training)
