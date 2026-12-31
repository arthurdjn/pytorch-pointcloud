from functools import partial
from typing import Callable, Dict, Optional, Tuple, Union

import pytest
import torch
from torch import Tensor

from torch_pointcloud.layers import serialized_attention
from torch_pointcloud.layers.serialized_attention import (
    RelativePositionalEncoding,
    SerializedAttention,
    SerializedAttentionRoPE,
    SerializedAttentionRPE,
    patch_layout,
    split_batch,
)
from torch_pointcloud.transforms.functional import divisible_pad
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _FLASH_ATTN_AVAILABLE

requires_flash_attn = pytest.mark.skipif(
    not (_CUDA_AVAILABLE and _FLASH_ATTN_AVAILABLE), reason="flash attention needs CUDA and flash-attn"
)


def test_relative_positional_encoding_forward() -> None:
    rpe = RelativePositionalEncoding(patch_size=8, num_heads=4)
    # (P, K, 3) of per-patch voxel coordinates
    pos_grid = torch.randint(0, 16, (2, 8, 3))
    out = rpe(pos_grid)
    assert out.shape == (2, 4, 8, 8)


def test_serialized_attention_forward_no_flash() -> None:
    attn = SerializedAttention(
        channels=16,
        num_heads=4,
        patch_size=8,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        use_flash_attn=False,
        upcast_attn=True,
        upcast_softmax=True,
    )
    n = 32
    x = torch.randn(n, 16)
    batch = torch.cat([torch.zeros(16), torch.ones(16)]).long()
    out = attn(x, None, batch, serialized_order=None, serialized_inverse=None, pos=None)
    assert out.shape == (n, 16)


def test_serialized_attention_channels_not_divisible_raises() -> None:
    with pytest.raises(ValueError, match="divisible"):
        SerializedAttention(channels=15, num_heads=4, patch_size=8, use_flash_attn=False)


def test_serialized_attention_rpe_forward() -> None:
    attn = SerializedAttentionRPE(
        channels=16,
        num_heads=4,
        patch_size=8,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        upcast_attn=True,
        upcast_softmax=True,
    )
    n = 32
    x = torch.randn(n, 16)
    pos_grid = torch.randint(0, 16, (n, 3))
    batch = torch.cat([torch.zeros(16), torch.ones(16)]).long()
    out = attn(x, pos_grid, batch, serialized_order=None, serialized_inverse=None, pos=None)
    assert out.shape == (n, 16)


def test_relative_positional_encoding_sums_the_three_axis_rows() -> None:
    """The bias at $(i, j)$ is the sum of the three per-axis table rows its relative offset selects."""
    rpe = RelativePositionalEncoding(patch_size=8, num_heads=4)
    with torch.no_grad():
        rpe.rpe_table.copy_(torch.arange(rpe.rpe_table.numel(), dtype=torch.float32).view_as(rpe.rpe_table))

    pos_grid = torch.tensor([[[0, 5, 2], [40, 1, 2], [3, 3, 9]]])
    out = rpe(pos_grid)

    boundary, stride = rpe.pos_boundary, rpe.rpe_num
    for i in range(3):
        for j in range(3):
            rows = [
                int((pos_grid[0, i, axis] - pos_grid[0, j, axis]).clamp(-boundary, boundary)) + boundary + axis * stride
                for axis in range(3)
            ]
            expected = rpe.rpe_table[rows].sum(dim=0)
            assert torch.equal(out[0, :, i, j], expected)


def test_serialized_attention_rpe_requires_pos_grid() -> None:
    attn = SerializedAttentionRPE(channels=16, num_heads=4, patch_size=8)
    x = torch.randn(8, 16)
    batch = torch.zeros(8, dtype=torch.long)
    with pytest.raises(ValueError, match="pos_grid"):
        attn(x, None, batch)


def test_serialized_attention_rope_forward_no_flash() -> None:
    attn = SerializedAttentionRoPE(
        channels=12,
        num_heads=2,
        patch_size=8,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        use_flash_attn=False,
        upcast_attn=True,
        upcast_softmax=True,
        rope_base=10.0,
    )
    n = 32
    x = torch.randn(n, 12)
    pos = torch.randn(n, 3)
    batch = torch.cat([torch.zeros(16), torch.ones(16)]).long()
    out = attn(x, None, batch, serialized_order=None, serialized_inverse=None, pos=pos)
    assert out.shape == (n, 12)


def test_serialized_attention_rope_requires_pos() -> None:
    attn = SerializedAttentionRoPE(channels=12, num_heads=2, patch_size=8, use_flash_attn=False)
    x = torch.randn(8, 12)
    batch = torch.zeros(8, dtype=torch.long)
    with pytest.raises(ValueError, match="pos"):
        attn(x, None, batch, pos=None)


def test_serialized_attention_rope_pos_follows_feature_permutation(monkeypatch: pytest.MonkeyPatch) -> None:
    """With B=2 and padding, RoPE must see `pos` gathered by the same permutation as the qkv rows."""
    torch.manual_seed(0)
    patch_size = 4
    attn = SerializedAttentionRoPE(channels=12, num_heads=2, patch_size=patch_size, use_flash_attn=False)
    n1, n2 = 6, 4
    x = torch.randn(n1 + n2, 12)
    pos = torch.randn(n1 + n2, 3)
    batch = torch.cat([torch.zeros(n1), torch.ones(n2)]).long()

    captured: Dict[str, Tensor] = {}
    rope_forward = attn.rope.forward

    def capture(q: Tensor, k: Tensor, p: Tensor) -> Tuple[Tensor, Tensor]:
        captured["pos"] = p
        return rope_forward(q, k, p)

    monkeypatch.setattr(attn.rope, "forward", capture)
    attn(x, None, batch, pos=pos)

    padded_indices, _, _ = divisible_pad(batch, patch_size, mode="above", pad_fill="replicate", return_inverse=True)
    assert padded_indices.numel() > batch.numel()  # the config must introduce padding
    torch.testing.assert_close(captured["pos"], pos[padded_indices])


@pytest.mark.parametrize(
    "qkv_dtype,flash_dtype",
    [
        pytest.param(None, torch.bfloat16, id="default"),
        pytest.param(torch.float16, torch.float16, id="float16"),
    ],
)
def test_serialized_attention_rope_qkv_dtype(
    qkv_dtype: Optional[torch.dtype], flash_dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`qkv_dtype` rounds Q, K, V before the float32 rotation and sets the flash attention dtype."""
    torch.manual_seed(0)
    monkeypatch.setattr(serialized_attention, "_FLASH_ATTN_AVAILABLE", True)
    attn = SerializedAttentionRoPE(
        channels=12,
        num_heads=2,
        patch_size=8,
        upcast_attn=False,
        upcast_softmax=False,
        qkv_dtype=qkv_dtype,
    )
    x = torch.randn(16, 12)
    pos = torch.randn(16, 3)
    batch = torch.zeros(16, dtype=torch.long)

    captured: Dict[str, Tensor] = {}
    rope_forward = attn.rope.forward

    def capture_rope(q: Tensor, k: Tensor, p: Tensor) -> Tuple[Tensor, Tensor]:
        captured["q"] = q
        return rope_forward(q, k, p)

    def capture_flash(qkv_packed: Tensor, *args: object) -> Tensor:
        captured["qkv_packed"] = qkv_packed
        return qkv_packed[:, 2]

    monkeypatch.setattr(attn.rope, "forward", capture_rope)
    monkeypatch.setattr(serialized_attention, "_flash_attend_qkv", capture_flash)
    out = attn(x, None, batch, pos=pos)

    assert out.dtype == torch.float32
    assert captured["q"].dtype == torch.float32
    assert captured["qkv_packed"].dtype == flash_dtype
    rounded = torch.equal(captured["q"], captured["q"].half().float())
    assert rounded == (qkv_dtype == torch.float16)


def test_serialized_attention_rope_rejects_an_unsupported_qkv_dtype() -> None:
    with pytest.raises(ValueError, match="qkv_dtype"):
        SerializedAttentionRoPE(channels=24, num_heads=2, patch_size=8, use_flash_attn=False, qkv_dtype=torch.float32)


def test_serialized_attention_rope_batched_matches_per_scene() -> None:
    """A padded B=2 forward matches running each scene separately (RoPE positions follow the padding)."""
    torch.manual_seed(0)
    attn = SerializedAttentionRoPE(channels=12, num_heads=2, patch_size=4, use_flash_attn=False)
    n1, n2 = 6, 4
    x = torch.randn(n1 + n2, 12)
    pos = torch.randn(n1 + n2, 3)
    batch = torch.cat([torch.zeros(n1), torch.ones(n2)]).long()

    out = attn(x, None, batch, pos=pos)
    out1 = attn(x[:n1], None, torch.zeros(n1, dtype=torch.long), pos=pos[:n1])
    out2 = attn(x[n1:], None, torch.zeros(n2, dtype=torch.long), pos=pos[n1:])
    torch.testing.assert_close(out[:n1], out1)
    torch.testing.assert_close(out[n1:], out2)


def test_serialized_attention_output_independent_of_co_batched_small_scene() -> None:
    """A scene at or above the patch size gives the same output whether it is batched alone or with a
    scene smaller than the patch: small scenes pad up to a full patch, they never shrink every scene's
    attention window."""
    torch.manual_seed(0)
    variants = [
        SerializedAttention(channels=24, num_heads=2, patch_size=8, use_flash_attn=False),
        SerializedAttentionRPE(channels=24, num_heads=2, patch_size=8),
        SerializedAttentionRoPE(channels=24, num_heads=2, patch_size=8, use_flash_attn=False),
    ]
    big = torch.randn(40, 24)
    small = torch.randn(3, 24)
    x = torch.cat([big, small])
    pos = torch.randn(43, 3)
    pos_grid = torch.randint(0, 16, (43, 3))
    batch = torch.cat([torch.zeros(40), torch.ones(3)]).long()
    solo_batch = torch.zeros(40, dtype=torch.long)

    for attn in variants:
        attn.eval()
        with torch.no_grad():
            out_cobatch = attn(x, pos_grid, batch, pos=pos)
            out_solo = attn(big, pos_grid[:40], solo_batch, pos=pos[:40])
        assert out_cobatch.shape == (43, 24)
        assert torch.equal(out_cobatch[:40], out_solo)


def test_serialized_attention_variants_accept_non_consecutive_batch_ids() -> None:
    """Batch ids {0, 2} behave exactly like {0, 1}; bincount over raw ids used to yield a zero patch size."""
    torch.manual_seed(0)
    n = 12
    x = torch.randn(n, 12)
    pos = torch.randn(n, 3)
    pos_grid = torch.randint(0, 8, (n, 3))
    consecutive = torch.cat([torch.zeros(6), torch.ones(6)]).long()
    gapped = torch.cat([torch.zeros(6), torch.full((6,), 2)]).long()

    attns = [
        SerializedAttention(channels=12, num_heads=2, patch_size=8, use_flash_attn=False),
        SerializedAttentionRPE(channels=12, num_heads=2, patch_size=8),
        SerializedAttentionRoPE(channels=12, num_heads=2, patch_size=8, use_flash_attn=False),
    ]
    for attn in attns:
        out_gapped = attn(x, pos_grid, gapped, pos=pos)
        assert torch.equal(out_gapped, attn(x, pos_grid, consecutive, pos=pos))


@pytest.mark.parametrize(
    "attention",
    [
        pytest.param(partial(SerializedAttention, use_flash_attn=False), id="default"),
        pytest.param(SerializedAttentionRPE, id="rpe"),
        pytest.param(partial(SerializedAttentionRoPE, use_flash_attn=False), id="rope"),
    ],
)
def test_serialized_attention_sample_below_the_patch_size_attends_to_each_point_once(
    attention: Callable[..., Union[SerializedAttention, SerializedAttentionRPE, SerializedAttentionRoPE]],
) -> None:
    torch.manual_seed(0)
    attn = attention(channels=12, num_heads=2, patch_size=16)
    x = 3 * torch.randn(10, 12)
    pos = torch.randn(10, 3)
    pos_grid = torch.randint(0, 8, (10, 3))
    batch = torch.zeros(10, dtype=torch.long)

    out = attn(x, pos_grid, batch, pos=pos)
    attn.patch_size = 10  # one whole patch, no padding
    torch.testing.assert_close(out, attn(x, pos_grid, batch, pos=pos))


@requires_flash_attn
@pytest.mark.parametrize("attention", [SerializedAttention, SerializedAttentionRoPE])
def test_serialized_attention_dense_matches_flash(
    attention: Callable[..., Union[SerializedAttention, SerializedAttentionRoPE]],
) -> None:
    torch.manual_seed(0)
    flash = attention(channels=48, num_heads=4, patch_size=64, upcast_attn=False, upcast_softmax=False).cuda()
    dense = attention(channels=48, num_heads=4, patch_size=64, use_flash_attn=False).cuda()
    dense.load_state_dict(flash.state_dict())
    batch = torch.repeat_interleave(torch.arange(4), torch.tensor([3, 40, 64, 150])).cuda()
    x, pos = 3 * torch.randn(257, 48).cuda(), torch.randn(257, 3).cuda()

    with torch.no_grad():
        torch.testing.assert_close(dense(x, None, batch, pos=pos), flash(x, None, batch, pos=pos), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "dtype,requires_grad,flash_dtype",
    [
        pytest.param(torch.float32, True, torch.bfloat16, id="float32-training"),
        pytest.param(torch.float32, False, torch.float16, id="float32-inference"),
        pytest.param(torch.float16, True, torch.float16, id="float16"),
        pytest.param(torch.bfloat16, False, torch.bfloat16, id="bfloat16"),
    ],
)
def test_serialized_attention_flash_dtype(
    dtype: torch.dtype, requires_grad: bool, flash_dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(serialized_attention, "_FLASH_ATTN_AVAILABLE", True)
    attn = SerializedAttention(channels=12, num_heads=2, patch_size=8, upcast_attn=False, upcast_softmax=False)
    attn.to(dtype).requires_grad_(requires_grad)
    captured: Dict[str, Tensor] = {}

    def capture_flash(qkv_packed: Tensor, *args: object) -> Tensor:
        captured["qkv_packed"] = qkv_packed
        return qkv_packed[:, 2]

    monkeypatch.setattr(serialized_attention, "_flash_attend_qkv", capture_flash)
    out = attn(torch.randn(16, 12, dtype=dtype), None, torch.zeros(16, dtype=torch.long))

    assert captured["qkv_packed"].dtype == flash_dtype
    assert out.dtype == dtype


@requires_flash_attn
def test_serialized_attention_flash_keeps_small_gradients() -> None:
    torch.manual_seed(0)
    attn = SerializedAttention(channels=48, num_heads=4, patch_size=64, upcast_attn=False, upcast_softmax=False).cuda()
    x, batch = torch.randn(256, 48).cuda(), torch.zeros(256, dtype=torch.long).cuda()

    (scaled,) = torch.autograd.grad(attn(x, None, batch).square().mean(), attn.qkv.weight)
    (small,) = torch.autograd.grad(attn(x, None, batch).square().mean() * 1e-6, attn.qkv.weight)
    torch.testing.assert_close(small * 1e6, scaled)


def test_patch_layout_pads_to_whole_patches() -> None:
    batch = torch.tensor([0] * 6 + [1] * 4)
    layout = patch_layout(batch, patch_size=4, mode="all")
    assert layout["padded_indices"].tolist() == [0, 1, 2, 3, 4, 5, 2, 3, 6, 7, 8, 9]
    assert layout["unpadded_indices"].tolist() == [0, 1, 2, 3, 4, 5, 8, 9, 10, 11]
    assert layout["padded_batch"].tolist() == [0] * 8 + [1] * 4
    assert layout["cu_seqlens"].tolist() == [0, 4, 8, 12] and layout["cu_seqlens"].dtype == torch.int32
    assert layout["repeated"] is None


def test_patch_layout_marks_the_repeated_slots_of_a_sample_below_the_patch_size() -> None:
    layout = patch_layout(torch.tensor([0] * 5 + [1] * 3), patch_size=4, mode="all")
    assert layout["padded_indices"].tolist() == [0, 1, 2, 3, 4, 1, 2, 3, 5, 6, 7, 5]
    assert layout["repeated"] is not None
    assert layout["repeated"].nonzero().flatten().tolist() == [11]


@pytest.mark.parametrize("attention", ["default", "rpe"])
def test_serialized_attention_accepts_precomputed_patch_layout(attention: str) -> None:
    torch.manual_seed(0)
    x = torch.randn(10, 16)
    pos_grid = torch.randint(0, 8, (10, 3))
    batch = torch.tensor([0] * 6 + [1] * 4)
    attn: Union[SerializedAttention, SerializedAttentionRPE]
    if attention == "default":
        attn = SerializedAttention(channels=16, num_heads=2, patch_size=4, use_flash_attn=False)
    else:
        attn = SerializedAttentionRPE(channels=16, num_heads=2, patch_size=4)
    attn.eval()
    expected = attn(x, pos_grid, batch)
    out = attn(x, pos_grid, batch, patch_layout=attn.patch_layout(batch))
    assert torch.equal(out, expected)


def test_split_batch() -> None:
    """Test that the split batch function splits the batch into smaller chunks below a maximum size."""
    batch = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 3, 3])
    max_size = 3

    expected_split_batch = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 3, 4])

    splitted_batch = split_batch(batch, max_size)
    assert torch.equal(splitted_batch, expected_split_batch)
