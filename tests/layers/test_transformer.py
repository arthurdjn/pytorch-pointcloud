from typing import Any, Tuple

import pytest
import torch
from torch import Tensor, nn

from torch_pointcloud.layers.rope import AxialRoPE
from torch_pointcloud.layers.transformer import (
    Attention,
    CrossAttention,
    PackedAttention,
    PackedTransformerBlock,
    TransformerBlock,
    TransformerCrossEncoderLayer,
    TransformerDecoderLayer,
    TransformerEncoderLayer,
)
from torch_pointcloud.utils.conversion import batch_to_cu_seqlens
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _FLASH_ATTN_AVAILABLE


@pytest.mark.parametrize("norm_first", [True, False])
def test_transformer_encoder_layer_forward(norm_first: bool) -> None:
    torch.manual_seed(0)
    layer = TransformerEncoderLayer(32, 4, 64, dropout=0.0, norm_first=norm_first).eval()
    src = torch.randn(10, 2, 32)
    pos = torch.randn(10, 2, 32)
    mask = torch.zeros(10, 10, dtype=torch.bool)
    out = layer(src, src_mask=mask, pos=pos)
    assert out.shape == (10, 2, 32)
    assert not torch.allclose(out, layer(src))


@pytest.mark.parametrize("norm_first", [True, False])
@pytest.mark.parametrize("pos_in_value", [False, True])
def test_transformer_decoder_layer_forward(norm_first: bool, pos_in_value: bool) -> None:
    torch.manual_seed(0)
    layer = TransformerDecoderLayer(32, 4, 64, dropout=0.0, norm_first=norm_first, pos_in_value=pos_in_value).eval()
    tgt = torch.randn(6, 2, 32)
    memory = torch.randn(10, 2, 32)
    pos = torch.randn(10, 2, 32)
    query_pos = torch.randn(6, 2, 32)
    padding = torch.zeros(2, 10, dtype=torch.bool)
    padding[:, -2:] = True
    out = layer(tgt, memory, pos=pos, query_pos=query_pos, memory_key_padding_mask=padding)
    assert out.shape == (6, 2, 32)


def test_transformer_decoder_layer_pos_in_value_only_matters_with_positions() -> None:
    torch.manual_seed(0)
    plain = TransformerDecoderLayer(32, 4, 64, dropout=0.0).eval()
    in_value = TransformerDecoderLayer(32, 4, 64, dropout=0.0, pos_in_value=True).eval()
    in_value.load_state_dict(plain.state_dict())
    tgt, memory = torch.randn(6, 2, 32), torch.randn(10, 2, 32)
    assert torch.allclose(plain(tgt, memory), in_value(tgt, memory))


def test_transformer_cross_encoder_layer_ignores_padding() -> None:
    torch.manual_seed(0)
    layer = TransformerCrossEncoderLayer(8, num_heads=2, mlp_dim=16).eval()
    src, ref = torch.randn(1, 5, 8), torch.randn(1, 4, 8)
    src_pos_embed, ref_pos_embed = torch.randn(1, 5, 8), torch.randn(1, 4, 8)
    padded_ref = torch.cat([ref, torch.randn(1, 3, 8)], dim=1)
    padded_ref_pos_embed = torch.cat([ref_pos_embed, torch.randn(1, 3, 8)], dim=1)
    ref_key_padding_mask = torch.tensor([[False] * 4 + [True] * 3])
    with torch.no_grad():
        out_src, out_ref = layer(src, ref, src_pos_embed, ref_pos_embed)
        padded_src, padded_out_ref = layer(
            src,
            padded_ref,
            src_pos_embed,
            padded_ref_pos_embed,
            ref_key_padding_mask=ref_key_padding_mask,
        )
    assert torch.allclose(out_src, padded_src, atol=1e-5)
    assert torch.allclose(out_ref, padded_out_ref[:, :4], atol=1e-5)


def test_transformer_cross_encoder_layer_updates_both_sets_from_their_previous_state() -> None:
    torch.manual_seed(0)
    layer = TransformerCrossEncoderLayer(8, num_heads=2, mlp_dim=16).eval()
    src, ref = torch.randn(2, 5, 8), torch.randn(2, 4, 8)
    src_pos_embed, ref_pos_embed = torch.randn(2, 5, 8), torch.randn(2, 4, 8)
    with torch.no_grad():
        out_src, out_ref = layer(src, ref, src_pos_embed, ref_pos_embed)
        swapped_ref, swapped_src = layer(ref, src, ref_pos_embed, src_pos_embed)
    assert out_src.shape == (2, 5, 8) and out_ref.shape == (2, 4, 8)
    assert torch.allclose(out_src, swapped_src, atol=1e-6) and torch.allclose(out_ref, swapped_ref, atol=1e-6)


def test_transformer_cross_encoder_layer_takes_unbatched_tokens() -> None:
    torch.manual_seed(0)
    layer = TransformerCrossEncoderLayer(8, num_heads=2, mlp_dim=16).eval()
    src, ref = torch.randn(1, 5, 8), torch.randn(1, 4, 8)
    src_pos_embed, ref_pos_embed = torch.randn(1, 5, 8), torch.randn(1, 4, 8)
    with torch.no_grad():
        out_src, out_ref = layer(src, ref, src_pos_embed, ref_pos_embed)
        single_src, single_ref = layer(src[0], ref[0], src_pos_embed[0], ref_pos_embed[0])
    assert torch.allclose(out_src[0], single_src, atol=1e-5) and torch.allclose(out_ref[0], single_ref, atol=1e-5)


def test_cross_attention_matches_self_attention_on_its_own_tokens() -> None:
    torch.manual_seed(0)
    attn = Attention(32, num_heads=4, qkv_bias=True).eval()
    cross = CrossAttention(32, num_heads=4, qkv_bias=True).eval()
    with torch.no_grad():
        cross.q.weight.copy_(attn.qkv.weight[:32])
        cross.q.bias.copy_(attn.qkv.bias[:32])
        cross.kv.weight.copy_(attn.qkv.weight[32:])
        cross.kv.bias.copy_(attn.qkv.bias[32:])
        cross.proj.load_state_dict(attn.proj.state_dict())
    x = torch.randn(2, 10, 32)

    assert torch.allclose(cross(x, x), attn(x), atol=1e-6)


def test_cross_attention_output_follows_the_queries() -> None:
    attn = CrossAttention(32, num_heads=4).eval()
    queries = torch.randn(2, 3, 32)
    tokens = torch.randn(2, 10, 32)

    out = attn(queries, tokens)

    assert out.shape == (2, 3, 32)
    assert torch.allclose(attn(queries[:, :1], tokens), out[:, :1], atol=1e-6)


def _packed_tokens(lengths: Tuple[int, ...], channels: int) -> Tuple[Tensor, Tensor, Tensor, int]:
    batch = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    x = torch.randn(batch.numel(), channels)
    pos = torch.randint(0, 32, (batch.numel(), 3))
    return x, pos, batch_to_cu_seqlens(batch).int(), max(lengths)


def test_packed_attention_matches_each_sample_alone() -> None:
    torch.manual_seed(0)
    attn = PackedAttention(32, 2, qk_norm=True, rope=AxialRoPE((3, 3, 2), base=100.0), use_flash_attn=False)
    x, pos, cu_seqlens, max_seqlen = _packed_tokens((7, 12, 5), 32)

    out = attn(x, cu_seqlens, max_seqlen, pos=pos)

    for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
        alone = attn(x[start:end], torch.tensor([0, end - start], dtype=torch.int32), end - start, pos=pos[start:end])
        torch.testing.assert_close(out[start:end], alone)


def test_packed_attention_without_rope_ignores_positions() -> None:
    torch.manual_seed(0)
    attn = PackedAttention(32, 2, use_flash_attn=False)
    x, pos, cu_seqlens, max_seqlen = _packed_tokens((7, 12), 32)

    out = attn(x, cu_seqlens, max_seqlen)

    assert out.shape == x.shape
    torch.testing.assert_close(attn(x, cu_seqlens, max_seqlen, pos=pos), out)


def test_packed_attention_with_rope_requires_positions() -> None:
    attn = PackedAttention(32, 2, rope=AxialRoPE((3, 3, 2), base=100.0), use_flash_attn=False)
    x, _, cu_seqlens, max_seqlen = _packed_tokens((7, 12), 32)

    with pytest.raises(ValueError, match="pos"):
        attn(x, cu_seqlens, max_seqlen)


@pytest.mark.skipif(not (_CUDA_AVAILABLE and _FLASH_ATTN_AVAILABLE), reason="flash attention needs CUDA and flash-attn")
def test_packed_attention_flash_matches_scaled_dot_product() -> None:
    torch.manual_seed(0)
    attn = PackedAttention(64, 4, qk_norm=True, rope=AxialRoPE((3, 3, 2), base=100.0)).cuda()
    x, pos, cu_seqlens, max_seqlen = _packed_tokens((70, 120, 50), 64)
    x, pos, cu_seqlens = x.cuda(), pos.cuda(), cu_seqlens.cuda()

    flash = attn(x, cu_seqlens, max_seqlen, pos=pos)
    attn.use_flash_attn = False
    reference = attn(x, cu_seqlens, max_seqlen, pos=pos)

    torch.testing.assert_close(flash, reference, atol=2e-3, rtol=1e-2)


def test_packed_transformer_block_backward() -> None:
    torch.manual_seed(0)
    block = PackedTransformerBlock(32, 2, drop_path=0.1, rope=AxialRoPE((3, 3, 2), base=100.0), use_flash_attn=False)
    x, pos, cu_seqlens, max_seqlen = _packed_tokens((9, 4), 32)
    x.requires_grad_(True)

    out = block(x, cu_seqlens, max_seqlen, pos=pos)
    out.sum().backward()

    assert out.shape == x.shape
    assert x.grad is not None


def test_packed_transformer_block_builds_the_given_norm() -> None:
    block = PackedTransformerBlock(32, 2, norm=nn.RMSNorm, norm_kwargs={"eps": 1e-6}, use_flash_attn=False)
    x, _, cu_seqlens, max_seqlen = _packed_tokens((9, 4), 32)

    assert isinstance(block.norm1, nn.RMSNorm) and isinstance(block.norm2, nn.RMSNorm)
    assert block.norm1.eps == 1e-6
    assert block(x, cu_seqlens, max_seqlen).shape == x.shape


@pytest.mark.skipif(not (_CUDA_AVAILABLE and _FLASH_ATTN_AVAILABLE), reason="flash attention needs CUDA and flash-attn")
def test_packed_attention_flash_attends_in_bfloat16_for_bfloat16_tokens() -> None:
    torch.manual_seed(0)
    attn = PackedAttention(64, 4, qk_norm=True, rope=AxialRoPE((3, 3, 2), base=100.0)).cuda().bfloat16()
    x, pos, cu_seqlens, max_seqlen = _packed_tokens((70, 120, 50), 64)
    # Values beyond the float16 range overflow if the kernel is fed float16 instead of the tokens' bfloat16.
    x, pos, cu_seqlens = (x * 1e5).cuda().bfloat16(), pos.cuda(), cu_seqlens.cuda()

    flash = attn(x, cu_seqlens, max_seqlen, pos=pos)
    attn.use_flash_attn = False
    reference = attn(x, cu_seqlens, max_seqlen, pos=pos)

    assert flash.dtype == torch.bfloat16
    assert bool(torch.isfinite(flash).all())
    torch.testing.assert_close(flash, reference, atol=1e3, rtol=2e-2)


@pytest.mark.skipif(not (_CUDA_AVAILABLE and _FLASH_ATTN_AVAILABLE), reason="flash attention needs CUDA and flash-attn")
def test_packed_attention_flash_keeps_small_gradients() -> None:
    torch.manual_seed(0)
    attn = PackedAttention(64, 4).cuda()
    x, _, cu_seqlens, max_seqlen = _packed_tokens((70, 120, 50), 64)
    x, cu_seqlens = x.cuda(), cu_seqlens.cuda()

    (scaled,) = torch.autograd.grad(attn(x, cu_seqlens, max_seqlen).square().mean(), attn.qkv.weight)
    (small,) = torch.autograd.grad(attn(x, cu_seqlens, max_seqlen).square().mean() * 1e-6, attn.qkv.weight)
    torch.testing.assert_close(small * 1e6, scaled)


def test_packed_attention_without_flash_attn_installed_names_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("torch_pointcloud.layers.transformer._FLASH_ATTN_AVAILABLE", False)

    with pytest.raises(ImportError, match="use_flash_attn=False"):
        PackedAttention(32, 2, use_flash_attn=True)


def test_packed_attention_flash_on_cpu_tensors_names_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("torch_pointcloud.layers.transformer._FLASH_ATTN_AVAILABLE", True)
    attn = PackedAttention(32, 2, use_flash_attn=True)
    x, _, cu_seqlens, max_seqlen = _packed_tokens((7, 12), 32)

    with pytest.raises(ValueError, match="use_flash_attn=False"):
        attn(x, cu_seqlens, max_seqlen)


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="host synchronizations are only detected on CUDA")
def test_packed_attention_fallback_does_not_synchronize() -> None:
    torch.manual_seed(0)
    attn = PackedAttention(32, 2, rope=AxialRoPE((3, 3, 2), base=100.0), use_flash_attn=False).cuda()
    x, pos, cu_seqlens, max_seqlen = _packed_tokens((70, 120, 50), 32)
    x, pos, cu_seqlens = x.cuda(), pos.cuda(), cu_seqlens.cuda()

    torch.cuda.set_sync_debug_mode("error")
    try:
        out = attn(x, cu_seqlens, max_seqlen, pos=pos)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert out.shape == x.shape


@pytest.mark.parametrize(
    "norm",
    [
        pytest.param("layer_norm", id="string"),
        pytest.param("LayerNorm", id="class-name"),
        pytest.param("layernorm", id="lowercase"),
        pytest.param("layer-norm", id="hyphen"),
        pytest.param("layer", id="short"),
        pytest.param(nn.LayerNorm, id="class"),
    ],
)
def test_packed_transformer_block_keeps_samples_independent(norm: Any) -> None:
    torch.manual_seed(0)
    block = PackedTransformerBlock(32, 2, norm=norm, use_flash_attn=False).eval()
    x, _, cu_seqlens, max_seqlen = _packed_tokens((10, 20), 32)
    changed = x.clone()
    changed[10:] = changed[10:] * 5 + 3

    out = block(x, cu_seqlens, max_seqlen)
    out_changed = block(changed, cu_seqlens, max_seqlen)

    torch.testing.assert_close(out[:10], out_changed[:10])


@pytest.mark.parametrize(
    "norm",
    [
        pytest.param("layer_norm", id="string"),
        pytest.param("LayerNorm", id="class-name"),
        pytest.param(nn.LayerNorm, id="class"),
    ],
)
def test_transformer_block_keeps_samples_independent(norm: Any) -> None:
    torch.manual_seed(0)
    block = TransformerBlock(32, 2, norm=norm).eval()
    x = torch.randn(2, 10, 32)
    changed = x.clone()
    changed[1] = changed[1] * 5 + 3

    torch.testing.assert_close(block(x)[0], block(changed)[0])


def test_transformer_block_layer_norm_string_matches_class() -> None:
    torch.manual_seed(0)
    block = TransformerBlock(32, 2, norm=nn.LayerNorm).eval()
    block_string = TransformerBlock(32, 2, norm="layer_norm").eval()
    block_string.load_state_dict(block.state_dict())
    x = torch.randn(2, 10, 32)

    torch.testing.assert_close(block_string(x), block(x), atol=1e-6, rtol=1e-5)
