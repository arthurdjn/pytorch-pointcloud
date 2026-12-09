import pytest
import torch

from torch_pointcloud.layers import SourceRefinementLayer


def _layer() -> SourceRefinementLayer:
    torch.manual_seed(0)
    return SourceRefinementLayer(16, num_heads=2).eval()


def test_source_refinement_layer_scenes_of_different_sizes_are_independent() -> None:
    layer = _layer()
    sources = [torch.randn(7, 16), torch.randn(3, 16)]
    pos = [torch.randn(7, 16), torch.randn(3, 16)]
    queries = torch.randn(2, 5, 16)

    with torch.no_grad():
        together = layer(sources, pos, queries)
        alone = layer(sources[1:], pos[1:], queries[1:])

    assert [source.shape for source in together] == [(7, 16), (3, 16)]
    torch.testing.assert_close(together[1], alone[0])


def test_source_refinement_layer_rejects_a_scene_without_sources() -> None:
    layer = _layer()
    with pytest.raises(ValueError, match="shorter"):
        layer([torch.randn(7, 16)], [torch.randn(7, 16)], torch.randn(2, 5, 16))


def test_source_refinement_layer_matches_the_two_attention_residuals() -> None:
    layer = _layer()
    source, pos, queries = torch.randn(6, 16), torch.randn(6, 16), torch.randn(1, 4, 16)

    with torch.no_grad():
        out = layer([source], [pos], queries)[0]
        target = (source + pos)[None]
        attended = layer.norm0(layer.cross_attn(target, queries, queries)[0][0] + source)
        target = (attended + pos)[None]
        expected = layer.norm1(layer.self_attn(target, target, attended[None])[0][0] + attended)

    torch.testing.assert_close(out, expected)


def test_source_refinement_layer_reads_the_positions_and_the_queries() -> None:
    layer = _layer()
    source, pos, queries = torch.randn(6, 16), torch.randn(6, 16), torch.randn(1, 4, 16)

    with torch.no_grad():
        out = layer([source], [pos], queries)[0]
        moved = layer([source], [pos + 1.0], queries)[0]
        requeried = layer([source], [pos], queries + 1.0)[0]

    assert not torch.allclose(out, moved)
    assert not torch.allclose(out, requeried)
