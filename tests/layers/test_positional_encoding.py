import math

import pytest
import torch

from torch_pointcloud.layers.positional_encoding import PositionEmbeddingFourier, PositionEmbeddingSine


def test_position_embedding_sine_interleaves_sine_and_cosine_per_axis() -> None:
    embed = PositionEmbeddingSine(8, spatial_dim=2, temperature=100.0)

    out = embed(torch.tensor([[0.5, -1.0]]))

    angles = torch.tensor([0.5, 0.5, 0.05, 0.05, -1.0, -1.0, -0.1, -0.1])
    expected = torch.where(torch.arange(8) % 2 == 0, angles.sin(), angles.cos())
    assert torch.allclose(out[0], expected, atol=1e-6)


@pytest.mark.parametrize(
    "embed_dim,padding",
    [
        pytest.param(384, 0, id="multiple"),
        pytest.param(20, 2, id="padded"),
    ],
)
def test_position_embedding_sine_zero_pads_the_leftover_channels(embed_dim: int, padding: int) -> None:
    embed = PositionEmbeddingSine(embed_dim)
    out = embed(torch.randn(2, 5, 3))

    assert out.shape == (2, 5, embed_dim)
    assert embed.padding == padding
    if padding:
        assert torch.all(out[..., -padding:] == 0)


def test_position_embedding_sine_scale_multiplies_the_coordinates() -> None:
    pos = torch.randn(4, 3)

    scaled = PositionEmbeddingSine(12, scale=2 * math.pi)(pos)

    assert torch.allclose(scaled, PositionEmbeddingSine(12)(pos * 2 * math.pi), atol=1e-6)


@pytest.mark.parametrize(
    "dtype", [pytest.param(torch.float16, id="float16"), pytest.param(torch.bfloat16, id="bfloat16")]
)
def test_position_embedding_sine_keeps_the_dtype_of_the_coordinates(dtype: torch.dtype) -> None:
    pos = torch.randn(4, 3)

    out = PositionEmbeddingSine(12)(pos.to(dtype))

    assert out.dtype == dtype
    assert torch.allclose(out.float(), PositionEmbeddingSine(12)(pos.to(dtype).float()), atol=1e-2)


def test_position_embedding_sine_rejects_too_few_channels_per_axis() -> None:
    with pytest.raises(ValueError, match="embed_dim"):
        PositionEmbeddingSine(3, spatial_dim=384)


def test_position_embedding_sine_rejects_coordinates_of_another_dimension() -> None:
    embed = PositionEmbeddingSine(12, spatial_dim=3)

    with pytest.raises(ValueError, match="3 coordinates"):
        embed(torch.randn(4, 2))


def test_position_embedding_fourier_projects_the_normalized_coordinates() -> None:
    torch.manual_seed(0)
    embed = PositionEmbeddingFourier(8, spatial_dim=2)
    pos = torch.tensor([[1.0, 3.0], [2.0, 5.0]])

    out = embed(pos, (torch.tensor([0.0, 1.0]), torch.tensor([4.0, 9.0])))

    proj = (torch.tensor([[0.25, 0.25], [0.5, 0.5]]) * 2 * math.pi) @ embed.gauss_b
    assert out.shape == (2, 8)
    torch.testing.assert_close(out, torch.cat([proj.sin(), proj.cos()], dim=1))


def test_position_embedding_fourier_takes_ranges_broadcastable_to_the_positions() -> None:
    """Per-row range corners (a packed batch) give each row the embedding of its own scene."""
    torch.manual_seed(0)
    embed = PositionEmbeddingFourier(16)
    scenes = [torch.rand(5, 3), torch.rand(7, 3) * 4]
    ranges = [(scene.min(dim=0).values, scene.max(dim=0).values) for scene in scenes]

    packed = embed(
        torch.cat(scenes),
        (
            torch.cat([lo.expand(len(scene), 3) for scene, (lo, _) in zip(scenes, ranges)]),
            torch.cat([hi.expand(len(scene), 3) for scene, (_, hi) in zip(scenes, ranges)]),
        ),
    )
    batched = embed(
        torch.stack([scenes[0], scenes[1][:5]]), tuple(torch.stack(corner)[:, None] for corner in zip(*ranges))
    )

    torch.testing.assert_close(packed, torch.cat([embed(scene, corners) for scene, corners in zip(scenes, ranges)]))
    torch.testing.assert_close(batched[1], embed(scenes[1][:5], ranges[1]))


def test_position_embedding_fourier_is_finite_on_a_range_flat_along_an_axis() -> None:
    embed = PositionEmbeddingFourier(8)
    pos = torch.tensor([[0.0, 0.0, 1.0], [1.0, 2.0, 1.0]])

    out = embed(pos, (pos.min(dim=0).values, pos.max(dim=0).values))

    assert torch.isfinite(out).all()


def test_position_embedding_fourier_rejects_an_odd_dimension() -> None:
    with pytest.raises(ValueError, match="even"):
        PositionEmbeddingFourier(7)


def test_position_embedding_fourier_rejects_coordinates_of_another_dimension() -> None:
    embed = PositionEmbeddingFourier(8, spatial_dim=3)

    with pytest.raises(ValueError, match="3 coordinates"):
        embed(torch.randn(4, 2), (torch.zeros(2), torch.ones(2)))
