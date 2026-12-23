import pytest
import torch
import torch.nn.functional as F

from torch_pointcloud.layers import GeometricAttention, GeometricStructureEmbedding


def test_geometric_structure_embedding_is_rigid_invariant() -> None:
    torch.manual_seed(0)
    embedding = GeometricStructureEmbedding(16, sigma_d=0.2, sigma_a=15.0, angle_k=3)
    points = torch.rand(1, 20, 3)
    angle = torch.tensor(0.7)
    rotation = torch.tensor(
        [[torch.cos(angle), -torch.sin(angle), 0.0], [torch.sin(angle), torch.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    for shift in (torch.tensor([0.1, -0.2, 0.3]), torch.tensor([500.0, -200.0, 0.0])):
        assert torch.allclose(embedding(points), embedding(points @ rotation.T + shift), atol=1e-2)
    assert embedding(points).shape == (1, 20, 20, 16)


@pytest.mark.parametrize(
    "num_points",
    [
        pytest.param(1, id="single-superpoint"),
        pytest.param(2, id="one-angle-neighbor"),
    ],
)
def test_geometric_structure_embedding_of_small_sets(num_points: int) -> None:
    """Fewer superpoints than `angle_k + 1` measure the angles against all the others; a single one has none."""
    embedding = GeometricStructureEmbedding(16, sigma_d=0.2, sigma_a=15.0, angle_k=3)
    points = torch.rand(1, num_points, 3)
    out = embedding(points)
    assert out.shape == (1, num_points, num_points, 16)
    assert torch.isfinite(out).all()
    if num_points == 1:
        assert torch.equal(out, embedding.proj_d(embedding.index_embedding(torch.zeros(1, 1, 1, 1))))


def test_geometric_attention_matches_scaled_dot_product_attention() -> None:
    torch.manual_seed(0)
    attention = GeometricAttention(16, 4)
    query, key = torch.randn(2, 5, 16), torch.randn(2, 7, 16)
    q = attention.proj_q(query).view(2, 5, 4, 4).transpose(1, 2)
    k = attention.proj_k(key).view(2, 7, 4, 4).transpose(1, 2)
    v = attention.proj_v(key).view(2, 7, 4, 4).transpose(1, 2)
    expected = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(2, 5, 16)
    assert torch.allclose(attention(query, key, key), expected, atol=1e-6)


def test_geometric_attention_adds_the_positional_term_to_the_logits() -> None:
    torch.manual_seed(0)
    attention = GeometricAttention(16, 4, relative_pos=True)
    assert attention.proj_p is not None
    query, key, pos_embed = torch.randn(2, 5, 16), torch.randn(2, 7, 16), torch.randn(2, 5, 7, 16)
    q = attention.proj_q(query).view(2, 5, 4, 4).transpose(1, 2)
    k = attention.proj_k(key).view(2, 7, 4, 4).transpose(1, 2)
    v = attention.proj_v(key).view(2, 7, 4, 4).transpose(1, 2)
    p = attention.proj_p(pos_embed).view(2, 5, 7, 4, 4).permute(0, 3, 1, 2, 4)  # (B, H, N, M, C / H)
    logits = (q @ k.transpose(2, 3) + (q.unsqueeze(3) * p).sum(dim=4)) / 2.0
    expected = (logits.softmax(dim=3) @ v).transpose(1, 2).reshape(2, 5, 16)
    assert torch.allclose(attention(query, key, key, pos_embed=pos_embed), expected, atol=1e-6)


def test_geometric_attention_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="multiple of `num_heads`"):
        GeometricAttention(10, 4)
    tokens = torch.randn(1, 3, 16)
    with pytest.raises(ValueError, match="pos_embed"):
        GeometricAttention(16, 4, relative_pos=True)(tokens, tokens, tokens)
