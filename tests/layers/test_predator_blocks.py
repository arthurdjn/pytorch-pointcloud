import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from torch_pointcloud.layers.predator_blocks import CrossAttentionBlock, EdgeConvBlock
from torch_pointcloud.utils.imports import _PYG_LIB_AVAILABLE


def _dense_edge_conv(x: Tensor, neighbors: Tensor, weight: Tensor) -> Tensor:
    center = x.unsqueeze(1).expand(-1, neighbors.size(1), -1)
    edges = torch.cat([center, x[neighbors] - center], dim=2) @ weight.T  # (N, k, C)
    edges = F.instance_norm(edges.permute(2, 0, 1).unsqueeze(0))  # (1, C, N, k)
    return F.leaky_relu(edges, negative_slope=0.2).amax(dim=3).squeeze(0).T


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_edge_conv_block_matches_dense_edge_convolutions() -> None:
    torch.manual_seed(0)
    block = EdgeConvBlock(8, k=4).eval()
    x, pos = torch.randn(30, 8), torch.rand(30, 3)
    neighbors = torch.cdist(pos, pos).topk(5, dim=1, largest=False).indices[:, 1:]
    with torch.no_grad():
        out = block(x, pos)
        x1 = _dense_edge_conv(x, neighbors, block.lin1.weight)
        x2 = _dense_edge_conv(x1, neighbors, block.lin2.weight)
        fused = torch.cat([x, x1, x2], dim=1) @ block.lin3.weight.T
        expected = F.leaky_relu(F.instance_norm(fused.T.unsqueeze(0)).squeeze(0).T, negative_slope=0.2)
    assert out.shape == (30, 8)
    assert torch.allclose(out, expected, atol=1e-5)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_edge_conv_block_uses_every_other_point_of_a_small_cloud() -> None:
    torch.manual_seed(0)
    block = EdgeConvBlock(8, k=10).eval()
    fewer_neighbors = EdgeConvBlock(8, k=2).eval()
    fewer_neighbors.load_state_dict(block.state_dict())
    x, pos = torch.randn(3, 8), torch.rand(3, 3)
    with torch.no_grad():
        out = block(x, pos)
        expected = fewer_neighbors(x, pos)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, expected, atol=1e-6)


@pytest.mark.parametrize("num_points", [0, 1])
def test_edge_conv_block_rejects_a_cloud_without_edges(num_points: int) -> None:
    with pytest.raises(ValueError, match="at least two points"):
        EdgeConvBlock(8, k=4)(torch.randn(num_points, 8), torch.rand(num_points, 3))


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
def test_edge_conv_block_backward_reaches_every_layer() -> None:
    block = EdgeConvBlock(8, k=4)
    out = block(torch.randn(20, 8), torch.rand(20, 3))
    out.sum().backward()
    for linear in (block.lin1, block.lin2, block.lin3):
        assert linear.weight.grad is not None and linear.weight.grad.abs().sum() > 0


def test_cross_attention_block_ignores_the_order_of_the_other_cloud() -> None:
    torch.manual_seed(0)
    block = CrossAttentionBlock(8, num_heads=2).eval()
    x, memory = torch.randn(12, 8), torch.randn(9, 8)
    with torch.no_grad():
        out = block(x, memory)
        shuffled = block(x, memory[torch.randperm(9)])
    assert out.shape == (12, 8)
    assert torch.allclose(out, shuffled, atol=1e-5)


def test_cross_attention_block_follows_the_points_of_its_cloud() -> None:
    torch.manual_seed(0)
    block = CrossAttentionBlock(8, num_heads=2).eval()
    x, memory = torch.randn(12, 8), torch.randn(9, 8)
    order = torch.randperm(12)
    with torch.no_grad():
        out = block(x, memory)
        permuted = block(x[order], memory)
    assert torch.allclose(out[order], permuted, atol=1e-5)
    assert not torch.allclose(out, block(x, torch.randn(9, 8)), atol=1e-3)
