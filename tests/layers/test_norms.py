from typing import Any, Tuple

import pytest
import torch
import torch.nn as nn
from torch_geometric.nn import MLP
from torch_geometric.nn.norm import BatchNorm as GraphBatchNorm
from torch_geometric.nn.norm import InstanceNorm as GraphInstanceNorm
from torch_geometric.nn.norm import LayerNorm as GraphLayerNorm

from torch_pointcloud.layers.norms import GroupNorm, InstanceNorm, create_norm, is_graph_layer_norm
from torch_pointcloud.layers.pdnorm import PDNorm


def test_none_returns_none() -> None:
    assert create_norm(None, 8) is None


def test_none_or_identity_idiom() -> None:
    norm = create_norm(None, 8) or nn.Identity()
    assert isinstance(norm, nn.Identity)


@pytest.mark.parametrize(
    "norm,expected",
    [
        pytest.param("batch_norm", GraphBatchNorm, id="batch_norm"),
        pytest.param("layer_norm", GraphLayerNorm, id="layer_norm"),
    ],
)
def test_dim1_defers_to_graph_resolver(norm: str, expected: type) -> None:
    assert type(create_norm(norm, 8)) is expected


@pytest.mark.parametrize(
    "norm",
    [
        pytest.param("layer_norm", id="string"),
        pytest.param("LayerNorm", id="class-name"),
        pytest.param(GraphLayerNorm, id="graph-class"),
    ],
)
@pytest.mark.parametrize("shape", [pytest.param((10, 8), id="packed"), pytest.param((2, 5, 8), id="dense")])
def test_layer_norm_normalizes_every_point_alone(norm: Any, shape: Tuple[int, ...]) -> None:
    torch.manual_seed(0)
    layer = create_norm(norm, 8)
    assert type(layer) is GraphLayerNorm
    x = torch.randn(shape) * 3 + 1
    torch.testing.assert_close(layer(x), nn.LayerNorm(8)(x))


def test_layer_norm_takes_the_graph_mode() -> None:
    torch.manual_seed(0)
    norm = create_norm("layer_norm", 8, mode="graph")
    assert norm is not None
    x, batch = torch.randn(10, 8), torch.arange(2).repeat_interleave(5)
    torch.testing.assert_close(norm(x, batch), GraphLayerNorm(8)(x, batch))


@pytest.mark.parametrize(
    "norm,dim,expected",
    [
        pytest.param("batch_norm", 2, nn.BatchNorm2d, id="batch_norm-2d"),
        pytest.param("batch_norm", 3, nn.BatchNorm3d, id="batch_norm-3d"),
        pytest.param("bn", 2, nn.BatchNorm2d, id="bn-alias-2d"),
        pytest.param("instance_norm", 2, nn.InstanceNorm2d, id="instance_norm-2d"),
        pytest.param("instance_norm", 3, nn.InstanceNorm3d, id="instance_norm-3d"),
    ],
)
def test_dim_aware_dispatch(norm: str, dim: int, expected: type) -> None:
    assert type(create_norm(norm, 8, dim=dim)) is expected


def test_dim2_batch_norm_forward_shape() -> None:
    norm = create_norm("batch_norm", 8, dim=2)
    assert norm is not None
    x = torch.randn(2, 8, 4, 4)
    assert norm(x).shape == x.shape


def test_group_norm_forwards_kwargs() -> None:
    norm = create_norm("group_norm", 8, dim=2, num_groups=2)
    assert isinstance(norm, nn.GroupNorm)
    assert norm.num_groups == 2
    assert norm.num_channels == 8


def test_module_class_is_instantiated() -> None:
    norm = create_norm(nn.BatchNorm1d, 8)
    assert isinstance(norm, nn.BatchNorm1d)
    assert norm.num_features == 8


def test_module_instance_returned_unchanged() -> None:
    instance = nn.LayerNorm(8)
    assert create_norm(instance, 8) is instance


def test_unknown_string_raises_for_spatial_dim() -> None:
    with pytest.raises(ValueError, match="Unknown norm string"):
        create_norm("graph_norm", 8, dim=2)


@pytest.mark.parametrize(
    "norm,dim",
    [
        pytest.param("layer_norm", 2, id="layer_norm-2d"),
        pytest.param("layer_norm", 3, id="layer_norm-3d"),
        pytest.param("LayerNorm", 2, id="class-name-2d"),
        pytest.param("ln", 3, id="ln-alias-3d"),
    ],
)
def test_layer_norm_raises_for_spatial_dim(norm: str, dim: int) -> None:
    with pytest.raises(ValueError, match="is not supported for dim"):
        create_norm(norm, 8, dim=dim)


def test_conditions_wrap_in_pdnorm() -> None:
    norm = create_norm("batch_norm", 8, conditions=["scannet", "s3dis"])
    assert isinstance(norm, PDNorm)


def test_group_norm_matches_torch_group_norm_on_one_cloud() -> None:
    torch.manual_seed(0)
    norm, reference = GroupNorm(4, 16), nn.GroupNorm(4, 16)
    nn.init.normal_(reference.weight)
    nn.init.normal_(reference.bias)
    norm.load_state_dict(reference.state_dict())
    x = torch.randn(50, 16) * 3 + 1
    expected = reference(x.t().unsqueeze(0)).squeeze(0).t()
    assert torch.allclose(norm(x), expected, atol=1e-5)
    assert torch.allclose(norm(x, torch.zeros(50, dtype=torch.long)), expected, atol=1e-5)


def test_group_norm_is_per_batch_element() -> None:
    torch.manual_seed(0)
    norm = GroupNorm(2, 8)
    a, b = torch.randn(30, 8), torch.randn(20, 8) * 5 + 2
    batch = torch.cat([torch.zeros(30), torch.ones(20)]).long()
    out = norm(torch.cat([a, b]), batch)
    assert torch.allclose(out[:30], norm(a), atol=1e-5)
    assert torch.allclose(out[30:], norm(b), atol=1e-5)
    assert torch.equal(norm(torch.cat([a, b]), batch, batch_size=2), out)


def test_group_norm_without_affine_is_the_pyg_instance_norm() -> None:
    torch.manual_seed(0)
    x, batch = torch.randn(50, 8) * 3 + 1, torch.arange(2).repeat_interleave(25)
    norm = GroupNorm(8, 8, affine=False)
    assert not list(norm.parameters())
    assert torch.allclose(norm(x, batch), GraphInstanceNorm(8)(x, batch), atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu"),
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")),
    ],
)
@pytest.mark.parametrize(
    "norm",
    [
        pytest.param(GroupNorm(4, 16), id="group_norm"),
        pytest.param(InstanceNorm(16, affine=True), id="instance_norm"),
    ],
)
def test_norm_keeps_its_statistics_in_half_precision(norm: nn.Module, device: str, dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    norm = norm.to(device)
    x = (torch.randn(20000, 16, device=device) + 0.5).to(dtype)
    batch = torch.arange(2, device=device).repeat_interleave(10000)
    out = norm(x, batch)
    assert out.dtype == dtype
    assert torch.allclose(out.float(), norm(x.float(), batch), atol=0.02)


def test_instance_norm_is_the_pyg_instance_norm_in_float32() -> None:
    torch.manual_seed(0)
    norm, reference = create_norm("instance_norm", 8), GraphInstanceNorm(8)
    x, batch = torch.randn(50, 8), torch.arange(5).repeat_interleave(10)
    assert isinstance(norm, InstanceNorm)
    assert torch.equal(norm(x, batch), reference(x, batch))
    assert torch.equal(norm(x), reference(x))


def test_group_norm_rejects_indivisible_channels() -> None:
    with pytest.raises(ValueError, match="divisible"):
        GroupNorm(3, 8)


def test_group_norm_empty_input() -> None:
    norm = GroupNorm(2, 8)
    out = norm(torch.zeros(0, 8), torch.zeros(0, dtype=torch.long))
    assert out.shape == (0, 8)


def test_create_norm_resolves_group_norm_for_packed_features() -> None:
    norm = create_norm("group_norm", 16, num_groups=4)
    assert isinstance(norm, GroupNorm) and norm.num_groups == 4
    assert isinstance(create_norm("group_norm", 16, dim=2, num_groups=4), nn.GroupNorm)


def test_group_norm_in_pyg_mlp_is_per_batch_element() -> None:
    torch.manual_seed(0)
    mlp = MLP([4, 8], norm=GroupNorm(2, 8), plain_last=False)
    a, b = torch.randn(30, 4), torch.randn(20, 4) * 5 + 2
    batch = torch.cat([torch.zeros(30), torch.ones(20)]).long()
    out = mlp(torch.cat([a, b]), batch, batch_size=2)
    assert torch.allclose(out[:30], mlp(a), atol=1e-5)
    assert torch.allclose(out[30:], mlp(b), atol=1e-5)


@pytest.mark.parametrize(
    "norm, expected",
    [
        pytest.param("layer_norm", True, id="string"),
        pytest.param("LayerNorm", True, id="class-name"),
        pytest.param("layernorm", True, id="lowercase"),
        pytest.param("layer-norm", True, id="hyphen"),
        pytest.param("layer", True, id="short"),
        pytest.param("batch_norm", False, id="batch-norm"),
        pytest.param(GraphLayerNorm, True, id="graph-class"),
        pytest.param(GraphLayerNorm(8), True, id="graph-instance"),
        pytest.param(nn.LayerNorm, False, id="torch-class"),
        pytest.param(nn.LayerNorm(8), False, id="torch-instance"),
        pytest.param(GraphBatchNorm, False, id="other-graph-class"),
        pytest.param(None, False, id="none"),
    ],
)
def test_is_graph_layer_norm_matches_what_create_norm_builds(norm: Any, expected: bool) -> None:
    assert is_graph_layer_norm(norm) is expected
    assert isinstance(create_norm(norm, 8), GraphLayerNorm) is expected
