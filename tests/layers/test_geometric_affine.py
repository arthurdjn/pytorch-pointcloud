from typing import Any, Callable, Dict, Literal

import pytest
import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import MLP

from torch_pointcloud.layers.geometric_affine import GeometricAffineConv
from torch_pointcloud.layers.point_transformer_conv import PointTransformerConv
from torch_pointcloud.layers.pointconv_blocks import PointConv, PointConvDensity
from torch_pointcloud.layers.pointnet2_blocks import PointNet2Conv
from torch_pointcloud.layers.pointnext_blocks import PointNeXtConv
from torch_pointcloud.ops.cluster import knn, knn_graph
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _PYG_LIB_AVAILABLE

pytestmark = pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)


@pytest.fixture
def data() -> Dict[str, Tensor]:
    torch.manual_seed(42)
    x = torch.randn(1_000, 3)
    pos = torch.randn(1_000, 3)
    batch = torch.cat([torch.zeros(250), torch.ones(750)]).long()
    edge_index = knn_graph(pos, k=16, batch=batch)
    return dict(x=x, pos=pos, batch=batch, edge_index=edge_index)


@pytest.mark.parametrize("use_pos", [True, False])
@pytest.mark.parametrize("normalize", ["center", "anchor"])
def test_geometric_affine_conv_basic(
    data: Dict[str, Tensor],
    use_pos: bool,
    normalize: Literal["center", "anchor"],
) -> None:
    """Test basic GeometricAffineConv functionality."""
    spatial_dim = 3 if use_pos else 0
    local_nn = MLP([2 * 3 + spatial_dim, 32])
    conv = GeometricAffineConv(
        local_nn=local_nn,
        channels=3,
        spatial_dim=spatial_dim,
        use_pos=use_pos,
        normalize=normalize,
    )

    output = conv(data["x"], data["pos"], data["batch"], data["edge_index"])
    assert output.shape == (len(data["pos"]), 32)
    assert output.dtype == data["x"].dtype


@pytest.mark.parametrize("std_mode, independent", [("graph", True), ("batch", False)])
def test_geometric_affine_conv_std_mode(data: Dict[str, Tensor], std_mode: str, independent: bool) -> None:
    conv = GeometricAffineConv(
        local_nn=MLP([2 * 3 + 3, 32], norm=None),
        channels=3,
        normalize="anchor",
        std_mode=std_mode,  # type: ignore[arg-type]
    )
    first = data["batch"] == 0
    first_edges = first[data["edge_index"][0]] & first[data["edge_index"][1]]

    joint = conv(data["x"], data["pos"], data["batch"], data["edge_index"])
    alone = conv(data["x"][first], data["pos"][first], data["batch"][first], data["edge_index"][:, first_edges])
    assert torch.allclose(joint[first], alone, atol=1e-5) == independent


def test_geometric_affine_conv_with_self_loops(data: Dict[str, Tensor]) -> None:
    """Test GeometricAffineConv with self loops."""
    local_nn = MLP([2 * 3 + 3, 32])
    conv = GeometricAffineConv(
        local_nn=local_nn,
        channels=3,
        spatial_dim=3,
        use_pos=True,
        normalize="center",
        add_self_loops=True,
    )

    output = conv(data["x"], data["pos"], data["batch"], data["edge_index"])
    assert output.shape == (len(data["pos"]), 32)


def test_geometric_affine_conv_pair_tensor(data: Dict[str, Tensor]) -> None:
    """Test GeometricAffineConv with pair tensor inputs (different source and destination)."""
    local_nn = MLP([2 * 3 + 3, 32])
    conv = GeometricAffineConv(
        local_nn=local_nn,
        channels=3,
        spatial_dim=3,
        use_pos=True,
        normalize="center",
    )

    num_dst = len(data["pos"]) // 2
    pos_dst = data["pos"][:num_dst]
    x_dst = data["x"][:num_dst]
    batch_dst = data["batch"][:num_dst]

    row, col = knn(x=data["pos"], y=pos_dst, k=8, batch_x=data["batch"], batch_y=batch_dst)
    edge_index = torch.stack([col, row], dim=0)

    output = conv(
        x=(data["x"], x_dst),
        pos=(data["pos"], pos_dst),
        batch=(data["batch"], batch_dst),
        edge_index=edge_index,
    )

    assert output.shape == (num_dst, 32)


def test_geometric_affine_conv_reset_parameters() -> None:
    """Test GeometricAffineConv reset_parameters."""
    conv = GeometricAffineConv(
        local_nn=nn.Identity(),
        channels=3,
        spatial_dim=3,
        use_pos=True,
        normalize="center",
    )

    conv.alpha.data.fill_(2.0)
    conv.beta.data.fill_(1.0)

    conv.reset_parameters()

    torch.testing.assert_close(conv.alpha, torch.ones_like(conv.alpha))
    torch.testing.assert_close(conv.beta, torch.zeros_like(conv.beta))


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA not available")
def test_geometric_affine_conv_cuda(data: Dict[str, Tensor]) -> None:
    """Test GeometricAffineConv on CUDA."""
    local_nn = MLP([2 * 3 + 3, 32])
    conv = GeometricAffineConv(
        local_nn=local_nn,
        channels=3,
        spatial_dim=3,
        use_pos=True,
        normalize="center",
    )

    conv = conv.to("cuda")
    data = {k: v.to("cuda") for k, v in data.items()}

    output = conv(data["x"], data["pos"], data["batch"], data["edge_index"])
    assert output.shape == (len(data["pos"]), 32)
    assert output.dtype == data["x"].dtype


def test_geometric_affine_add_self_loops_plain_pos() -> None:
    torch.manual_seed(0)
    conv = GeometricAffineConv(
        local_nn=nn.Identity(),
        channels=4,
        spatial_dim=3,
        add_self_loops=True,
    )
    x = torch.randn(6, 4)
    pos = torch.randn(6, 3)
    batch = torch.zeros(6, dtype=torch.long)
    ring = torch.stack([(torch.arange(6) + 1) % 6, torch.arange(6)])

    out_auto = conv(x, pos, batch, ring)

    # A plain `pos` tensor must yield one self-loop per point, not per coordinate.
    conv.add_self_loops = False
    loops = torch.arange(6).repeat(2, 1)
    out_manual = conv(x, pos, batch, torch.cat([ring, loops], dim=1))
    assert torch.allclose(out_auto, out_manual, atol=1e-6)


@pytest.mark.parametrize(
    "make_conv",
    [
        pytest.param(lambda loops: PointNet2Conv(MLP([7, 8]), add_self_loops=loops), id="pointnet2"),
        pytest.param(lambda loops: PointNeXtConv(MLP([7, 8]), add_self_loops=loops), id="pointnext"),
        pytest.param(lambda loops: PointConv(MLP([7, 8]), MLP([3, 2]), add_self_loops=loops), id="pointconv"),
        pytest.param(
            lambda loops: PointConvDensity(MLP([7, 8]), MLP([3, 2]), MLP([1, 1]), add_self_loops=loops),
            id="pointconv-density",
        ),
        pytest.param(lambda loops: GeometricAffineConv(MLP([11, 8]), 4, add_self_loops=loops), id="geometric-affine"),
        pytest.param(lambda loops: PointTransformerConv(4, 8, add_self_loops=loops), id="point-transformer"),
    ],
)
def test_conv_adds_no_self_loop_from_points_to_centers(make_conv: Callable[[bool], nn.Module]) -> None:
    """On a graph from points to centers, point `i` and center `i` are unrelated, here in two distant clouds."""
    torch.manual_seed(0)
    x, pos, batch = torch.randn(80, 4), torch.rand(80, 3), torch.arange(2).repeat_interleave(40)
    pos[batch == 1] += 50.0
    centers = torch.arange(0, 80, 4)
    row, col = knn(pos, pos[centers], 8, batch, batch[centers])
    inputs: Dict[str, Any] = dict(x=(x, x[centers]), pos=(pos, pos[centers]), edge_index=torch.stack([col, row]))

    outputs = []
    for add_self_loops in (False, True):
        torch.manual_seed(0)
        conv = make_conv(add_self_loops).eval()
        if isinstance(conv, GeometricAffineConv):
            inputs["batch"] = (batch, batch[centers])
        if isinstance(conv, PointConvDensity):
            inputs["density"] = (torch.ones(80, 1), torch.ones(20, 1))
        outputs.append(conv(**inputs))
    assert torch.equal(outputs[0], outputs[1])
