import copy
import pickle

import pytest
import torch

from torch_pointcloud.layers.torchsparse_blocks import (
    TorchSparseConvBlock,
    TorchSparseConvConfig,
    TorchSparseResidualBlock,
)
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _TORCHSPARSE_AVAILABLE

pytestmark = pytest.mark.skipif(
    not (_TORCHSPARSE_AVAILABLE and _CUDA_AVAILABLE),
    reason="torchsparse and CUDA are required",
)


def _sparse_tensor() -> "torchsparse.SparseTensor":  # type: ignore[name-defined]  # noqa: F821
    from torchsparse import SparseTensor

    torch.manual_seed(0)
    coords = torch.randint(0, 16, (256, 3), dtype=torch.int32)
    coords = torch.cat([torch.zeros(256, 1, dtype=torch.int32), coords], dim=1)
    coords = torch.unique(coords, dim=0)
    feats = torch.randn(coords.shape[0], 8)
    return SparseTensor(feats=feats.cuda(), coords=coords.cuda())


def test_torchsparse_conv_block_forward() -> None:
    block = TorchSparseConvBlock(8, 16, kernel_size=3).cuda()
    out = block(_sparse_tensor())
    assert out.F.shape[1] == 16


def test_torchsparse_residual_block_projects_skip() -> None:
    x = _sparse_tensor()
    block = TorchSparseResidualBlock(8, 16, kernel_size=3).cuda()
    assert block.conv_skip is not None
    out = block(x)
    assert out.F.shape == (x.F.shape[0], 16)

    same = TorchSparseResidualBlock(8, 8, kernel_size=3).cuda()
    assert same.conv_skip is None
    assert same(x).F.shape == x.F.shape


def test_torchsparse_residual_block_drop_path_drops_the_residual_branch() -> None:
    x = _sparse_tensor()
    features = x.F.clone()
    block = TorchSparseResidualBlock(8, 8, kernel_size=3, drop_path=1.0).cuda().train()

    out = block(x)

    assert torch.equal(out.F, features.relu())
    assert torch.equal(x.F, features)


def test_torchsparse_conv_block_matches_single_scans_on_a_batch_of_large_scans() -> None:
    from torchsparse import SparseTensor

    torch.manual_seed(0)
    block = TorchSparseConvBlock(8, 16, kernel_size=2, stride=2, norm=None).cuda()
    pos = torch.randint(0, 2048, (16, 512, 3), dtype=torch.int32)
    x = torch.randn(16, 512, 8).cuda()
    batch = torch.arange(16, dtype=torch.int32).view(16, 1, 1).expand(-1, 512, -1)
    coords = torch.cat([batch, pos], dim=2).cuda()

    out = block(SparseTensor(feats=x.flatten(0, 1), coords=coords.flatten(0, 1)))

    for i in range(16):
        single_coords = torch.cat([torch.zeros_like(coords[i, :, :1]), coords[i, :, 1:]], dim=1)
        single = block(SparseTensor(feats=x[i], coords=single_coords))
        torch.testing.assert_close(out.F[out.C[:, 0] == i], single.F)


@pytest.mark.parametrize("out_channels", [pytest.param(8, id="same_channels"), pytest.param(16, id="more_channels")])
def test_torchsparse_residual_block_stride_keeps_every_parent_voxel(out_channels: int) -> None:
    x = _sparse_tensor()
    parents = torch.cat([x.C[:, :1], x.C[:, 1:] // 2], dim=1).unique(dim=0)

    out = TorchSparseResidualBlock(8, out_channels, kernel_size=3, stride=2).cuda()(x)

    assert out.F.shape == (len(parents), out_channels)
    assert torch.equal(out.C, parents)


def test_torchsparse_conv_config_can_be_copied_and_pickled() -> None:
    config = TorchSparseConvConfig()
    config.kmap_mode = "hashmap_on_the_fly"

    assert copy.deepcopy(config) == config
    assert pickle.loads(pickle.dumps(config)) == config


def test_torchsparse_residual_block_can_be_copied_and_pickled() -> None:
    x = _sparse_tensor()
    block = TorchSparseResidualBlock(8, 16, kernel_size=3).cuda().eval()
    expected = block(x).F

    assert torch.equal(copy.deepcopy(block)(x).F, expected)
    assert torch.equal(pickle.loads(pickle.dumps(block))(x).F, expected)
