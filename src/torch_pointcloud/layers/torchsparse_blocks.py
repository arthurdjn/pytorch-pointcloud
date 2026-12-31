"""torchsparse convolutions: their settings, a conv + norm + act block and a residual block over `SparseTensor`s."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Union

import torch.nn as nn

from torch_pointcloud.layers.act import create_act
from torch_pointcloud.layers.dropouts import DropPath
from torch_pointcloud.layers.norms import create_norm
from torch_pointcloud.utils.imports import _TORCHSPARSE_GITHUB_URL, optional_import

if TYPE_CHECKING:
    import torchsparse.nn as spnn
    from torchsparse.tensor import SparseTensor

spnn, _ = optional_import("torchsparse.nn", url=_TORCHSPARSE_GITHUB_URL)


class TorchSparseConvConfig(SimpleNamespace):
    """Settings of a `torchsparse` convolution, for its `config` argument.

    All settings but the two arguments keep the defaults of `torchsparse`, and each is an attribute that can be changed. A
    convolution with a config ignores `set_conv_mode` and `set_global_conv_config`. Unlike the config class of
    `torchsparse`, an instance can be copied and pickled, and so can the model that holds it.

    Args:
        kmap_mode: How the neighbors are found. `"hashmap"` finds all of them, in a window centered on the voxel.
            `"hashmap_on_the_fly"`, the default of `torchsparse`, starts the window of a strided convolution at the voxel,
            and loses the negative coordinates, the far border of the grid and most scans of a large batch.
        downsample_mode: Which voxels a strided convolution returns. `"minkowski"` returns one per occupied cell of the
            coarser grid. `"spconv"`, the default of `torchsparse`, only does so when the kernel size equals the stride.

    Example:
        ```python
        import torch
        import torchsparse.nn as spnn
        from torchsparse import SparseTensor
        from torch_pointcloud.layers import TorchSparseConvConfig

        conv = spnn.Conv3d(8, 16, kernel_size=2, stride=2, config=TorchSparseConvConfig()).cuda()
        coords = torch.cat([torch.zeros(500, 1), torch.randint(0, 32, (500, 3))], dim=1).int().unique(dim=0).cuda()
        x = SparseTensor(torch.randn(len(coords), 8).cuda(), coords)
        conv(x).F.shape  # (V, 16)
        ```
    """

    def __init__(self, kmap_mode: str = "hashmap", downsample_mode: str = "minkowski") -> None:
        super().__init__(**spnn.functional.conv_config.get_default_conv_config())
        self.kmap_mode = kmap_mode
        self.downsample_mode = downsample_mode

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


class TorchSparseConvBlock(nn.Module):
    """Sparse 3D convolution followed by normalization and activation.

    Set `transposed=True` for an upsampling (inverse) convolution.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        transposed: bool = False,
        act: Union[str, Callable, None] = "relu",
        act_kwargs: Optional[Dict[str, Any]] = None,
        norm: Union[str, Callable, None] = "batch_norm",
        norm_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        act_kwargs = act_kwargs or {}
        norm_kwargs = norm_kwargs or {}

        self.conv = spnn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            stride=stride,
            transposed=transposed,
            config=TorchSparseConvConfig(),
        )
        self.norm = create_norm(norm, out_channels, **norm_kwargs) or nn.Identity()
        self.act = create_act(act, **act_kwargs) or nn.Identity()

    def forward(self, x: "SparseTensor") -> "SparseTensor":
        x = self.conv(x)
        x.F = self.act(self.norm(x.F))
        return x


class TorchSparseResidualBlock(nn.Module):
    """Residual block of two sparse 3D convolutions.

    A pointwise convolution projects the skip connection when the channel count or stride changes.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        drop_path: float = 0.0,
        act: Union[str, Callable, None] = "relu",
        act_kwargs: Optional[Dict[str, Any]] = None,
        norm: Union[str, Callable, None] = "batch_norm",
        norm_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        act_kwargs = act_kwargs or {}
        norm_kwargs = norm_kwargs or {}

        config = TorchSparseConvConfig()
        self.conv1 = spnn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            stride=stride,
            config=config,
        )
        self.norm1 = create_norm(norm, out_channels, **norm_kwargs) or nn.Identity()
        self.conv2 = spnn.Conv3d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            stride=1,
            config=config,
        )
        self.norm2 = create_norm(norm, out_channels, **norm_kwargs) or nn.Identity()

        self.conv_skip: Optional[nn.Module] = None
        self.norm_skip: Optional[nn.Module] = None
        if in_channels != out_channels or stride != 1:
            self.conv_skip = spnn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=1,
                dilation=1,
                stride=stride,
                config=config,
            )
            self.norm_skip = create_norm(norm, out_channels, **norm_kwargs) or nn.Identity()

        self.act = create_act(act, **act_kwargs) or nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else None

    def forward(self, x: "SparseTensor") -> "SparseTensor":
        x_skip = x
        x = self.conv1(x)
        x.F = self.act(self.norm1(x.F))
        x = self.conv2(x)
        x.F = self.norm2(x.F)

        if self.conv_skip is not None:
            x_skip = self.conv_skip(x_skip)
        if self.norm_skip is not None:
            x_skip.F = self.norm_skip(x_skip.F)
        if self.drop_path is not None:
            x.F = self.drop_path(x.F)

        x.F = self.act(x.F + x_skip.F)
        return x
