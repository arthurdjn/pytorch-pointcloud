"""RegionPLC open-vocabulary segmentation model.

{{ paper("2304.00962") }}
"""

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union, overload

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import MLP

import torch_pointcloud.transforms as T
from torch_pointcloud.models._base import OpenVocabularySegmentationModel
from torch_pointcloud.models._registry import WeightsDict, register_model
from torch_pointcloud.models.spformer_unet import SPFormerUNetDecoder, SPFormerUNetEncoder
from torch_pointcloud.utils.conversion import ensure_tuple, ensure_tuple_size
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.types import FeaturesDict, OptTensor

if TYPE_CHECKING:
    from spconv.pytorch import SparseConvTensor


class RegionPLCOpenVocabularySegmentation(OpenVocabularySegmentationModel):
    r"""RegionPLC open-vocabulary segmentation model, a sparse residual U-Net aligned with the text space of CLIP
    through region-level captions, from :arxiv: [RegionPLC: Regional Point-Language Contrastive Learning for
    Open-World 3D Scene Understanding](https://arxiv.org/abs/2304.00962) by Jihan Yang, Runyu Ding, Weipeng Deng,
    Zhe Wang, Xiaojuan Qi.

    Voxelized points run through the SoftGroup-style U-Net of `SPFormerUNetEncoder` and `SPFormerUNetDecoder`, and
    an MLP adapter projects the full-resolution features onto the embedding space of a text encoder. `forward`
    returns unit vectors, so their product with unit text embeddings is the cosine similarity that labels a voxel
    with the nearest prompt, for any vocabulary; with `num_classes` a linear classifier replaces the projection and
    `forward` returns plain logits. The released annotation-free weights read color and centered position per voxel.
    Each registered checkpoint names its text encoder, the revision of that encoder and its prompt template in
    `weights["text_model"]`, `weights["text_revision"]` and `weights["prompt_template"]`.

    Note:
        Run the model on a GPU: the sparse convolutions use the default algorithm of `spconv`, which is CUDA-only.

    Args:
        in_channels: Number of input feature channels. `x=None` feeds the grid coordinates, which needs
            `in_channels=3`.
        embed_dim: Width of the text space the embeddings live in; unused once `num_classes` is given.
        num_classes: Number of output classes of a linear classifier replacing the projection; `0` drops the head,
            and `None` keeps the projection.
        channels: Per-level channel widths of the U-Net, deepest level last.
        depths: Number of residual blocks per level; an `int` is broadcast to every level.
        head_channels: Hidden widths of the MLP adapter projecting the decoder features onto the text space.
        stem_kernel_size: Kernel size of the submanifold stem convolution.
        spatial_padding: Padding (in voxels) added to the inferred spatial shape.
        act: Activation of the U-Net and the adapter.
        act_kwargs: Keyword arguments for the activation.
        norm: Normalization of the U-Net and the adapter.
        norm_kwargs: Keyword arguments for the normalization (e.g. `eps`, `momentum`).

    Shape:
        - `x`: $(N, C_\text{in})$, `pos_grid`: $(N, 3)$ integer voxel coordinates, `batch`: $(N,)$.
        - Output: $(N, \text{embed\_dim})$, every row of unit length; $(N, \text{num\_classes})$ logits when
          `num_classes` is given, $(N, \text{num\_features})$ features when it is `0`.

    Example:
        ```python
        import torch
        from torch_pointcloud.models import RegionPLCOpenVocabularySegmentation

        model = RegionPLCOpenVocabularySegmentation(in_channels=6, embed_dim=512).cuda()
        x = torch.randn(1024, 6).cuda()
        pos_grid = torch.randint(0, 256, (1024, 3)).cuda()
        batch = torch.zeros(1024, dtype=torch.long).cuda()
        embeddings = model(x, pos_grid, batch)  # (1024, 512)

        # Fixed classes: a new linear classifier on the same features
        model.reset_classifier(13)
        logits = model.cuda()(x, pos_grid, batch)  # (1024, 13)
        ```
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        *,
        num_classes: Optional[int] = None,
        channels: Sequence[int] = (32, 64, 96, 128, 160),
        depths: Union[int, Sequence[int]] = 2,
        head_channels: Sequence[int] = (),
        stem_kernel_size: int = 3,
        spatial_padding: int = 96,
        act: Union[str, Callable, None] = "relu",
        act_kwargs: Optional[Dict[str, Any]] = None,
        norm: Union[str, Callable, None] = "batch_norm",
        norm_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(in_channels=in_channels, embed_dim=embed_dim, num_classes=num_classes)
        self.channels = ensure_tuple(channels)
        self.depths = ensure_tuple_size(depths, size=len(self.channels), extra_msg="`depths` must match `channels`.")
        self.head_channels = tuple(head_channels)
        self.stem_kernel_size = stem_kernel_size
        self.spatial_padding = spatial_padding
        self.act = act
        self.act_kwargs = act_kwargs
        self.norm = norm
        self.norm_kwargs = norm_kwargs

        self.encoder = self.configure_encoder()
        self.decoder = self.configure_decoder()
        self.head = self.configure_head()

    def configure_encoder(self) -> SPFormerUNetEncoder:
        """Build the sparse encoder producing the bottleneck features and the per-level skips."""
        return SPFormerUNetEncoder(
            self.in_channels,
            self.channels,
            self.depths,
            stem_kernel_size=self.stem_kernel_size,
            spatial_padding=self.spatial_padding,
            act=self.act,
            act_kwargs=self.act_kwargs,
            norm=self.norm,
            norm_kwargs=self.norm_kwargs,
        )

    def configure_decoder(self) -> SPFormerUNetDecoder:
        """Build the sparse decoder upsampling the bottleneck back to full resolution."""
        return SPFormerUNetDecoder(
            self.channels,
            self.depths,
            act=self.act,
            act_kwargs=self.act_kwargs,
            norm=self.norm,
            norm_kwargs=self.norm_kwargs,
        )

    @property
    def num_features(self) -> int:
        r"""Channel count $C$ of the full-resolution decoder features entering the head."""
        return self.channels[0]

    def configure_head(self) -> nn.Module:
        if self.num_classes is None:
            return MLP(
                [self.num_features, *self.head_channels, self.embed_dim],
                act=self.act,
                act_kwargs=self.act_kwargs,
                norm=self.norm,
                norm_kwargs=self.norm_kwargs,
            )
        if self.num_classes == 0:
            return nn.Identity()
        return nn.Linear(self.num_features, self.num_classes)

    def reset_classifier(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.head = self.configure_head()

    @overload
    def forward_features(
        self,
        x: OptTensor,
        pos_grid: Tensor,
        batch: Tensor,
        return_intermediates: Literal[True],
    ) -> Tuple["SparseConvTensor", List[FeaturesDict]]: ...

    @overload
    def forward_features(
        self,
        x: OptTensor,
        pos_grid: Tensor,
        batch: Tensor,
        return_intermediates: Literal[False] = False,
    ) -> "SparseConvTensor": ...

    def forward_features(
        self,
        x: OptTensor,
        pos_grid: Tensor,
        batch: Tensor,
        return_intermediates: bool = False,
    ) -> Any:
        if return_intermediates:
            return self.encoder(x, pos_grid, batch, return_intermediates=True)
        return self.encoder(x, pos_grid, batch)

    def forward_decoder(self, x: "SparseConvTensor", skips: List[FeaturesDict]) -> "SparseConvTensor":
        return self.decoder(x, skips)

    def forward_head(self, x: "SparseConvTensor", pre_logits: bool = False) -> Tensor:
        if pre_logits:
            return x.features

        out = self.head(x.features)
        return F.normalize(out, dim=1) if self.num_classes is None else out

    def forward(self, x: OptTensor, pos_grid: Tensor, batch: Tensor) -> Tensor:
        r"""Embed every voxel of a packed batch of scenes into the text space.

        Args:
            x: Per-voxel features $(N, \text{in\_channels})$, or `None` to feed the grid coordinates of a model
                built with `in_channels=3`.
            pos_grid: Integer grid coordinates $(N, 3)$, one row per occupied voxel.
            batch: Batch index $(N,)$.

        Returns:
            Unit-length per-voxel embeddings $(N, \text{embed\_dim})$, or per-voxel logits
            $(N, \text{num\_classes})$ when `num_classes` is given.
        """
        sparse_x, skips = self.forward_features(x, pos_grid, batch, return_intermediates=True)
        sparse_x = self.forward_decoder(sparse_x, skips)
        return self.forward_head(sparse_x)


def _scannet_transforms() -> T.Compose:
    r"""The inference pipeline of the ScanNet RegionPLC checkpoints: color in $[-1, 1]$ and the position centered on
    the scene mean as features, averaged over 2 cm voxels.

    Returns:
        The `T.Compose` pipeline, which also runs on scenes without labels.
    """
    return T.Compose(
        [
            T.Relabel(keys=DataKeys.SEGMENT, labels=range(1, 21), default=-1, allow_missing_keys=True),
            T.Normalize(keys=DataKeys.COLOR, mean=[127.5, 127.5, 127.5], std=[127.5, 127.5, 127.5]),
            T.CopyItems(keys=DataKeys.POS, dst_keys="pos_centered"),
            T.Shift(keys="pos_centered", method="centroid"),
            T.Cat(keys=[DataKeys.COLOR, "pos_centered"], dst_key=DataKeys.X, dim=1),
            T.CopyItems(
                keys=[DataKeys.POS, DataKeys.SEGMENT],
                dst_keys=[DataKeys.ORIGIN_POS, DataKeys.ORIGIN_SEGMENT],
                allow_missing_keys=True,
            ),
            T.Voxelize(
                pos_key=DataKeys.POS,
                pos_reduce="first",
                dst_pos_grid_key=DataKeys.POS_GRID,
                keys=[
                    DataKeys.X,
                    DataKeys.SEGMENT,
                    DataKeys.COLOR,
                    DataKeys.NORMAL,
                    DataKeys.INSTANCE,
                    "pos_centered",
                ],
                reduce=["mean", "first", "first", "first", "first", "first"],
                size=0.02,
                origin="min",
                allow_missing_keys=True,
                dst_inverse_key=DataKeys.INVERSE,
            ),
        ]
    )


@register_model(
    "regionplc-sparseunet16.scannet20.cvmi-lab",
    task="open-vocabulary-segmentation",
    input_keys=("x", "pos_grid", "batch"),
    weights=WeightsDict(
        url="hf://torch-pointcloud/regionplc-sparseunet16.scannet20.cvmi-lab/resolve/5a9263d991299b918d5a7b671055d2785886d74c/model.safetensors",
        dataset="scannet17",
        metrics={"mIoU": 57.03, "mAcc": 75.66, "OA": 76.26},
        text_model="openai/clip-vit-base-patch16",
        text_revision="57c216476eefef5ab752ec549e440a49ae4ae5f3",
        prompt_template="{}",
        author="cvmi-lab",
        license="Apache-2.0",
    ),
    transform=_scannet_transforms(),
    hparams=dict(
        in_channels=6,
        embed_dim=512,
        channels=(16, 32, 48, 64, 80, 96, 112),
        depths=2,
        head_channels=(80,),
        stem_kernel_size=3,
        norm_kwargs={"eps": 1e-4, "momentum": 0.1},
    ),
)
def regionplc_sparseunet16_scannet20(**hparams: Any) -> RegionPLCOpenVocabularySegmentation:
    model = RegionPLCOpenVocabularySegmentation(**hparams)
    if model.num_classes is None:
        # The released projection ends with its norm and activation.
        model.head = MLP(
            [model.num_features, *model.head_channels, model.embed_dim],
            act=model.act,
            act_kwargs=model.act_kwargs,
            norm=model.norm,
            norm_kwargs=model.norm_kwargs,
            plain_last=False,
        )
    return model


@register_model(
    "regionplc-sparseunet32.scannet20.cvmi-lab",
    task="open-vocabulary-segmentation",
    input_keys=("x", "pos_grid", "batch"),
    weights=WeightsDict(
        url="hf://torch-pointcloud/regionplc-sparseunet32.scannet20.cvmi-lab/resolve/1fec34c63dcd4035db684139dcf5b4b6765a4c42/model.safetensors",
        dataset="scannet17",
        metrics={"mIoU": 59.65, "mAcc": 77.55, "OA": 78.36},
        text_model="openai/clip-vit-base-patch16",
        text_revision="57c216476eefef5ab752ec549e440a49ae4ae5f3",
        prompt_template="{}",
        author="cvmi-lab",
        license="Apache-2.0",
    ),
    transform=_scannet_transforms(),
    hparams=dict(
        in_channels=6,
        embed_dim=512,
        channels=(32, 64, 96, 128, 160, 192, 224),
        depths=2,
        head_channels=(128,),
        stem_kernel_size=3,
        norm_kwargs={"eps": 1e-4, "momentum": 0.1},
    ),
)
def regionplc_sparseunet32_scannet20(**hparams: Any) -> RegionPLCOpenVocabularySegmentation:
    model = RegionPLCOpenVocabularySegmentation(**hparams)
    if model.num_classes is None:
        # The released projection ends with its norm and activation.
        model.head = MLP(
            [model.num_features, *model.head_channels, model.embed_dim],
            act=model.act,
            act_kwargs=model.act_kwargs,
            norm=model.norm,
            norm_kwargs=model.norm_kwargs,
            plain_last=False,
        )
    return model


@register_model(
    "regionplc-sparseunet16-openscene.scannet20.cvmi-lab",
    task="open-vocabulary-segmentation",
    input_keys=("x", "pos_grid", "batch"),
    weights=WeightsDict(
        url="hf://torch-pointcloud/regionplc-sparseunet16-openscene.scannet20.cvmi-lab/resolve/e76a3108da425f14150732028ba94c81c4a37979/model.safetensors",
        dataset="scannet17",
        metrics={"mIoU": 60.37, "mAcc": 74.67, "OA": 79.93},
        text_model="openai/clip-vit-base-patch32",
        text_revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        prompt_template="a {} in a scene",
        author="cvmi-lab",
        license="Apache-2.0",
    ),
    transform=_scannet_transforms(),
    hparams=dict(
        in_channels=6,
        embed_dim=512,
        channels=(16, 32, 48, 64, 80, 96, 112),
        depths=2,
        head_channels=(80,),
        stem_kernel_size=3,
        norm_kwargs={"eps": 1e-4, "momentum": 0.1},
    ),
)
def regionplc_sparseunet16_openscene_scannet20(**hparams: Any) -> RegionPLCOpenVocabularySegmentation:
    return RegionPLCOpenVocabularySegmentation(**hparams)


@register_model(
    "regionplc-sparseunet32-openscene.scannet20.cvmi-lab",
    task="open-vocabulary-segmentation",
    input_keys=("x", "pos_grid", "batch"),
    weights=WeightsDict(
        url="hf://torch-pointcloud/regionplc-sparseunet32-openscene.scannet20.cvmi-lab/resolve/99a340fb52e2c29f26bb9172ed1a5d90de3a3926/model.safetensors",
        dataset="scannet17",
        metrics={"mIoU": 63.64, "mAcc": 80.21, "OA": 80.02},
        text_model="openai/clip-vit-base-patch32",
        text_revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        prompt_template="a {} in a scene",
        author="cvmi-lab",
        license="Apache-2.0",
    ),
    transform=_scannet_transforms(),
    hparams=dict(
        in_channels=6,
        embed_dim=512,
        channels=(32, 64, 96, 128, 160, 192, 224),
        depths=2,
        head_channels=(128,),
        stem_kernel_size=3,
        norm_kwargs={"eps": 1e-4, "momentum": 0.1},
    ),
)
def regionplc_sparseunet32_openscene_scannet20(**hparams: Any) -> RegionPLCOpenVocabularySegmentation:
    return RegionPLCOpenVocabularySegmentation(**hparams)
