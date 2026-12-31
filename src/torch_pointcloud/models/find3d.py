"""Find3D open-vocabulary part segmentation model.

{{ paper("2411.13550") }}
"""

from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, Union, overload

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import MLP

import torch_pointcloud.transforms as T
from torch_pointcloud.models._base import OpenVocabularySegmentationModel
from torch_pointcloud.models._registry import WeightsDict, register_model
from torch_pointcloud.models.point_transformer_v3 import (
    PointTransformerV3Decoder,
    PointTransformerV3Encoder,
    SerializedFeaturesDict,
    segmentation_checkpoint_filter_fn,
)
from torch_pointcloud.ops.serialization import SerializationOrder
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.types import OptTensor


class Find3DOpenVocabularySegmentation(OpenVocabularySegmentationModel):
    r"""Find3D open-vocabulary part segmentation model, a Point Transformer V3 trained to embed every point of an
    object in the text space of SigLIP, from :arxiv: [Find Any Part in 3D](https://arxiv.org/abs/2411.13550)
    by Ziqi Ma, Yisong Yue, Georgia Gkioxari.

    A `PointTransformerV3Encoder` and `PointTransformerV3Decoder` give per-point features, and an MLP projects them
    onto the embedding space of a text encoder. `forward` returns unit vectors, so their product with unit text
    embeddings is the cosine similarity that labels a point with the part query it matches best, such as
    `"leg of a chair"`, for any part of any object; with `num_classes` a linear classifier replaces the projection and
    `forward` returns plain logits. The released weights were trained on Objaverse objects labelled by a 2D data engine
    and read color and normal per point. Each registered checkpoint names its text encoder, the revision of that
    encoder and its prompt template in `weights["text_model"]`, `weights["text_revision"]` and
    `weights["prompt_template"]`.

    Note:
        The released weights read an object of about unit size: center it on its mean and scale its largest half-extent
        to 0.75, as the authors do. The registered transform does not rescale, so a cloud in millimetres gives wrong
        parts.

    Note:
        Run the model on a GPU: the sparse convolutions of the positional encoding use the default algorithm of
        `spconv`, which is CUDA-only, and the registered configurations use flash attention.

    Args:
        in_channels: Number of input feature channels.
        embed_dim: Width of the text space the embeddings live in; unused once `num_classes` is given.
        num_classes: Number of output classes of a linear classifier replacing the projection; `0` drops the head,
            and `None` keeps the projection.
        head_channels: Hidden widths of the MLP projecting the decoder features onto the text space.
        head_act: Activation between the layers of the projection MLP.
        serialization_orders: Serialization orders of the attention.
        shuffle_serialization_orders: Whether to shuffle the serialization orders at training time.
        strides: Strides of the downsampling between encoder stages.
        encoder_depths: Number of blocks per encoder stage.
        encoder_channels: Feature width per encoder stage.
        encoder_num_heads: Attention heads per encoder stage.
        encoder_patch_size: Patch size per encoder stage.
        decoder_depths: Number of blocks per decoder stage, deepest first.
        decoder_channels: Feature width per decoder stage, deepest first.
        decoder_num_heads: Attention heads per decoder stage, deepest first.
        decoder_patch_size: Patch size per decoder stage, deepest first.
        mlp_ratio: Ratio of the hidden width of the block MLPs to their input width.
        qkv_bias: Whether the QKV projection has a bias.
        qk_scale: Scale of the QK product, `None` for $d^{-1/2}$.
        attn_drop: Dropout rate of the attention weights.
        proj_drop: Dropout rate of the attention output projection.
        drop_path: Stochastic depth rate.
        use_flash_attn: Whether to use flash attention.
        upcast_attn: Whether to compute the attention in float32.
        upcast_softmax: Whether to compute the softmax in float32.
        act: Activation of the backbone.
        act_kwargs: Keyword arguments for the activation of the backbone.
        norm: Normalization of the stem, pooling and unpooling layers of the backbone.
        norm_kwargs: Keyword arguments for that normalization.

    Shape:
        - `x`: $(N, C_\text{in})$, `pos_grid`: $(N, 3)$ integer voxel coordinates, `batch`: $(N,)$.
        - Output: $(N, \text{embed\_dim})$, every row of unit length; $(N, \text{num\_classes})$ logits when
          `num_classes` is given, $(N, \text{num\_features})$ features when it is `0`.

    Example:
        ```python
        import torch
        from torch_pointcloud.models import Find3DOpenVocabularySegmentation

        model = Find3DOpenVocabularySegmentation(in_channels=6, embed_dim=768).cuda()
        x = torch.randn(1024, 6).cuda()
        pos_grid = torch.randint(0, 256, (1024, 3)).cuda()
        batch = torch.zeros(1024, dtype=torch.long).cuda()
        embeddings = model(x, pos_grid, batch)  # (1024, 768)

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
        head_channels: Sequence[int] = (),
        head_act: Union[str, Callable, None] = "relu",
        serialization_orders: Sequence[SerializationOrder] = ("hilbert", "hilbert-trans"),
        shuffle_serialization_orders: bool = True,
        strides: Sequence[int] = (2, 2, 2, 2),
        encoder_depths: Sequence[int] = (2, 2, 2, 6, 2),
        encoder_channels: Sequence[int] = (32, 64, 128, 256, 512),
        encoder_num_heads: Sequence[int] = (2, 4, 8, 16, 32),
        encoder_patch_size: Sequence[int] = (48, 48, 48, 48, 48),
        decoder_depths: Sequence[int] = (2, 2, 2, 2),
        decoder_channels: Sequence[int] = (256, 128, 64, 64),
        decoder_num_heads: Sequence[int] = (16, 8, 4, 4),
        decoder_patch_size: Sequence[int] = (48, 48, 48, 48),
        mlp_ratio: float = 4,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        drop_path: float = 0.3,
        use_flash_attn: bool = True,
        upcast_attn: bool = False,
        upcast_softmax: bool = False,
        act: Union[str, Callable] = "gelu",
        act_kwargs: Optional[Dict[str, Any]] = None,
        norm: Union[str, Callable] = "batch_norm",
        norm_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(in_channels=in_channels, embed_dim=embed_dim, num_classes=num_classes)
        self.head_channels = tuple(head_channels)
        self.head_act = head_act
        self.serialization_orders = serialization_orders
        self.shuffle_serialization_orders = shuffle_serialization_orders
        self.strides = strides
        self.encoder_depths = encoder_depths
        self.encoder_channels = encoder_channels
        self.encoder_num_heads = encoder_num_heads
        self.encoder_patch_size = encoder_patch_size
        self.decoder_depths = decoder_depths
        self.decoder_channels = decoder_channels
        self.decoder_num_heads = decoder_num_heads
        self.decoder_patch_size = decoder_patch_size
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.qk_scale = qk_scale
        self.attn_drop = attn_drop
        self.proj_drop = proj_drop
        self.drop_path = drop_path
        self.use_flash_attn = use_flash_attn
        self.upcast_attn = upcast_attn
        self.upcast_softmax = upcast_softmax
        self.act = act
        self.act_kwargs = act_kwargs
        self.norm = norm
        self.norm_kwargs = norm_kwargs

        self.encoder = self.configure_encoder()
        self.decoder = self.configure_decoder()
        self.head = self.configure_head()

    def configure_encoder(self) -> PointTransformerV3Encoder:
        """Build the `PointTransformerV3Encoder` backbone."""
        return PointTransformerV3Encoder(
            in_channels=self.in_channels,
            serialization_orders=self.serialization_orders,
            shuffle_serialization_orders=self.shuffle_serialization_orders,
            strides=self.strides,
            encoder_depths=self.encoder_depths,
            encoder_channels=self.encoder_channels,
            encoder_num_heads=self.encoder_num_heads,
            encoder_patch_size=self.encoder_patch_size,
            act=self.act,
            norm=self.norm,
            act_kwargs=self.act_kwargs,
            norm_kwargs=self.norm_kwargs,
            mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias,
            qk_scale=self.qk_scale,
            attn_drop=self.attn_drop,
            proj_drop=self.proj_drop,
            drop_path=self.drop_path,
            use_flash_attn=self.use_flash_attn,
            upcast_attn=self.upcast_attn,
            upcast_softmax=self.upcast_softmax,
            pooling="serialized",
            stem_type="sparse_conv",
        )

    def configure_decoder(self) -> PointTransformerV3Decoder:
        """Build the `PointTransformerV3Decoder` upsampling the coarsest features back through the encoder skips."""
        return PointTransformerV3Decoder(
            encoder_channels=self.encoder_channels,
            decoder_depths=self.decoder_depths,
            decoder_channels=self.decoder_channels,
            decoder_num_heads=self.decoder_num_heads,
            decoder_patch_size=self.decoder_patch_size,
            norm=self.norm,
            act=self.act,
            mlp_ratio=self.mlp_ratio,
            qkv_bias=self.qkv_bias,
            qk_scale=self.qk_scale,
            attn_drop=self.attn_drop,
            proj_drop=self.proj_drop,
            drop_path=self.drop_path,
            use_flash_attn=self.use_flash_attn,
            upcast_attn=self.upcast_attn,
            upcast_softmax=self.upcast_softmax,
            act_kwargs=self.act_kwargs,
            norm_kwargs=self.norm_kwargs,
            pooling="serialized",
        )

    @property
    def num_features(self) -> int:
        r"""Channel count $C$ of the per-point decoder features entering the head."""
        return self.decoder.out_channels

    def configure_head(self) -> nn.Module:
        if self.num_classes is None:
            return MLP([self.num_features, *self.head_channels, self.embed_dim], act=self.head_act, norm=None)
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
    ) -> Tuple[Tensor, Tensor, Tensor, List[SerializedFeaturesDict]]: ...

    @overload
    def forward_features(
        self,
        x: OptTensor,
        pos_grid: Tensor,
        batch: Tensor,
        return_intermediates: Literal[False] = False,
    ) -> Tuple[Tensor, Tensor, Tensor]: ...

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

    def forward_decoder(
        self,
        x: Tensor,
        intermediates: List[SerializedFeaturesDict],
    ) -> Tuple[Tensor, Tensor, Tensor]:
        return self.decoder(x, intermediates)

    def forward_head(self, x: Tensor, pre_logits: bool = False) -> Tensor:
        if pre_logits:
            return x

        out = self.head(x)
        return F.normalize(out, dim=1) if self.num_classes is None else out

    def forward(self, x: OptTensor, pos_grid: Tensor, batch: Tensor) -> Tensor:
        r"""Embed every point of a packed batch of objects into the text space.

        Args:
            x: Per-point features $(N, \text{in\_channels})$, or `None` to feed the grid coordinates of a model
                built with `in_channels=3`.
            pos_grid: Integer grid coordinates $(N, 3)$, one row per occupied voxel.
            batch: Batch index $(N,)$.

        Returns:
            Unit-length per-point embeddings $(N, \text{embed\_dim})$, or per-point logits
            $(N, \text{num\_classes})$ when `num_classes` is given.
        """
        x, _, _, intermediates = self.forward_features(x, pos_grid, batch, return_intermediates=True)
        x, _, _ = self.forward_decoder(x, intermediates)
        return self.forward_head(x)


def checkpoint_filter_fn(state_dict: Dict[str, Any], model: nn.Module) -> Dict[str, Any]:
    """Rename the keys of the released Find3D file to the `Find3DOpenVocabularySegmentation` ones, as the
    `pretrained_filter_fn` of a `WeightsDict`.

    The Point Transformer V3 of the file (`extractor.`) maps as in
    `point_transformer_v3.segmentation_checkpoint_filter_fn`, its four projection layers `fc1` to `fc4` become
    `head.lins.0` to `head.lins.3`, and the logit scale of the training loss (`ln_logit_scale`) is dropped: `forward`
    returns unit embeddings.

    Args:
        state_dict: State dict keyed as in the released checkpoint file.
        model: `Find3DOpenVocabularySegmentation` the state dict is loaded into.

    Returns:
        The state dict keyed as `model` expects.
    """
    renamed: Dict[str, Any] = {}
    for key, value in state_dict.items():
        if key == "ln_logit_scale":
            continue
        if key.startswith("extractor."):
            key = "backbone." + key.removeprefix("extractor.")
        elif key.startswith("fc"):
            layer, param = key.removeprefix("fc").split(".")
            key = f"head.lins.{int(layer) - 1}.{param}"
        renamed[key] = value
    return segmentation_checkpoint_filter_fn(renamed, model)


@register_model(
    "find3d.objaverse.ziqi-ma",
    task="open-vocabulary-segmentation",
    input_keys=("x", "pos_grid", "batch"),
    weights=WeightsDict(
        url="hf://ziqima/find3d-checkpt0/resolve/ecc7fee6f5cc8a8cc71a3433fdc07e4067b86516/model.safetensors",
        pretrained_filter_fn=checkpoint_filter_fn,
        dataset="objaverse",
        metrics={"mIoU": 29.92, "shapenetpart-v2/mIoU": 42.66},
        text_model="google/siglip-base-patch16-224",
        text_revision="7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
        prompt_template="{} of a {}",
        author="ziqi-ma",
        license="MIT",
    ),
    # Objects come Y-up, as Objaverse and ShapeNet store them; the model reads them Z-up, with the normals as stored.
    transform=T.Compose(
        [
            T.Rotate(keys=DataKeys.POS, angle=90.0, axis=0),
            T.Rotate(keys=DataKeys.POS, angle=180.0, axis=2),
            T.Shift(keys=DataKeys.POS, method="bbox", axes=[0, 1]),
            T.Shift(keys=DataKeys.POS, method="min", axes=[2]),
            T.Normalize(keys=DataKeys.COLOR, mean=[127.5, 127.5, 127.5], std=[127.5, 127.5, 127.5]),
            T.Cat(keys=[DataKeys.COLOR, DataKeys.NORMAL], dst_key=DataKeys.X, dim=1),
            T.CopyItems(
                keys=[DataKeys.POS, DataKeys.SEGMENT],
                dst_keys=[DataKeys.ORIGIN_POS, DataKeys.ORIGIN_SEGMENT],
                allow_missing_keys=True,
            ),
            T.Voxelize(
                pos_key=DataKeys.POS,
                pos_reduce="first",
                dst_pos_grid_key=DataKeys.POS_GRID,
                keys=[DataKeys.X, DataKeys.SEGMENT, DataKeys.COLOR, DataKeys.NORMAL],
                reduce="first",
                size=0.02,
                method="fnv",
                allow_missing_keys=True,
                dst_inverse_key=DataKeys.INVERSE,
            ),
        ]
    ),
    hparams=dict(
        in_channels=6,
        embed_dim=768,
        head_channels=(64, 64, 64),
        head_act="relu",
        serialization_orders=("z", "z-trans", "hilbert", "hilbert-trans"),
        shuffle_serialization_orders=True,
        strides=(2, 2, 2, 2),
        encoder_depths=(2, 2, 2, 6, 2),
        encoder_channels=(32, 64, 128, 256, 512),
        encoder_num_heads=(2, 4, 8, 16, 32),
        encoder_patch_size=(1024, 1024, 1024, 1024, 1024),
        decoder_depths=(2, 2, 2, 2),
        decoder_channels=(256, 128, 64, 64),
        decoder_num_heads=(16, 8, 4, 4),
        decoder_patch_size=(1024, 1024, 1024, 1024),
        mlp_ratio=4,
        drop_path=0.3,
        use_flash_attn=True,
        norm="batch_norm",
        norm_kwargs={"eps": 1e-3, "momentum": 0.01},
    ),
)
def find3d_objaverse(**hparams: Any) -> Find3DOpenVocabularySegmentation:
    return Find3DOpenVocabularySegmentation(**hparams)
