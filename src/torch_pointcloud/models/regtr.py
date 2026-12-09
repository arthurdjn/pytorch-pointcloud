"""RegTR point cloud registration model.

{{ paper("2203.14517") }}
"""

import math
from typing import Any, Sequence, Tuple, TypedDict

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import MLP
from torch_geometric.utils import to_dense_batch

from torch_pointcloud.layers.positional_encoding import PositionEmbeddingSine
from torch_pointcloud.ops.registration import weighted_procrustes
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.types import FeaturesDict, OptTensor, Registration3D

from ._base import RegistrationModel
from ._registry import WeightsDict, register_model
from .predator import PredatorEncoder


class RegTROutput(TypedDict):
    r"""Raw output of `RegTRRegistration.forward`, packed over the $B$ pairs of the batch.

    Attributes:
        src_pos: Source keypoints (the coarsest encoder points), shape $(N, 3)$.
        src_batch: Pair index of every source keypoint, shape $(N,)$.
        src_feats: Source keypoint features after the transformer, shape $(N, C)$.
        src_corr: Predicted position of every source keypoint in the reference frame, shape $(N, 3)$.
        src_overlap: Logit of every source keypoint lying in the overlap, shape $(N,)$.
        ref_pos: Reference keypoints, shape $(M, 3)$.
        ref_batch: Pair index of every reference keypoint, shape $(M,)$.
        ref_feats: Reference keypoint features after the transformer, shape $(M, C)$.
        ref_corr: Predicted position of every reference keypoint in the source frame, shape $(M, 3)$.
        ref_overlap: Overlap logit of every reference keypoint, shape $(M,)$.
    """

    src_pos: Tensor
    src_batch: Tensor
    src_feats: Tensor
    src_corr: Tensor
    src_overlap: Tensor
    ref_pos: Tensor
    ref_batch: Tensor
    ref_feats: Tensor
    ref_corr: Tensor
    ref_overlap: Tensor


class CrossEncoderLayer(nn.Module):
    r"""Pre-norm transformer layer over two token sets: self-attention within each set, cross-attention between
    them, then a feed-forward `MLP`, each a residual update of its normalized input.

    The positional embedding is added to the queries, keys and values of both attentions. The self-attention and
    the cross-attention share their weights between the two sets, and the two cross-attention updates both read the
    sets as they were before it.

    Args:
        embed_dim: Token width $C$.
        num_heads: Number of attention heads.
        mlp_dim: Hidden width of the feed-forward `MLP`.

    Shape:
        - Input: $(B, N, C)$ and $(B, M, C)$ tokens, their positional embeddings of the same shapes and the $(B, N)$
          and $(B, M)$ masks of the padding.
        - Output: $(B, N, C)$ and $(B, M, C)$.
    """

    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.mlp = MLP([embed_dim, mlp_dim, embed_dim], act="relu", norm=None, plain_last=True)

    def attend(self, attention: nn.MultiheadAttention, query: Tensor, memory: Tensor, padding: Tensor) -> Tensor:
        return attention(query, memory, memory, key_padding_mask=padding, need_weights=False)[0]

    def forward(
        self,
        src: Tensor,
        ref: Tensor,
        src_pos: Tensor,
        ref_pos: Tensor,
        src_padding: Tensor,
        ref_padding: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        src_tokens = self.norm1(src) + src_pos
        ref_tokens = self.norm1(ref) + ref_pos
        src = src + self.attend(self.self_attn, src_tokens, src_tokens, src_padding)
        ref = ref + self.attend(self.self_attn, ref_tokens, ref_tokens, ref_padding)

        src_tokens = self.norm2(src) + src_pos
        ref_tokens = self.norm2(ref) + ref_pos
        src = src + self.attend(self.cross_attn, src_tokens, ref_tokens, ref_padding)
        ref = ref + self.attend(self.cross_attn, ref_tokens, src_tokens, src_padding)

        src = src + self.mlp(self.norm3(src))
        ref = ref + self.mlp(self.norm3(ref))
        return src, ref


class CrossEncoder(nn.Module):
    r"""Stack of `CrossEncoderLayer`s followed by a final layer normalization of both sets.

    Args:
        embed_dim: Token width $C$.
        num_heads: Number of attention heads.
        mlp_dim: Hidden width of the feed-forward layers.
        depth: Number of layers.

    Shape:
        - Input: $(B, N, C)$ and $(B, M, C)$ tokens, their positional embeddings and the masks of their padding.
        - Output: $(B, N, C)$ and $(B, M, C)$.
    """

    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int, depth: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([CrossEncoderLayer(embed_dim, num_heads, mlp_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        src: Tensor,
        ref: Tensor,
        src_pos: Tensor,
        ref_pos: Tensor,
        src_padding: Tensor,
        ref_padding: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        for layer in self.layers:
            src, ref = layer(src, ref, src_pos, ref_pos, src_padding, ref_padding)
        return self.norm(src), self.norm(ref)


class RegTRRegistration(RegistrationModel):
    r"""RegTR for pairwise rigid registration, as described in the paper
    :arxiv: [REGTR: End-to-end Point Cloud Correspondences with Transformers](https://arxiv.org/abs/2203.14517)
    by Zi Jian Yew, Gim Hee Lee.

    A `PredatorEncoder`, normalized per cloud, downsamples both clouds to keypoints; their projected features and a
    sinusoidal embedding of their coordinates go through a `CrossEncoder`, after which an `MLP` regresses, for every
    keypoint, its corresponding position in the other cloud, and a linear layer the logit of its lying in the
    overlap. `decode` fits the transform of every pair to the correspondences of both directions by weighted
    Procrustes, weighted by the overlap probabilities. No RANSAC is involved.

    Note:
        The implementation is based on the original paper and the authors' code
        :github: [RegTR](https://github.com/yewzijian/RegTR).

    The arguments in the unit of the coordinates (`voxel_sizes`, `radii`, `kp_sigma`) have no default; the
    registered checkpoints set them, and expect the density of their training data: the 3DMatch weights take
    fragments voxelized at 2.5 cm, as `ThreeDMatch` returns them.

    Args:
        in_channels: Number of input feature channels; the registered checkpoints read a constant feature.
        voxel_sizes: Grid size of each encoder subsampling.
        radii: Neighborhood radius of each encoder stage.
        kp_sigma: Kernel extent of each encoder stage.
        max_num_neighbors: Neighbor limit of each encoder stage.
        stem_channels: Output width of the encoder stem.
        encoder_channels: Output width of each encoder stage.
        depths: Number of non-strided residual blocks of each encoder stage.
        kernel_size: Number of kernel points of every convolution.
        embed_dim: Token width of the transformer.
        num_heads: Number of attention heads.
        mlp_dim: Hidden width of the feed-forward layers.
        depth: Number of transformer layers.
    """

    def __init__(
        self,
        in_channels: int = 1,
        *,
        voxel_sizes: Sequence[float],
        radii: Sequence[float],
        kp_sigma: Sequence[float],
        max_num_neighbors: Sequence[int],
        stem_channels: int = 64,
        encoder_channels: Sequence[int] = (128, 256, 512, 1024),
        depths: Sequence[int] = (1, 2, 2, 2),
        kernel_size: int = 15,
        embed_dim: int = 256,
        num_heads: int = 8,
        mlp_dim: int = 1024,
        depth: int = 6,
    ) -> None:
        super().__init__(in_channels)
        self.voxel_sizes = tuple(voxel_sizes)
        self.radii = tuple(radii)
        self.kp_sigma = tuple(kp_sigma)
        self.max_num_neighbors = tuple(max_num_neighbors)
        self.stem_channels = stem_channels
        self.encoder_channels = tuple(encoder_channels)
        self.depths = tuple(depths)
        self.kernel_size = kernel_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.depth = depth

        self.encoder = self.configure_encoder()
        self.bottleneck = nn.Linear(self.encoder_channels[-1], embed_dim)
        self.pos_embed = PositionEmbeddingSine(embed_dim, spatial_dim=3, scale=2 * math.pi)
        self.transformer = CrossEncoder(embed_dim, num_heads, mlp_dim, depth)
        self.corr_head = MLP([embed_dim, embed_dim, embed_dim, 3], act="relu", norm=None, plain_last=True)
        self.overlap_head = nn.Linear(embed_dim, 1)

    def configure_encoder(self) -> PredatorEncoder:
        """Build the `PredatorEncoder` shared by the two clouds."""
        return PredatorEncoder(
            self.in_channels,
            stem_channels=self.stem_channels,
            encoder_channels=self.encoder_channels,
            depths=self.depths,
            voxel_sizes=self.voxel_sizes,
            radii=self.radii,
            kp_sigma=self.kp_sigma,
            max_num_neighbors=self.max_num_neighbors,
            kernel_size=self.kernel_size,
        )

    @property
    def num_features(self) -> int:
        """Width $C$ of the keypoint features of `forward_features`."""
        return self.encoder_channels[-1]

    def forward_features(
        self,
        x: OptTensor,
        pos: Tensor,
        batch: Tensor,
        ref_x: OptTensor,
        ref_pos: Tensor,
        ref_batch: Tensor,
    ) -> FeaturesDict:
        r"""Run the encoder on the source and reference clouds of the batch.

        Args:
            x: Source features of shape $(N, C)$; `None` uses a constant feature of `in_channels` ones.
            pos: Source coordinates of shape $(N, 3)$.
            batch: Pair index of every source point, shape $(N,)$, sorted.
            ref_x: Reference features of shape $(M, C)$, or `None`.
            ref_pos: Reference coordinates of shape $(M, 3)$.
            ref_batch: Pair index of every reference point, shape $(M,)$, sorted.

        Returns:
            The keypoints of the $2B$ clouds packed together, the sources first ($0 \ldots B-1$) then the
            references ($B \ldots 2B-1$), as a `FeaturesDict` holding `x`, `pos` and that cloud index as `batch`.
        """
        batch_size = int(batch.max()) + 1 if batch.numel() else 0
        if x is None:
            x = pos.new_ones(pos.size(0), self.in_channels)
        if ref_x is None:
            ref_x = ref_pos.new_ones(ref_pos.size(0), self.in_channels)

        cloud = torch.cat([batch, ref_batch + batch_size])
        stages, _ = self.encoder(torch.cat([x, ref_x]), torch.cat([pos, ref_pos]), cloud, cloud)
        return stages[-1]

    def forward_head(self, keypoints: FeaturesDict) -> RegTROutput:
        r"""Condition the keypoint features of every pair on each other and regress their correspondences.

        Args:
            keypoints: Keypoints of the $2B$ packed clouds, from `forward_features`.

        Returns:
            The `RegTROutput` of the batch.
        """
        cloud = keypoints["batch"]
        batch_size = (int(cloud.max()) + 1) // 2
        # The keypoints are sorted by cloud, the sources first.
        num_src = int((cloud < batch_size).sum())
        src_pos, ref_pos = keypoints["pos"][:num_src], keypoints["pos"][num_src:]
        src_batch, ref_batch = cloud[:num_src], cloud[num_src:] - batch_size

        x = self.bottleneck(keypoints["x"])
        embedding = self.pos_embed(keypoints["pos"])
        src, src_mask = to_dense_batch(x[:num_src], src_batch, batch_size=batch_size)
        ref, ref_mask = to_dense_batch(x[num_src:], ref_batch, batch_size=batch_size)
        src_embedding, _ = to_dense_batch(embedding[:num_src], src_batch, batch_size=batch_size)
        ref_embedding, _ = to_dense_batch(embedding[num_src:], ref_batch, batch_size=batch_size)
        src, ref = self.transformer(src, ref, src_embedding, ref_embedding, ~src_mask, ~ref_mask)
        src_feats, ref_feats = src[src_mask], ref[ref_mask]
        return {
            "src_pos": src_pos,
            "src_batch": src_batch,
            "src_feats": src_feats,
            "src_corr": self.corr_head(src_feats),
            "src_overlap": self.overlap_head(src_feats).squeeze(1),
            "ref_pos": ref_pos,
            "ref_batch": ref_batch,
            "ref_feats": ref_feats,
            "ref_corr": self.corr_head(ref_feats),
            "ref_overlap": self.overlap_head(ref_feats).squeeze(1),
        }

    def forward(
        self,
        x: OptTensor,
        pos: Tensor,
        batch: Tensor,
        ref_x: OptTensor,
        ref_pos: Tensor,
        ref_batch: Tensor,
    ) -> RegTROutput:
        r"""Predict the correspondence and overlap of every keypoint of a batch of source / reference pairs.

        Args:
            x: Source features of shape $(N, C)$; `None` uses a constant feature of `in_channels` ones.
            pos: Source coordinates of shape $(N, 3)$.
            batch: Pair index of every source point, shape $(N,)$, sorted.
            ref_x: Reference features of shape $(M, C)$, or `None`.
            ref_pos: Reference coordinates of shape $(M, 3)$.
            ref_batch: Pair index of every reference point, shape $(M,)$, sorted.

        Returns:
            The `RegTROutput` of the batch, decoded into transforms by `decode`.
        """
        return self.forward_head(self.forward_features(x, pos, batch, ref_x, ref_pos, ref_batch))

    @torch.no_grad()
    def decode(self, output: RegTROutput) -> Registration3D:
        r"""Fit the transform of every pair to its keypoint correspondences of both directions.

        Args:
            output: The `forward` output of a batch.

        Returns:
            A `Registration3D` with the `transform` $(B, 4, 4)$ of every pair and the correspondences of both
            directions, the source keypoints then the reference ones, with their overlap probabilities as `scores`.
        """
        src_points = torch.cat([output["src_pos"], output["ref_corr"]])
        ref_points = torch.cat([output["src_corr"], output["ref_pos"]])
        scores = torch.sigmoid(torch.cat([output["src_overlap"], output["ref_overlap"]]))
        batch = torch.cat([output["src_batch"], output["ref_batch"]])
        order = torch.argsort(batch, stable=True)
        src_points, ref_points, scores, batch = src_points[order], ref_points[order], scores[order], batch[order]

        batch_size = int(batch.max()) + 1 if batch.numel() else 0
        dense_src, _ = to_dense_batch(src_points, batch, batch_size=batch_size)
        dense_ref, _ = to_dense_batch(ref_points, batch, batch_size=batch_size)
        dense_scores, _ = to_dense_batch(scores, batch, batch_size=batch_size)
        return {
            "transform": weighted_procrustes(dense_src, dense_ref, dense_scores),
            "src_points": src_points,
            "ref_points": ref_points,
            "scores": scores,
            "batch": batch,
        }


_REGISTRATION_INPUT_KEYS = (
    DataKeys.X,
    DataKeys.POS,
    DataKeys.BATCH,
    DataKeys.REF_X,
    DataKeys.REF_POS,
    DataKeys.BATCH_REF_POS,
)


@register_model(
    "regtr.3dmatch.zi-jian-yew",
    task="registration",
    input_keys=_REGISTRATION_INPUT_KEYS,
    weights=WeightsDict(
        url="hf://torch-pointcloud/regtr.3dmatch.zi-jian-yew/resolve/0000000000000000000000000000000000000000/model.safetensors",
        dataset="3dmatch",
        metrics={"RR": 92.16, "3DLoMatch/RR": 64.72},
        author="zi-jian-yew",
        license="MIT",
    ),
    hparams=dict(
        in_channels=1,
        stem_channels=64,
        encoder_channels=[128, 256, 512, 1024],
        depths=[1, 2, 2, 2],
        voxel_sizes=[0.05, 0.1, 0.2],
        radii=[0.0625, 0.125, 0.25, 0.5],
        kp_sigma=[0.05, 0.1, 0.2, 0.4],
        max_num_neighbors=[40, 40, 40, 40],
        embed_dim=256,
        num_heads=8,
        mlp_dim=1024,
        depth=6,
    ),
)
def regtr_3dmatch(**hparams: Any) -> RegTRRegistration:
    return RegTRRegistration(**hparams)


@register_model(
    "regtr.modelnet40.zi-jian-yew",
    task="registration",
    input_keys=_REGISTRATION_INPUT_KEYS,
    weights=WeightsDict(
        url="hf://torch-pointcloud/regtr.modelnet40.zi-jian-yew/resolve/0000000000000000000000000000000000000000/model.safetensors",
        dataset="modelnet40",
        metrics={
            "RRE": 1.484,
            "RTE": 0.014,
            "RMSE": 0.013,
            "ModelLoNet/RRE": 3.931,
            "ModelLoNet/RTE": 0.087,
            "ModelLoNet/RMSE": 0.082,
        },
        author="zi-jian-yew",
        license="MIT",
    ),
    hparams=dict(
        in_channels=1,
        stem_channels=256,
        encoder_channels=[512, 1024],
        depths=[2, 2],
        voxel_sizes=[0.06],
        radii=[0.0825, 0.165],
        kp_sigma=[0.06, 0.12],
        max_num_neighbors=[50, 50],
        embed_dim=256,
        num_heads=8,
        mlp_dim=1024,
        depth=6,
    ),
)
def regtr_modelnet40(**hparams: Any) -> RegTRRegistration:
    return RegTRRegistration(**hparams)
