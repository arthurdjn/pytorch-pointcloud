"""GeoTransformer point cloud registration model.

{{ paper("2202.06688") }}
"""

from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypedDict, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import MLP
from torch_geometric.utils import mask_to_index, scatter
from typing_extensions import NotRequired

import torch_pointcloud.transforms as T
from torch_pointcloud.layers.geotransformer_blocks import GeometricStructureEmbedding, GeometricTransformerLayer
from torch_pointcloud.layers.kpconv_blocks import KPConvBlock, KPResidualBlock
from torch_pointcloud.layers.norms import create_norm
from torch_pointcloud.layers.optimal_transport import LogOptimalTransport
from torch_pointcloud.ops.cluster import gather_neighbors, grid_cluster, knn, radius_knn
from torch_pointcloud.ops.registration import (
    local_to_global_registration,
    mutual_topk_correspondences,
    node_correspondences,
    point_to_node_partition,
)
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.state_dict import transform_state_dict
from torch_pointcloud.utils.types import FeaturesDict, OptTensor, Registration3D

from ._base import RegistrationModel
from ._registry import WeightsDict, register_model


class GeoTransformerOutput(TypedDict):
    r"""Raw output of `GeoTransformerRegistration.forward`, packed over the $B$ pairs of the batch.

    The superpoints (coarse points) of every pair are indexed locally, within that pair's source or reference
    cloud, and `node_corr_batch` says which pair a superpoint correspondence and its patches belong to.

    Attributes:
        src_pos_c: Source superpoints, shape $(M_s, 3)$.
        src_batch_c: Pair index of every source superpoint, shape $(M_s,)$.
        src_feats_c: Unit-norm source superpoint features after the geometric transformer, shape $(M_s, C)$.
        ref_pos_c: Reference superpoints, shape $(M_r, 3)$.
        ref_batch_c: Pair index of every reference superpoint, shape $(M_r,)$.
        ref_feats_c: Unit-norm reference superpoint features, shape $(M_r, C)$.
        ref_node_corr_indices: Reference superpoint of every superpoint correspondence, shape $(P,)$.
        src_node_corr_indices: Source superpoint of every superpoint correspondence, shape $(P,)$.
        node_corr_scores: Matching score of every superpoint correspondence, shape $(P,)$; at training, the
            overlap ratio of the sampled ground-truth correspondence.
        node_corr_batch: Pair index of every superpoint correspondence, shape $(P,)$.
        ref_patch_points: Points of the reference patch of every correspondence, shape $(P, K, 3)$.
        src_patch_points: Points of the source patch of every correspondence, shape $(P, K, 3)$.
        ref_patch_masks: Validity of the reference patch slots, shape $(P, K)$.
        src_patch_masks: Validity of the source patch slots, shape $(P, K)$.
        matching_scores: Log optimal-transport assignment between the two patches of every correspondence, with
            a dustbin row and column, shape $(P, K + 1, K + 1)$.
        gt_node_corr_indices: Ground-truth `(source, reference)` superpoint correspondences, shape $(G, 2)$; present
            when `forward` received the ground-truth transform.
        gt_node_corr_overlaps: Overlap ratio of every ground-truth superpoint correspondence, shape $(G,)$.
        gt_node_corr_batch: Pair index of every ground-truth superpoint correspondence, shape $(G,)$.
    """

    src_pos_c: Tensor
    src_batch_c: Tensor
    src_feats_c: Tensor
    ref_pos_c: Tensor
    ref_batch_c: Tensor
    ref_feats_c: Tensor
    ref_node_corr_indices: Tensor
    src_node_corr_indices: Tensor
    node_corr_scores: Tensor
    node_corr_batch: Tensor
    ref_patch_points: Tensor
    src_patch_points: Tensor
    ref_patch_masks: Tensor
    src_patch_masks: Tensor
    matching_scores: Tensor
    gt_node_corr_indices: NotRequired[Tensor]
    gt_node_corr_overlaps: NotRequired[Tensor]
    gt_node_corr_batch: NotRequired[Tensor]


class GeometricTransformer(nn.Module):
    r"""Geometric transformer: geometric self-attention and plain cross-attention alternating over the superpoints
    of the two clouds.

    Args:
        in_channels: Width of the superpoint features entering the transformer.
        embed_dim: Token width of the attention layers.
        out_channels: Width of the output superpoint features.
        num_heads: Number of attention heads.
        depth: Number of transformer blocks, each a geometric self-attention layer followed by a cross-attention
            layer.
        sigma_d: Distance temperature of the geometric structure embedding.
        sigma_a: Angle temperature of the geometric structure embedding, in degrees.
        angle_k: Number of nearest superpoints of the angular embedding.

    Each cross-attention layer updates the reference features first, then the source features from the updated
    reference ones.

    Shape:
        - Input: $(B, N, 3)$ source superpoints, $(B, M, 3)$ reference superpoints, $(B, N, C_\text{in})$ and
          $(B, M, C_\text{in})$ features; the $B$ sets of a cloud have the same size.
        - Output: $(B, N, C_\text{out})$ source and $(B, M, C_\text{out})$ reference features.
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        out_channels: int,
        num_heads: int,
        depth: int,
        sigma_d: float,
        sigma_a: float,
        angle_k: int,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError(f"`depth` must be positive, got {depth}.")

        self.embedding = GeometricStructureEmbedding(embed_dim, sigma_d, sigma_a, angle_k)
        self.in_proj = nn.Linear(in_channels, embed_dim)
        self.layers = nn.ModuleList(
            [GeometricTransformerLayer(embed_dim, num_heads, relative_pos=i % 2 == 0) for i in range(2 * depth)]
        )
        self.out_proj = nn.Linear(embed_dim, out_channels)

    def forward(
        self,
        src_points: Tensor,
        ref_points: Tensor,
        src_feats: Tensor,
        ref_feats: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        ref_embeddings = self.embedding(ref_points)
        src_embeddings = self.embedding(src_points)
        ref_feats = self.in_proj(ref_feats)
        src_feats = self.in_proj(src_feats)
        for i, layer in enumerate(self.layers):
            if i % 2 == 0:
                ref_feats = layer(ref_feats, ref_feats, pos_embed=ref_embeddings)
                src_feats = layer(src_feats, src_feats, pos_embed=src_embeddings)
            else:
                ref_feats = layer(ref_feats, src_feats)
                src_feats = layer(src_feats, ref_feats)
        return self.out_proj(src_feats), self.out_proj(ref_feats)


class KPConvEncoder(nn.Module):
    r"""KPConv encoder of the registration models: a stem stage at the input resolution, then grid-subsampled stages.

    The stem stage is a `KPConvBlock` followed by `depths[0]` `KPResidualBlock`s; every further stage replaces the
    points of a cell of `grid_cluster` by their barycenter, then runs a strided residual block and `depths[i]` residual
    blocks at the radius of the stage. Neighborhoods are the `max_num_neighbors` nearest points within that radius.

    Args:
        in_channels: Number of input feature channels.
        stem_channels: Output width of the stem convolution.
        encoder_channels: Output width of each stage.
        depths: Number of non-strided residual blocks of each stage.
        voxel_sizes: Grid size of each subsampling, one per stage transition.
        radii: Neighborhood radius of each stage.
        kp_sigma: Kernel extent of each stage.
        max_num_neighbors: Neighbor limit of each stage.
        kernel_size: Number of kernel points of every convolution.
        norm: Normalization of every layer, resolved by `create_norm`.
        norm_kwargs: Extra arguments of the normalization.
        bias: Whether the linear layers and the convolutions add a bias.

    Inputs:
        x: Point features of shape $(N, \text{in\_channels})$.
        pos: Point coordinates of shape $(N, 3)$.
        batch: Index of the cloud every point belongs to, shape $(N,)$, sorted; the neighborhoods stay within it.
        norm_batch: Index of the group every point is normalized with, shape $(N,)$, such as the pair of its cloud;
            `batch` when `None`.

    Outputs:
        One `FeaturesDict` per stage, from the finest, holding `x`, `pos` and `batch`.

    Example:
        ```python
        import torch
        from torch_pointcloud.models.geotransformer import KPConvEncoder

        encoder = KPConvEncoder(
            1,
            stem_channels=32,
            encoder_channels=[64, 128],
            depths=[1, 2],
            voxel_sizes=[0.1],
            radii=[0.125, 0.25],
            kp_sigma=[0.1, 0.2],
            max_num_neighbors=[32, 32],
        )
        pos, batch = torch.rand(2000, 3), torch.arange(2).repeat_interleave(1000)
        stages = encoder(torch.ones(2000, 1), pos, batch)
        print([stage["x"].shape for stage in stages])
        ```
    """

    def __init__(
        self,
        in_channels: int,
        *,
        stem_channels: int,
        encoder_channels: Sequence[int],
        depths: Sequence[int],
        voxel_sizes: Sequence[float],
        radii: Sequence[float],
        kp_sigma: Sequence[float],
        max_num_neighbors: Sequence[int],
        kernel_size: int = 15,
        norm: Union[str, Callable, None] = "batch_norm",
        norm_kwargs: Optional[Dict[str, Any]] = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        num_stages = len(encoder_channels)
        if len(depths) != num_stages or len(voxel_sizes) != num_stages - 1:
            raise ValueError("Expected one depth per stage and one voxel size per stage transition.")
        if len(radii) != num_stages or len(kp_sigma) != num_stages or len(max_num_neighbors) != num_stages:
            raise ValueError("Expected `radii`, `kp_sigma` and `max_num_neighbors` to match `encoder_channels`.")

        self.encoder_channels = tuple(encoder_channels)
        self.voxel_sizes = tuple(voxel_sizes)
        self.radii = tuple(radii)
        self.max_num_neighbors = tuple(max_num_neighbors)

        block_kwargs: Dict[str, Any] = dict(
            spatial_dim=3,
            kernel_size=kernel_size,
            act="leaky_relu",
            act_kwargs={"negative_slope": 0.1},
            norm=norm,
            norm_kwargs=norm_kwargs,
            bias=bias,
            normalize_by_positive_neighbors=True,
        )
        self.stages = nn.ModuleList()
        for i in range(num_stages):
            blocks: List[nn.Module] = []
            if i == 0:
                stem = KPConvBlock(
                    in_channels=in_channels,
                    out_channels=stem_channels,
                    kp_radius=radii[0],
                    kp_sigma=kp_sigma[0],
                    **block_kwargs,
                )
                blocks.append(stem)
            else:
                strided = KPResidualBlock(
                    in_channels=encoder_channels[i - 1],
                    out_channels=encoder_channels[i - 1],
                    kp_radius=radii[i - 1],
                    kp_sigma=kp_sigma[i - 1],
                    strided=True,
                    max_num_neighbors=max_num_neighbors[i - 1],
                    **block_kwargs,
                )
                blocks.append(strided)

            stage_channels = stem_channels if i == 0 else encoder_channels[i - 1]
            for j in range(depths[i]):
                block = KPResidualBlock(
                    in_channels=stage_channels if j == 0 else encoder_channels[i],
                    out_channels=encoder_channels[i],
                    kp_radius=radii[i],
                    kp_sigma=kp_sigma[i],
                    **block_kwargs,
                )
                blocks.append(block)
            self.stages.append(nn.ModuleList(blocks))

    def forward(self, x: Tensor, pos: Tensor, batch: Tensor, norm_batch: OptTensor = None) -> List[FeaturesDict]:
        norm_batch = batch if norm_batch is None else norm_batch
        batch_size, norm_batch_size = int(batch.max()) + 1, int(norm_batch.max()) + 1
        stages: List[FeaturesDict] = []
        for i, modules in enumerate(self.stages):
            assert isinstance(modules, nn.ModuleList)
            blocks = list(modules)
            if i > 0:
                fine_pos, fine_batch, fine_norm_batch = pos, batch, norm_batch
                cluster, index = grid_cluster(pos, self.voxel_sizes[i - 1], batch=batch, batch_size=batch_size)
                pos = scatter(pos, cluster, dim=0, reduce="mean")
                batch, norm_batch = batch[index], norm_batch[index]
                neighbors = radius_knn(
                    fine_pos,
                    pos,
                    self.radii[i - 1],
                    self.max_num_neighbors[i - 1],
                    batch_x=fine_batch,
                    batch_y=batch,
                    batch_size=batch_size,
                )
                edge_index = neighbors.flip(0)
                strided = blocks.pop(0)
                x = strided(x, (fine_pos, pos), edge_index, (fine_norm_batch, norm_batch), norm_batch_size)

            neighbors = radius_knn(
                pos,
                pos,
                self.radii[i],
                self.max_num_neighbors[i],
                batch_x=batch,
                batch_y=batch,
                batch_size=batch_size,
            )
            edge_index = neighbors.flip(0)
            for block in blocks:
                x = block(x, pos, edge_index, norm_batch, norm_batch_size)
            stages.append({"x": x, "pos": pos, "batch": batch})
        return stages


class GeoTransformerDecoder(nn.Module):
    r"""Upsampling decoder of GeoTransformer: from the coarsest encoder stage to the fine stage.

    Every layer copies the features of the nearest coarser point, concatenates the encoder features of the finer stage
    and mixes them with a unary `MLP`, group-normalized over the two clouds of a pair; the last one is a plain linear
    layer. The fine stage is the encoder stage the last layer outputs at.

    Args:
        in_channels: Width of the coarsest features.
        skip_channels: Width of the encoder features of each stage but the coarsest, from the finest.
        decoder_channels: Output width of each layer, from the second coarsest stage down.
        num_groups: Number of channel groups of the normalizations.

    Shape:
        - Input: the encoder stages of $2B$ packed clouds, the $B$ sources first, and the number of pairs $B$.
        - Output: the `FeaturesDict` of the fine stage.
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: Sequence[int],
        decoder_channels: Sequence[int],
        num_groups: int = 32,
    ) -> None:
        super().__init__()
        if not 1 <= len(decoder_channels) <= len(skip_channels):
            raise ValueError("Expected between one decoder layer and one per encoder stage transition.")

        self.out_channels = decoder_channels[-1]
        self.layers = nn.ModuleList()
        for i, out_channels in enumerate(decoder_channels):
            last = i == len(decoder_channels) - 1
            layer = MLP(
                [in_channels + skip_channels[-1 - i], out_channels],
                act="leaky_relu",
                act_kwargs={"negative_slope": 0.1},
                norm=None if last else create_norm("group_norm", out_channels, num_groups=num_groups),
                plain_last=last,
            )
            self.layers.append(layer)
            in_channels = out_channels

    def forward(self, stages: List[FeaturesDict], num_pairs: int) -> FeaturesDict:
        x, fine = stages[-1]["x"], stages[-1]
        for i, layer in enumerate(self.layers):
            coarse, fine = fine, stages[-2 - i]
            _, nearest = knn(coarse["pos"], fine["pos"], k=1, batch_x=coarse["batch"], batch_y=fine["batch"])
            x = torch.cat([x.index_select(0, nearest), fine["x"]], dim=1)
            x = layer(x, fine["batch"] % num_pairs, num_pairs)
        return {"x": x, "pos": fine["pos"], "batch": fine["batch"]}


class GeoTransformerRegistration(RegistrationModel):
    r"""GeoTransformer for pairwise rigid registration, as described in the paper
    :arxiv: [Geometric Transformer for Fast and Robust Point Cloud Registration](https://arxiv.org/abs/2202.06688)
    by Zheng Qin, Hao Yu, Changjian Wang, Yulan Guo, Yuxing Peng, Kai Xu.

    A `KPConvEncoder` encodes both clouds and a `GeoTransformerDecoder` upsamples the features to the fine stage; the
    coarsest points are the superpoints, whose features go through
    the `GeometricTransformer` (geometric self-attention within a cloud, cross-attention between the two) and are
    matched with a dual-normalized score to pick `num_correspondences` superpoint pairs. Every superpoint carries a
    patch of its `num_points_in_patch` nearest fine points; the fine features of the two patches of a superpoint
    pair are matched by Sinkhorn optimal transport, and `decode` turns the resulting point correspondences into
    the rigid transform with the local-to-global registration: one weighted Procrustes fit per patch pair, the
    one with the most inliers selected, then refined on the inliers of all correspondences. No RANSAC is involved.

    Note:
        The implementation is based on the original paper and the authors' code
        :github: [GeoTransformer](https://github.com/qinzheng93/GeoTransformer).

    The arguments in the unit of the coordinates (`voxel_sizes`, `radii`, `kp_sigma`, `sigma_d`, `matching_radius`,
    `acceptance_radius`) and the neighbor limits calibrated on the training data have no default; the registered
    checkpoints set them, and expect the density of their training data: the 3DMatch weights take fragments
    voxelized at 2.5 cm, as `ThreeDMatch` returns them, and the KITTI weights register their 30 cm `Voxelize`.

    Args:
        in_channels: Number of input feature channels; the registered checkpoints read a constant feature.
        voxel_sizes: Grid size of each backbone subsampling.
        radii: Neighborhood radius of each backbone stage.
        kp_sigma: Kernel extent of each backbone stage.
        max_num_neighbors: Neighbor limit of each backbone stage.
        sigma_d: Distance temperature of the geometric structure embedding.
        matching_radius: Distance under which two fine points match when building the ground-truth superpoint
            correspondences from the ground-truth transform.
        acceptance_radius: Inlier distance of the local-to-global registration.
        stem_channels: Output width of the backbone stem.
        encoder_channels: Output width of each backbone stage.
        decoder_channels: Output width of each backbone decoder; the last one is the fine feature width.
        kernel_size: Number of kernel points of every convolution.
        num_groups: Number of channel groups of the backbone normalizations.
        embed_dim: Token width of the geometric transformer.
        coarse_channels: Width of the superpoint features the transformer outputs.
        num_heads: Number of attention heads.
        depth: Number of transformer blocks, each a geometric self-attention layer followed by a cross-attention
            layer.
        sigma_a: Angle temperature of the geometric structure embedding, in degrees.
        angle_k: Number of nearest superpoints of the angular embedding.
        num_points_in_patch: Number of fine points $K$ in the patch of a superpoint.
        num_correspondences: Number of superpoint correspondences kept at inference.
        num_targets: Number of ground-truth superpoint correspondences sampled at training.
        overlap_threshold: Minimum overlap of a ground-truth superpoint correspondence sampled at training.
        num_sinkhorn_iterations: Number of Sinkhorn iterations of the optimal transport.
        topk: Number of candidates kept per row and per column of a patch assignment in `decode`.
        confidence_threshold: Minimum assignment probability of a point correspondence.
        correspondence_threshold: Minimum number of point correspondences for a patch pair to propose a transform.
        num_refinement_steps: Number of weighted Procrustes fits on the inliers of the selected transform.
    """

    def __init__(
        self,
        in_channels: int = 1,
        *,
        voxel_sizes: Sequence[float],
        radii: Sequence[float],
        kp_sigma: Sequence[float],
        max_num_neighbors: Sequence[int],
        sigma_d: float,
        matching_radius: float,
        acceptance_radius: float,
        stem_channels: int = 64,
        encoder_channels: Sequence[int] = (128, 256, 512, 1024),
        decoder_channels: Sequence[int] = (512, 256),
        kernel_size: int = 15,
        num_groups: int = 32,
        embed_dim: int = 256,
        coarse_channels: int = 256,
        num_heads: int = 4,
        depth: int = 3,
        sigma_a: float = 15.0,
        angle_k: int = 3,
        num_points_in_patch: int = 64,
        num_correspondences: int = 256,
        num_targets: int = 128,
        overlap_threshold: float = 0.1,
        num_sinkhorn_iterations: int = 100,
        topk: int = 3,
        confidence_threshold: float = 0.05,
        correspondence_threshold: int = 3,
        num_refinement_steps: int = 5,
    ) -> None:
        super().__init__(in_channels)
        self.voxel_sizes = tuple(voxel_sizes)
        self.radii = tuple(radii)
        self.kp_sigma = tuple(kp_sigma)
        self.max_num_neighbors = tuple(max_num_neighbors)
        self.sigma_d = sigma_d
        self.matching_radius = matching_radius
        self.acceptance_radius = acceptance_radius
        self.stem_channels = stem_channels
        self.encoder_channels = tuple(encoder_channels)
        self.decoder_channels = tuple(decoder_channels)
        self.kernel_size = kernel_size
        self.num_groups = num_groups
        self.embed_dim = embed_dim
        self.coarse_channels = coarse_channels
        self.num_heads = num_heads
        self.depth = depth
        self.sigma_a = sigma_a
        self.angle_k = angle_k
        self.num_points_in_patch = num_points_in_patch
        self.num_correspondences = num_correspondences
        self.num_targets = num_targets
        self.overlap_threshold = overlap_threshold
        self.num_sinkhorn_iterations = num_sinkhorn_iterations
        self.topk = topk
        self.confidence_threshold = confidence_threshold
        self.correspondence_threshold = correspondence_threshold
        self.num_refinement_steps = num_refinement_steps

        self.backbone = self.configure_backbone()
        self.decoder = self.configure_decoder()
        self.transformer = self.configure_transformer()
        self.optimal_transport = self.configure_optimal_transport()

    def configure_backbone(self) -> KPConvEncoder:
        """Build the `KPConvEncoder` shared by the two clouds."""
        return KPConvEncoder(
            self.in_channels,
            stem_channels=self.stem_channels,
            encoder_channels=self.encoder_channels,
            depths=[1] + [2] * (len(self.encoder_channels) - 1),
            voxel_sizes=self.voxel_sizes,
            radii=self.radii,
            kp_sigma=self.kp_sigma,
            max_num_neighbors=self.max_num_neighbors,
            kernel_size=self.kernel_size,
            norm="group_norm",
            norm_kwargs={"num_groups": self.num_groups},
            bias=True,
        )

    def configure_decoder(self) -> GeoTransformerDecoder:
        """Build the `GeoTransformerDecoder` from the coarsest stage to the fine one."""
        return GeoTransformerDecoder(
            self.encoder_channels[-1],
            self.encoder_channels[:-1],
            self.decoder_channels,
            num_groups=self.num_groups,
        )

    def configure_transformer(self) -> GeometricTransformer:
        """Build the `GeometricTransformer` on the coarsest backbone stage."""
        return GeometricTransformer(
            self.encoder_channels[-1],
            self.embed_dim,
            self.coarse_channels,
            self.num_heads,
            self.depth,
            self.sigma_d,
            self.sigma_a,
            self.angle_k,
        )

    def configure_optimal_transport(self) -> LogOptimalTransport:
        """Build the Sinkhorn layer matching the points of two patches."""
        return LogOptimalTransport(self.num_sinkhorn_iterations)

    @property
    def num_features(self) -> int:
        """Width $C$ of the fine point features of `forward_features`."""
        return self.decoder.out_channels

    def forward_features(
        self,
        x: OptTensor,
        pos: Tensor,
        batch: Tensor,
        ref_x: OptTensor,
        ref_pos: Tensor,
        ref_batch: Tensor,
    ) -> Tuple[FeaturesDict, FeaturesDict]:
        r"""Run the encoder and the decoder on the source and reference clouds of the batch.

        Args:
            x: Source features of shape $(N, C)$; `None` uses a constant feature of `in_channels` ones.
            pos: Source coordinates of shape $(N, 3)$.
            batch: Pair index of every source point, shape $(N,)$, sorted.
            ref_x: Reference features of shape $(M, C)$, or `None`.
            ref_pos: Reference coordinates of shape $(M, 3)$.
            ref_batch: Pair index of every reference point, shape $(M,)$, sorted.

        Returns:
            The fine and the coarse `FeaturesDict` of the $2B$ clouds packed together, the sources first
            ($0 \ldots B-1$) then the references ($B \ldots 2B-1$), each holding `x`, `pos` and that cloud index as
            `batch`.
        """
        x, pos, cloud, num_pairs = self.pack_pairs(x, pos, batch, ref_x, ref_pos, ref_batch)
        stages = self.backbone(x, pos, cloud, cloud % num_pairs)
        return self.decoder(stages, num_pairs), stages[-1]

    def superpoint_matching(
        self,
        src_feats: Tensor,
        ref_feats: Tensor,
        src_masks: Tensor,
        ref_masks: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        r"""Top `num_correspondences` superpoint pairs by dual-normalized feature similarity, ignoring empty patches.

        Returns:
            The source and reference superpoint of every pair, shape $(P,)$ each, and its score, shape $(P,)$.
        """
        ref_indices = mask_to_index(ref_masks)
        src_indices = mask_to_index(src_masks)
        scores = torch.exp(-torch.cdist(ref_feats[ref_indices], src_feats[src_indices]).square())
        ref_scores = scores / scores.sum(dim=1, keepdim=True)
        src_scores = scores / scores.sum(dim=0, keepdim=True)
        scores = ref_scores * src_scores
        num_correspondences = min(self.num_correspondences, scores.numel())
        corr_scores, corr_indices = scores.view(-1).topk(k=num_correspondences, largest=True)
        ref_corr_indices, src_corr_indices = torch.unravel_index(corr_indices, scores.shape)
        return src_indices[src_corr_indices], ref_indices[ref_corr_indices], corr_scores

    def forward_head(
        self,
        fine: FeaturesDict,
        coarse: FeaturesDict,
        transform: OptTensor = None,
    ) -> GeoTransformerOutput:
        r"""Match the superpoints of every pair, then the fine points of the matched patches.

        Args:
            fine: Fine-stage features of the $2B$ packed clouds, from `forward_features`.
            coarse: Coarse-stage features of the $2B$ packed clouds, from `forward_features`.
            transform: Ground-truth transform of every pair, shape $(B, 4, 4)$; required at training, where the
                patches to match are sampled among the ground-truth superpoint correspondences, and optional at
                evaluation, where it only adds the ground-truth correspondences to the output.

        Returns:
            The `GeoTransformerOutput` of the batch.
        """
        if self.training and transform is None:
            raise ValueError("Training needs the ground-truth `transform` of every pair to sample the patch pairs.")

        cloud_f, cloud_c = fine["batch"], coarse["batch"]
        batch_size = (int(cloud_c.max()) + 1) // 2
        collected: Dict[str, List[Tensor]] = defaultdict(list)

        for b in range(batch_size):
            src_f, ref_f = cloud_f == b, cloud_f == b + batch_size
            src_c, ref_c = cloud_c == b, cloud_c == b + batch_size
            ref_points_c, src_points_c = coarse["pos"][ref_c], coarse["pos"][src_c]
            ref_points_f, src_points_f = fine["pos"][ref_f], fine["pos"][src_f]
            ref_feats_f, src_feats_f = fine["x"][ref_f], fine["x"][src_f]

            _, ref_node_masks, ref_node_knn_indices, ref_node_knn_masks = point_to_node_partition(
                ref_points_f, ref_points_c, self.num_points_in_patch
            )
            _, src_node_masks, src_node_knn_indices, src_node_knn_masks = point_to_node_partition(
                src_points_f, src_points_c, self.num_points_in_patch
            )
            ref_node_knn_points = gather_neighbors(ref_points_f, ref_node_knn_indices)  # (M_r, K, 3)
            src_node_knn_points = gather_neighbors(src_points_f, src_node_knn_indices)  # (M_s, K, 3)

            if transform is not None:
                gt_node_corr_indices, gt_node_corr_overlaps = node_correspondences(
                    src_points_c,
                    ref_points_c,
                    src_node_knn_points,
                    ref_node_knn_points,
                    transform[b],
                    self.matching_radius,
                    src_masks=src_node_masks,
                    ref_masks=ref_node_masks,
                    src_knn_masks=src_node_knn_masks,
                    ref_knn_masks=ref_node_knn_masks,
                )
                collected["gt_node_corr_indices"].append(gt_node_corr_indices)
                collected["gt_node_corr_overlaps"].append(gt_node_corr_overlaps)
                collected["gt_node_corr_batch"].append(torch.full_like(gt_node_corr_overlaps, b, dtype=torch.long))

            src_feats_c, ref_feats_c = self.transformer(
                src_points_c.unsqueeze(0),
                ref_points_c.unsqueeze(0),
                coarse["x"][src_c].unsqueeze(0),
                coarse["x"][ref_c].unsqueeze(0),
            )
            ref_feats_c = F.normalize(ref_feats_c.squeeze(0), p=2, dim=1)
            src_feats_c = F.normalize(src_feats_c.squeeze(0), p=2, dim=1)

            with torch.no_grad():
                if self.training:
                    assert transform is not None
                    keep = gt_node_corr_overlaps > self.overlap_threshold
                    targets, node_corr_scores = gt_node_corr_indices[keep], gt_node_corr_overlaps[keep]
                    if targets.size(0) > self.num_targets:
                        sel = torch.randperm(targets.size(0), device=targets.device)[: self.num_targets]
                        targets, node_corr_scores = targets[sel], node_corr_scores[sel]
                    src_node_corr_indices, ref_node_corr_indices = targets.unbind(dim=1)
                else:
                    src_node_corr_indices, ref_node_corr_indices, node_corr_scores = self.superpoint_matching(
                        src_feats_c, ref_feats_c, src_node_masks, ref_node_masks
                    )

            ref_node_corr_knn_indices = ref_node_knn_indices[ref_node_corr_indices]  # (P, K)
            src_node_corr_knn_indices = src_node_knn_indices[src_node_corr_indices]  # (P, K)
            ref_node_corr_knn_masks = ref_node_knn_masks[ref_node_corr_indices]  # (P, K)
            src_node_corr_knn_masks = src_node_knn_masks[src_node_corr_indices]  # (P, K)
            ref_node_corr_knn_feats = gather_neighbors(ref_feats_f, ref_node_corr_knn_indices)  # (P, K, C)
            src_node_corr_knn_feats = gather_neighbors(src_feats_f, src_node_corr_knn_indices)  # (P, K, C)

            matching_scores = torch.einsum("bnd,bmd->bnm", ref_node_corr_knn_feats, src_node_corr_knn_feats)
            matching_scores = matching_scores / ref_feats_f.size(1) ** 0.5
            matching_scores = self.optimal_transport(matching_scores, ref_node_corr_knn_masks, src_node_corr_knn_masks)

            collected["src_pos_c"].append(src_points_c)
            collected["src_batch_c"].append(torch.full_like(src_points_c[:, 0], b, dtype=torch.long))
            collected["src_feats_c"].append(src_feats_c)
            collected["ref_pos_c"].append(ref_points_c)
            collected["ref_batch_c"].append(torch.full_like(ref_points_c[:, 0], b, dtype=torch.long))
            collected["ref_feats_c"].append(ref_feats_c)
            collected["ref_node_corr_indices"].append(ref_node_corr_indices)
            collected["src_node_corr_indices"].append(src_node_corr_indices)
            collected["node_corr_scores"].append(node_corr_scores)
            collected["node_corr_batch"].append(torch.full_like(node_corr_scores, b, dtype=torch.long))
            collected["ref_patch_points"].append(ref_node_knn_points[ref_node_corr_indices])
            collected["src_patch_points"].append(src_node_knn_points[src_node_corr_indices])
            collected["ref_patch_masks"].append(ref_node_corr_knn_masks)
            collected["src_patch_masks"].append(src_node_corr_knn_masks)
            collected["matching_scores"].append(matching_scores)

        output: GeoTransformerOutput = {
            "src_pos_c": torch.cat(collected["src_pos_c"]),
            "src_batch_c": torch.cat(collected["src_batch_c"]),
            "src_feats_c": torch.cat(collected["src_feats_c"]),
            "ref_pos_c": torch.cat(collected["ref_pos_c"]),
            "ref_batch_c": torch.cat(collected["ref_batch_c"]),
            "ref_feats_c": torch.cat(collected["ref_feats_c"]),
            "ref_node_corr_indices": torch.cat(collected["ref_node_corr_indices"]),
            "src_node_corr_indices": torch.cat(collected["src_node_corr_indices"]),
            "node_corr_scores": torch.cat(collected["node_corr_scores"]),
            "node_corr_batch": torch.cat(collected["node_corr_batch"]),
            "ref_patch_points": torch.cat(collected["ref_patch_points"]),
            "src_patch_points": torch.cat(collected["src_patch_points"]),
            "ref_patch_masks": torch.cat(collected["ref_patch_masks"]),
            "src_patch_masks": torch.cat(collected["src_patch_masks"]),
            "matching_scores": torch.cat(collected["matching_scores"]),
        }
        if transform is not None:
            output["gt_node_corr_indices"] = torch.cat(collected["gt_node_corr_indices"])
            output["gt_node_corr_overlaps"] = torch.cat(collected["gt_node_corr_overlaps"])
            output["gt_node_corr_batch"] = torch.cat(collected["gt_node_corr_batch"])
        return output

    def forward(
        self,
        x: OptTensor,
        pos: Tensor,
        batch: Tensor,
        ref_x: OptTensor,
        ref_pos: Tensor,
        ref_batch: Tensor,
        transform: OptTensor = None,
    ) -> GeoTransformerOutput:
        r"""Encode and match a batch of source / reference pairs.

        Args:
            x: Source features of shape $(N, C)$; `None` uses a constant feature of `in_channels` ones.
            pos: Source coordinates of shape $(N, 3)$.
            batch: Pair index of every source point, shape $(N,)$, sorted.
            ref_x: Reference features of shape $(M, C)$, or `None`.
            ref_pos: Reference coordinates of shape $(M, 3)$.
            ref_batch: Pair index of every reference point, shape $(M,)$, sorted.
            transform: Ground-truth transform of every pair, shape $(B, 4, 4)$; required at training.

        Returns:
            The `GeoTransformerOutput` of the batch, decoded into transforms by `decode`.
        """
        fine, coarse = self.forward_features(x, pos, batch, ref_x, ref_pos, ref_batch)
        return self.forward_head(fine, coarse, transform=transform)

    @torch.no_grad()
    def decode(self, output: GeoTransformerOutput) -> Registration3D:
        r"""Estimate the transform of every pair with the local-to-global registration.

        A pair without any point correspondence (no superpoint correspondence, or none of its patch assignments above
        `confidence_threshold`) gets the identity.

        Args:
            output: The `forward` output of a batch.

        Returns:
            A `Registration3D` with the `transform` $(B, 4, 4)$ of every pair and the packed point correspondences
            `src_points`, `ref_points`, `scores` and `batch`.
        """
        node_corr_batch = output["node_corr_batch"]
        ref_batch_c = output["ref_batch_c"]
        batch_size = int(ref_batch_c.max()) + 1 if ref_batch_c.numel() else 0
        transforms: List[Tensor] = []
        src_points: List[Tensor] = []
        ref_points: List[Tensor] = []
        scores: List[Tensor] = []
        batches: List[Tensor] = []
        for b in range(batch_size):
            pairs = node_corr_batch == b
            score_mat = torch.exp(output["matching_scores"][pairs][:, :-1, :-1])  # (P, K, K), reference rows
            corr_mat = mutual_topk_correspondences(
                score_mat,
                self.topk,
                self.confidence_threshold,
                row_mask=output["ref_patch_masks"][pairs],
                col_mask=output["src_patch_masks"][pairs],
            )
            patch, ref_slot, src_slot = torch.nonzero(corr_mat, as_tuple=True)
            src_corr = output["src_patch_points"][pairs][patch, src_slot]
            ref_corr = output["ref_patch_points"][pairs][patch, ref_slot]
            corr_scores = score_mat[patch, ref_slot, src_slot]
            transform = local_to_global_registration(
                src_corr,
                ref_corr,
                corr_scores,
                patch,
                self.acceptance_radius,
                self.correspondence_threshold,
                self.num_refinement_steps,
            )
            transforms.append(transform)
            src_points.append(src_corr)
            ref_points.append(ref_corr)
            scores.append(corr_scores)
            batches.append(torch.full_like(corr_scores, b, dtype=torch.long))

        return {
            "transform": torch.stack(transforms, dim=0),
            "src_points": torch.cat(src_points, dim=0),
            "ref_points": torch.cat(ref_points, dim=0),
            "scores": torch.cat(scores, dim=0),
            "batch": torch.cat(batches, dim=0),
        }


_UNARY_CHECKPOINT_MAPPING = {
    "backbone.stages.{i}.{j}.unary1.linear.{param}": "backbone.stages.{i}.{j}.unary1.lins.0.{param}",
    "backbone.stages.{i}.{j}.unary1.norm.{param}": "backbone.stages.{i}.{j}.unary1.norms.0.{param}",
    "backbone.stages.{i}.{j}.unary2.linear.{param}": "backbone.stages.{i}.{j}.unary2.lins.0.{param}",
    "backbone.stages.{i}.{j}.unary2.norm.{param}": "backbone.stages.{i}.{j}.unary2.norms.0.{param}",
    "backbone.stages.{i}.{j}.shortcut.linear.{param}": "backbone.stages.{i}.{j}.shortcut.lins.0.{param}",
    "backbone.stages.{i}.{j}.shortcut.norm.{param}": "backbone.stages.{i}.{j}.shortcut.norms.0.{param}",
    "backbone.decoders.{i}.linear.{param}": "decoder.layers.{i}.lins.0.{param}",
    "backbone.decoders.{i}.norm.{param}": "decoder.layers.{i}.norms.0.{param}",
    "backbone.decoders.{i}.{param}": "decoder.layers.{i}.lins.0.{param}",
}


def checkpoint_filter_fn(state_dict: Dict[str, Any], model: nn.Module) -> Dict[str, Any]:
    """Rename the keys of the `torch-pointcloud` GeoTransformer files to the `GeoTransformerRegistration` ones, as the
    `pretrained_filter_fn` of a `WeightsDict`.

    The files name the linear layer and normalization of every unary layer of the backbone `linear` and `norm`, and
    the last decoder is a bare linear layer; the model builds them as single-layer PyG `MLP`s (`lins.0`, `norms.0`).

    Args:
        state_dict: State dict keyed as in the files.
        model: `GeoTransformerRegistration` the state dict is loaded into.

    Returns:
        The state dict keyed as `model` expects.
    """
    assert isinstance(model, GeoTransformerRegistration)
    return transform_state_dict(state_dict, _UNARY_CHECKPOINT_MAPPING)


@register_model(
    "geotransformer.3dmatch.zheng-qin",
    task="registration",
    input_keys=("x", "pos", "batch", "ref_x", "ref_pos", "batch_ref_pos"),
    weights=WeightsDict(
        url="hf://torch-pointcloud/geotransformer.3dmatch.zheng-qin/resolve/1f4ff32be914a2b6cc5a7cff38306e18092bc194/model.safetensors",
        dataset="3dmatch",
        metrics={
            "RR": 92.48,
            "FMR": 98.14,
            "IR": 70.93,
            "3DLoMatch/RR": 74.44,
            "3DLoMatch/FMR": 87.07,
            "3DLoMatch/IR": 43.54,
        },
        author="zheng-qin",
        license="MIT",
        pretrained_filter_fn=checkpoint_filter_fn,
    ),
    hparams=dict(
        in_channels=1,
        stem_channels=64,
        encoder_channels=[128, 256, 512, 1024],
        decoder_channels=[512, 256],
        voxel_sizes=[0.05, 0.1, 0.2],
        radii=[0.0625, 0.125, 0.25, 0.5],
        kp_sigma=[0.05, 0.1, 0.2, 0.4],
        max_num_neighbors=[38, 36, 36, 38],
        embed_dim=256,
        sigma_d=0.2,
        num_points_in_patch=64,
        matching_radius=0.05,
        num_correspondences=256,
        topk=3,
        acceptance_radius=0.1,
    ),
)
def geotransformer_3dmatch(**hparams: Any) -> GeoTransformerRegistration:
    return GeoTransformerRegistration(**hparams)


@register_model(
    "geotransformer.kitti.zheng-qin",
    task="registration",
    input_keys=("x", "pos", "batch", "ref_x", "ref_pos", "batch_ref_pos"),
    transform=T.Compose(
        [
            T.Voxelize(pos_key=DataKeys.POS, pos_reduce="mean", size=0.3, origin="min"),
            T.Voxelize(pos_key=DataKeys.REF_POS, pos_reduce="mean", size=0.3, origin="min"),
        ]
    ),
    weights=WeightsDict(
        url="hf://torch-pointcloud/geotransformer.kitti.zheng-qin/resolve/087d8f64d8e29990f4d2b6ece451134223dc483a/model.safetensors",
        dataset="kitti",
        metrics={"RR": 99.82, "RRE": 0.236, "RTE": 6.33},
        author="zheng-qin",
        license="MIT",
        pretrained_filter_fn=checkpoint_filter_fn,
    ),
    hparams=dict(
        in_channels=1,
        stem_channels=64,
        encoder_channels=[128, 256, 512, 1024, 2048],
        decoder_channels=[1024, 512, 256],
        voxel_sizes=[0.6, 1.2, 2.4, 4.8],
        radii=[1.275, 2.55, 5.1, 10.2, 20.4],
        kp_sigma=[0.6, 1.2, 2.4, 4.8, 9.6],
        max_num_neighbors=[70, 68, 75, 75, 76],
        embed_dim=128,
        sigma_d=4.8,
        num_points_in_patch=128,
        matching_radius=0.6,
        num_correspondences=256,
        topk=2,
        acceptance_radius=0.6,
    ),
)
def geotransformer_kitti(**hparams: Any) -> GeoTransformerRegistration:
    return GeoTransformerRegistration(**hparams)


@register_model(
    "geotransformer.modelnet40.zheng-qin",
    task="registration",
    input_keys=("x", "pos", "batch", "ref_x", "ref_pos", "batch_ref_pos"),
    weights=WeightsDict(
        url="hf://torch-pointcloud/geotransformer.modelnet40.zheng-qin/resolve/dc8b40eeeae1b3b642a6e22a1eea9165d40f3177/model.safetensors",
        dataset="modelnet40",
        metrics={"RRE": 1.597, "RTE": 0.019, "RMSE": 0.018},
        author="zheng-qin",
        license="MIT",
        pretrained_filter_fn=checkpoint_filter_fn,
    ),
    hparams=dict(
        in_channels=1,
        stem_channels=64,
        encoder_channels=[128, 256, 512],
        decoder_channels=[256, 256],
        voxel_sizes=[0.1, 0.2],
        radii=[0.125, 0.25, 0.5],
        kp_sigma=[0.1, 0.2, 0.4],
        max_num_neighbors=[31, 31, 33],
        embed_dim=256,
        sigma_d=0.2,
        num_points_in_patch=128,
        matching_radius=0.05,
        num_correspondences=128,
        topk=3,
        acceptance_radius=0.1,
    ),
)
def geotransformer_modelnet40(**hparams: Any) -> GeoTransformerRegistration:
    return GeoTransformerRegistration(**hparams)
