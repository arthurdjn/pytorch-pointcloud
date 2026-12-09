"""Predator point cloud registration model.

{{ paper("2011.13005") }}
"""

from typing import Any, List, Optional, Sequence, Tuple, TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import MLP
from torch_geometric.utils import to_dense_batch

import torch_pointcloud.transforms as T
from torch_pointcloud.layers.kpconv_blocks import KPConvBlock, KPResidualBlock
from torch_pointcloud.layers.norms import create_norm
from torch_pointcloud.layers.voxel_grid_pool import VoxelGridPool
from torch_pointcloud.ops.cluster import dense_neighbors, gather_neighbors, knn
from torch_pointcloud.ops.registration import ransac_registration
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.types import FeaturesDict, OptTensor, Registration3D

from ._base import RegistrationModel
from ._registry import WeightsDict, register_model
from .geotransformer import GeometricAttention


class PredatorOutput(TypedDict):
    r"""Raw output of `PredatorRegistration.forward`, packed over the $B$ pairs of the batch.

    Attributes:
        src_pos: Source points, shape $(N, 3)$.
        src_batch: Pair index of every source point, shape $(N,)$.
        src_feats: Unit-norm source descriptors, shape $(N, C)$.
        src_overlap: Probability that every source point lies in the overlap, shape $(N,)$.
        src_saliency: Probability that every source point matches well, shape $(N,)$.
        ref_pos: Reference points, shape $(M, 3)$.
        ref_batch: Pair index of every reference point, shape $(M,)$.
        ref_feats: Unit-norm reference descriptors, shape $(M, C)$.
        ref_overlap: Overlap probability of every reference point, shape $(M,)$.
        ref_saliency: Matchability probability of every reference point, shape $(M,)$.
    """

    src_pos: Tensor
    src_batch: Tensor
    src_feats: Tensor
    src_overlap: Tensor
    src_saliency: Tensor
    ref_pos: Tensor
    ref_batch: Tensor
    ref_feats: Tensor
    ref_overlap: Tensor
    ref_saliency: Tensor


def _radius_neighbors(
    pos: Tensor,
    cloud: Tensor,
    query_pos: Tensor,
    query_cloud: Tensor,
    radius: float,
    k: int,
    num_clouds: int,
) -> Tensor:
    r"""`[source, target]` edges from the $k$ nearest points of `pos` within `radius` of every query point, within
    each cloud."""
    row, col = knn(pos, query_pos, k=k, batch_x=cloud, batch_y=query_cloud, batch_size=num_clouds)
    within = torch.linalg.norm(query_pos[row] - pos[col], dim=-1) < radius
    return torch.stack([col[within], row[within]], dim=0)


class PredatorEncoder(nn.Module):
    r"""KPConv encoder of Predator: a stem stage at the input resolution, then grid-subsampled stages.

    The stem stage is a `KPConvBlock` followed by `depths[0]` `KPResidualBlock`s; every further stage grid-subsamples
    the points, then runs a strided residual block and `depths[i]` residual blocks at the doubled radius. Every layer
    is an instance normalization without affine parameters and a leaky ReLU, with no bias. Neighborhoods are the
    `max_num_neighbors` nearest points within each stage's radius, so the clouds of a batch never mix.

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

    Inputs:
        x: Point features of shape $(N, \text{in\_channels})$.
        pos: Point coordinates of shape $(N, 3)$.
        cloud: Index of the cloud every point belongs to, shape $(N,)$, sorted; the neighborhoods stay within it.
        batch: Index of the group every point is normalized with, shape $(N,)$.

    Outputs:
        One `FeaturesDict` per stage, holding `x`, `pos` and the `cloud` index as `batch`, and the normalization
        group of the points of each stage.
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
    ) -> None:
        super().__init__()
        num_stages = len(encoder_channels)
        if len(depths) != num_stages or len(voxel_sizes) != num_stages - 1:
            raise ValueError("Expected one depth per stage and one voxel size per stage transition.")
        if len(radii) != num_stages or len(kp_sigma) != num_stages or len(max_num_neighbors) != num_stages:
            raise ValueError("Expected `radii`, `kp_sigma` and `max_num_neighbors` to match `encoder_channels`.")

        self.encoder_channels = tuple(encoder_channels)
        self.radii = tuple(radii)
        self.max_num_neighbors = tuple(max_num_neighbors)
        self.pools = nn.ModuleList([VoxelGridPool(grid_size=size, reduce="max") for size in voxel_sizes])

        def residual(in_channels: int, out_channels: int, stage: int, strided: bool = False) -> KPResidualBlock:
            return KPResidualBlock(
                spatial_dim=3,
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                kp_radius=radii[stage],
                kp_sigma=kp_sigma[stage],
                strided=strided,
                act="leaky_relu",
                act_kwargs={"negative_slope": 0.1},
                norm="instance_norm",
                bias=False,
                normalize_by_positive_neighbors=True,
                max_num_neighbors=max_num_neighbors[stage] if strided else None,
            )

        stem = KPConvBlock(
            spatial_dim=3,
            in_channels=in_channels,
            out_channels=stem_channels,
            kernel_size=kernel_size,
            kp_radius=radii[0],
            kp_sigma=kp_sigma[0],
            act="leaky_relu",
            act_kwargs={"negative_slope": 0.1},
            norm="instance_norm",
            bias=False,
            normalize_by_positive_neighbors=True,
        )
        self.stages = nn.ModuleList()
        for i, (channels, depth) in enumerate(zip(encoder_channels, depths)):
            in_stage = stem_channels if i == 0 else encoder_channels[i - 1]
            blocks: List[nn.Module] = [stem] if i == 0 else [residual(in_stage, in_stage, i - 1, strided=True)]
            blocks += [residual(in_stage if j == 0 else channels, channels, i) for j in range(depth)]
            self.stages.append(nn.ModuleList(blocks))

    def forward(self, x: Tensor, pos: Tensor, cloud: Tensor, batch: Tensor) -> Tuple[List[FeaturesDict], List[Tensor]]:
        num_clouds = int(cloud.max()) + 1
        batch_size = int(batch.max()) + 1
        stages: List[FeaturesDict] = []
        groups: List[Tensor] = []
        for i, modules in enumerate(self.stages):
            assert isinstance(modules, nn.ModuleList)
            blocks = list(modules)
            if i > 0:
                prev_pos, prev_cloud, prev_batch = pos, cloud, batch
                _, pos, cloud, inverse = self.pools[i - 1](pos, pos, cloud, return_inverse=True, batch_size=num_clouds)
                batch = torch.zeros_like(cloud).scatter_(0, inverse, prev_batch)
                edge_index = _radius_neighbors(
                    prev_pos,
                    prev_cloud,
                    pos,
                    cloud,
                    self.radii[i - 1],
                    self.max_num_neighbors[i - 1],
                    num_clouds,
                )
                x = blocks.pop(0)(x, (prev_pos, pos), edge_index, (prev_batch, batch), batch_size)

            edge_index = _radius_neighbors(pos, cloud, pos, cloud, self.radii[i], self.max_num_neighbors[i], num_clouds)
            for block in blocks:
                x = block(x, pos, edge_index, batch, batch_size)
            stages.append({"x": x, "pos": pos, "batch": cloud})
            groups.append(batch)
        return stages, groups


class EdgeConvBlock(nn.Module):
    r"""Two edge convolutions over the $k$ nearest points of every point, fused by a linear layer: the self layer of
    Predator's overlap attention.

    Each edge convolution maps $[x_i, x_j - x_i]$ over the $k$ neighbors $j$ of $i$ (its nearest points, itself
    excluded) through a linear layer, an instance normalization over the edges of the cloud and a leaky ReLU of slope
    0.2, then takes the maximum over the neighbors; the input, the first and the second outputs are concatenated and
    mixed back to `channels` by a linear layer, an instance normalization over the points of the cloud and a leaky
    ReLU. The normalizations have no affine parameters and the linear layers no bias. A cloud of $k$ points or fewer
    uses all its other points as neighbors.

    Args:
        channels: Feature width $C$.
        k: Number of neighbors.

    Shape:
        - Input: $(N, C)$ features, $(N, 3)$ positions, the $(N,)$ cloud index, sorted, and the number of clouds;
          every cloud holds at least two points.
        - Output: $(N, C)$.
    """

    def __init__(self, channels: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.lin1 = nn.Linear(2 * channels, channels, bias=False)
        self.norm1 = create_norm("instance_norm", channels) or nn.Identity()
        self.lin2 = nn.Linear(2 * channels, 2 * channels, bias=False)
        self.norm2 = create_norm("instance_norm", 2 * channels) or nn.Identity()
        self.lin3 = nn.Linear(4 * channels, channels, bias=False)
        self.norm3 = create_norm("instance_norm", channels) or nn.Identity()

    def edge_conv(
        self,
        x: Tensor,
        table: Tensor,
        valid: Tensor,
        lin: nn.Module,
        norm: nn.Module,
        batch: Tensor,
        size: int,
    ) -> Tensor:
        center = x.unsqueeze(1).expand(-1, table.size(1), -1)
        edges = lin(torch.cat([center, gather_neighbors(x, table) - center], dim=2))  # (N, k, C')
        edge_batch = batch.unsqueeze(1).expand_as(table)[valid]
        activated = F.leaky_relu(norm(edges[valid], edge_batch, size), negative_slope=0.2)
        return edges.new_full(edges.shape, float("-inf")).index_put_((valid,), activated).amax(dim=1)

    def forward(self, x: Tensor, pos: Tensor, batch: Tensor, batch_size: int) -> Tensor:
        query, neighbor = knn(pos, pos, self.k + 1, batch_x=batch, batch_y=batch, batch_size=batch_size)
        table, _ = dense_neighbors(torch.stack([neighbor, query]), pos.size(0), pos.size(0), self.k + 1)
        valid = table < pos.size(0)
        distances = torch.linalg.norm(gather_neighbors(pos, table) - pos.unsqueeze(1), dim=2).masked_fill(~valid, 1e12)
        # Closest first, the point itself heading its row; it is dropped.
        order = distances.argsort(dim=1, stable=True)[:, 1:]
        table, valid = table.gather(1, order), valid.gather(1, order)
        x1 = self.edge_conv(x, table, valid, self.lin1, self.norm1, batch, batch_size)
        x2 = self.edge_conv(x1, table, valid, self.lin2, self.norm2, batch, batch_size)
        out = self.norm3(self.lin3(torch.cat([x, x1, x2], dim=1)), batch, batch_size)
        return F.leaky_relu(out, negative_slope=0.2)


class CrossAttentionBlock(nn.Module):
    r"""Cross-attention update of Predator's overlap attention: multi-head attention from the points of a cloud to
    the points of the other cloud of its pair, then a two-layer `MLP` on the features and the attended message.

    The block returns the update; the caller adds it to the features. The `MLP` normalizes its hidden layer by an
    instance normalization over the points of each cloud.

    Args:
        channels: Feature width $C$, a multiple of `num_heads`.
        num_heads: Number of attention heads.

    Shape:
        - Input: $(N, C)$ query features and their $(N,)$ pair index, $(M, C)$ features of the other clouds and their
          $(M,)$ pair index, both sorted, and the number of pairs.
        - Output: $(N, C)$.
    """

    def __init__(self, channels: int, num_heads: int) -> None:
        super().__init__()
        self.attention = GeometricAttention(channels, num_heads)
        self.proj = nn.Linear(channels, channels)
        self.mlp = MLP([2 * channels, 2 * channels, channels], act="relu", norm="instance_norm", plain_last=True)

    def forward(self, x: Tensor, batch: Tensor, memory: Tensor, memory_batch: Tensor, batch_size: int) -> Tensor:
        query, query_mask = to_dense_batch(x, batch, batch_size=batch_size)
        memory_dense, memory_mask = to_dense_batch(memory, memory_batch, batch_size=batch_size)
        message = self.attention(query, memory_dense, memory_dense, key_mask=memory_mask)
        message = self.proj(message)[query_mask]
        return self.mlp(torch.cat([x, message], dim=1), batch, batch_size)


class OverlapAttention(nn.Module):
    r"""Overlap attention module of Predator: `EdgeConvBlock` self layers within each cloud and residual
    `CrossAttentionBlock` layers between the two clouds of a pair, in the order of `layers`.

    A cross layer updates the source features from the reference ones, then the reference features from the updated
    source ones.

    Args:
        channels: Feature width $C$.
        num_heads: Number of attention heads of the cross layers.
        k: Number of neighbors of the self layers.
        layers: Sequence of `"self"` and `"cross"` layers.

    Shape:
        - Input: $(N, C)$ source features, $(N, 3)$ positions and $(N,)$ pair index, the same for the $(M,)$ reference
          points, every index sorted, and the number of pairs.
        - Output: $(N, C)$ source and $(M, C)$ reference features.
    """

    def __init__(self, channels: int, num_heads: int, k: int, layers: Sequence[str]) -> None:
        super().__init__()
        unknown = sorted(set(layers) - {"self", "cross"})
        if unknown:
            raise ValueError(f"Unknown overlap attention layers {unknown}, expected 'self' or 'cross'.")

        self.layer_types = tuple(layers)
        self.layers = nn.ModuleList(
            [
                EdgeConvBlock(channels, k) if name == "self" else CrossAttentionBlock(channels, num_heads)
                for name in layers
            ]
        )

    def forward(
        self,
        src_x: Tensor,
        src_pos: Tensor,
        src_batch: Tensor,
        ref_x: Tensor,
        ref_pos: Tensor,
        ref_batch: Tensor,
        batch_size: int,
    ) -> Tuple[Tensor, Tensor]:
        for name, layer in zip(self.layer_types, self.layers):
            if name == "self":
                src_x = layer(src_x, src_pos, src_batch, batch_size)
                ref_x = layer(ref_x, ref_pos, ref_batch, batch_size)
            else:
                src_x = src_x + layer(src_x, src_batch, ref_x, ref_batch, batch_size)
                ref_x = ref_x + layer(ref_x, ref_batch, src_x, src_batch, batch_size)
        return src_x, ref_x


class PredatorDecoder(nn.Module):
    r"""Upsampling decoder of Predator: from the coarsest stage back to the input points.

    Every decoder stage copies the features of the nearest coarser point within the coarser stage's radius (zero
    when there is none), concatenates the encoder features of the finer stage and runs an `MLP` of the widths of
    `decoder_channels`, with an instance normalization per group and a leaky ReLU; the last layer of the last stage
    is a plain linear layer. No layer has a bias.

    Args:
        in_channels: Width of the coarsest features.
        skip_channels: Width of the encoder features of each stage but the coarsest, from the finest.
        decoder_channels: Widths of the layers of each decoder stage, from the coarsest.
        radii: Neighborhood radius of each encoder stage.

    Shape:
        - Input: $(N_c, C_\text{in})$ coarsest features, the encoder stages and their normalization groups, and the
          number of groups.
        - Output: $(N, C_\text{out})$ features of the finest stage.
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: Sequence[int],
        decoder_channels: Sequence[Sequence[int]],
        radii: Sequence[float],
    ) -> None:
        super().__init__()
        if len(decoder_channels) != len(skip_channels) or len(radii) != len(skip_channels) + 1:
            raise ValueError("Expected one decoder stage per encoder stage transition.")

        self.radii = tuple(radii)
        self.stages = nn.ModuleList()
        for i, channels in enumerate(decoder_channels):
            last = i == len(decoder_channels) - 1
            self.stages.append(
                MLP(
                    [in_channels + skip_channels[-1 - i], *channels],
                    act="leaky_relu",
                    act_kwargs={"negative_slope": 0.1},
                    norm="instance_norm",
                    bias=False,
                    plain_last=last,
                )
            )
            in_channels = channels[-1]

    def forward(self, x: Tensor, stages: List[FeaturesDict], groups: List[Tensor], num_groups: int) -> Tensor:
        num_clouds = int(stages[0]["batch"].max()) + 1
        for i, mlp in enumerate(self.stages):
            fine, coarse = stages[-2 - i], stages[-1 - i]
            edge_index = _radius_neighbors(
                coarse["pos"],
                coarse["batch"],
                fine["pos"],
                fine["batch"],
                self.radii[-1 - i],
                1,
                num_clouds,
            )
            nearest, _ = dense_neighbors(edge_index, x.size(0), fine["pos"].size(0), max_num_neighbors=1)
            upsampled = gather_neighbors(x, nearest).squeeze(1)
            x = mlp(torch.cat([upsampled, fine["x"]], dim=1), groups[-2 - i], num_groups)
        return x


class PredatorRegistration(RegistrationModel):
    r"""Predator for pairwise rigid registration of low-overlap point clouds, as described in the paper
    :arxiv: [PREDATOR: Registration of 3D Point Clouds with Low Overlap](https://arxiv.org/abs/2011.13005)
    by Shengyu Huang, Zan Gojcic, Mikhail Usvyatsov, Andreas Wieser, Konrad Schindler.

    A `PredatorEncoder` encodes the two clouds of every pair, normalized together; at the coarsest stage the
    `OverlapAttention` module exchanges information between them, and every coarse point gets an overlap score and a
    cross-overlap score, the soft nearest neighbor of its feature in the other cloud weighting that cloud's overlap
    scores. The `PredatorDecoder` upsamples the features and the two scores back to the input points, where it
    predicts a descriptor, an overlap probability and a matchability (saliency) probability for every point.
    `decode` samples `num_samples` points of each cloud with probability proportional to the product of the two
    probabilities, matches every sampled source point to the nearest sampled reference point in descriptor space,
    and fits the transform with `ops.registration.ransac_registration`.

    Note:
        The implementation is based on the original paper and the authors' code
        :github: [OverlapPredator](https://github.com/prs-eth/OverlapPredator).

    The arguments in the unit of the coordinates (`voxel_sizes`, `radii`, `kp_sigma`, `distance_threshold`) and the
    neighbor limits calibrated on the training data have no default; the registered checkpoints set them, and expect
    the density of their training data: the 3DMatch weights take fragments voxelized at 2.5 cm, as `ThreeDMatch`
    returns them, and the KITTI weights register their 30 cm `Voxelize`.

    Args:
        in_channels: Number of input feature channels; the registered checkpoints read a constant feature.
        voxel_sizes: Grid size of each encoder subsampling.
        radii: Neighborhood radius of each encoder stage.
        kp_sigma: Kernel extent of each encoder stage.
        max_num_neighbors: Neighbor limit of each encoder stage.
        distance_threshold: Inlier distance of the RANSAC of `decode`.
        stem_channels: Output width of the encoder stem.
        encoder_channels: Output width of each encoder stage.
        depths: Number of non-strided residual blocks of each encoder stage.
        decoder_channels: Widths of the layers of each decoder stage, from the coarsest; the last width is the
            descriptor width plus the two score channels.
        kernel_size: Number of kernel points of every convolution.
        embed_dim: Feature width of the overlap attention.
        num_heads: Number of attention heads of the cross-attention layers.
        k: Number of neighbors of the self layers of the overlap attention.
        layers: Sequence of `"self"` and `"cross"` layers of the overlap attention.
        num_samples: Number of points of each cloud sampled by `decode`.
        ransac_sample_size: Number of correspondences of a RANSAC hypothesis.
        max_iterations: Number of RANSAC hypotheses drawn.
        max_validations: Number of hypotheses passing the checks after which RANSAC stops.
    """

    def __init__(
        self,
        in_channels: int = 1,
        *,
        voxel_sizes: Sequence[float],
        radii: Sequence[float],
        kp_sigma: Sequence[float],
        max_num_neighbors: Sequence[int],
        distance_threshold: float,
        stem_channels: int = 64,
        encoder_channels: Sequence[int] = (128, 256, 512, 1024),
        depths: Sequence[int] = (1, 2, 2, 2),
        decoder_channels: Sequence[Sequence[int]] = ((129,), (64,), (34,)),
        kernel_size: int = 15,
        embed_dim: int = 256,
        num_heads: int = 4,
        k: int = 10,
        layers: Sequence[str] = ("self", "cross", "self"),
        num_samples: int = 5000,
        ransac_sample_size: int = 3,
        max_iterations: int = 50000,
        max_validations: int = 1000,
    ) -> None:
        super().__init__(in_channels)
        self.voxel_sizes = tuple(voxel_sizes)
        self.radii = tuple(radii)
        self.kp_sigma = tuple(kp_sigma)
        self.max_num_neighbors = tuple(max_num_neighbors)
        self.distance_threshold = distance_threshold
        self.stem_channels = stem_channels
        self.encoder_channels = tuple(encoder_channels)
        self.depths = tuple(depths)
        self.decoder_channels = tuple(tuple(channels) for channels in decoder_channels)
        self.kernel_size = kernel_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.k = k
        self.layers = tuple(layers)
        self.num_samples = num_samples
        self.ransac_sample_size = ransac_sample_size
        self.max_iterations = max_iterations
        self.max_validations = max_validations

        self.encoder = self.configure_encoder()
        self.bottleneck = nn.Linear(self.encoder_channels[-1], embed_dim)
        self.overlap_attention = OverlapAttention(embed_dim, num_heads, k, layers)
        self.proj_feats = nn.Linear(embed_dim, embed_dim)
        self.proj_score = nn.Linear(embed_dim, 1)
        # The temperature of the cross-overlap score is exp(log_temperature) + 0.03.
        self.log_temperature = nn.Parameter(torch.tensor(-5.0))
        self.decoder = self.configure_decoder()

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

    def configure_decoder(self) -> PredatorDecoder:
        """Build the `PredatorDecoder` from the attended coarse features and their two scores."""
        return PredatorDecoder(self.embed_dim + 2, self.encoder_channels[:-1], self.decoder_channels, self.radii)

    @property
    def num_features(self) -> int:
        """Width $C$ of the point descriptors."""
        return self.decoder_channels[-1][-1] - 2

    def forward_features(
        self,
        x: OptTensor,
        pos: Tensor,
        batch: Tensor,
        ref_x: OptTensor,
        ref_pos: Tensor,
        ref_batch: Tensor,
    ) -> Tuple[List[FeaturesDict], List[Tensor]]:
        r"""Run the encoder on the source and reference clouds of the batch.

        Args:
            x: Source features of shape $(N, C)$; `None` uses a constant feature of `in_channels` ones.
            pos: Source coordinates of shape $(N, 3)$.
            batch: Pair index of every source point, shape $(N,)$, sorted.
            ref_x: Reference features of shape $(M, C)$, or `None`.
            ref_pos: Reference coordinates of shape $(M, 3)$.
            ref_batch: Pair index of every reference point, shape $(M,)$, sorted.

        Returns:
            The encoder stages of the $2B$ clouds packed together, the sources first ($0 \ldots B-1$) then the
            references ($B \ldots 2B-1$), each a `FeaturesDict` holding `x`, `pos` and that cloud index as `batch`,
            and the pair index of the points of every stage.
        """
        batch_size = int(batch.max()) + 1 if batch.numel() else 0
        if x is None:
            x = pos.new_ones(pos.size(0), self.in_channels)
        if ref_x is None:
            ref_x = ref_pos.new_ones(ref_pos.size(0), self.in_channels)

        cloud = torch.cat([batch, ref_batch + batch_size])
        pair = torch.cat([batch, ref_batch])
        return self.encoder(torch.cat([x, ref_x]), torch.cat([pos, ref_pos]), cloud, pair)

    def forward_head(self, stages: List[FeaturesDict], groups: List[Tensor]) -> PredatorOutput:
        r"""Attend the coarse features of the two clouds, score their overlap, and decode the point descriptors and
        scores.

        Args:
            stages: Encoder stages of the $2B$ packed clouds, from `forward_features`.
            groups: Pair index of the points of every stage, from `forward_features`.

        Returns:
            The `PredatorOutput` of the batch.
        """
        coarse = stages[-1]
        cloud = coarse["batch"]
        num_clouds = int(stages[0]["batch"].max()) + 1
        batch_size = num_clouds // 2
        # The stages are sorted by cloud, the sources first.
        num_src = int((cloud < batch_size).sum())
        src_pos, ref_pos = coarse["pos"][:num_src], coarse["pos"][num_src:]
        src_batch, ref_batch = cloud[:num_src], cloud[num_src:] - batch_size

        x = self.bottleneck(coarse["x"])
        src_x, ref_x = self.overlap_attention(
            x[:num_src], src_pos, src_batch, x[num_src:], ref_pos, ref_batch, batch_size
        )
        x = self.proj_feats(torch.cat([src_x, ref_x]))
        scores = self.proj_score(x)

        feats, src_scores, ref_scores = F.normalize(x, p=2, dim=1), scores[:num_src], scores[num_src:]
        src_feats, src_mask = to_dense_batch(feats[:num_src], src_batch, batch_size=batch_size)
        ref_feats, ref_mask = to_dense_batch(feats[num_src:], ref_batch, batch_size=batch_size)
        temperature = torch.exp(self.log_temperature) + 0.03
        similarity = torch.einsum("bnc,bmc->bnm", src_feats, ref_feats) / temperature
        src_cross = torch.einsum(
            "bnm,bm->bn",
            similarity.masked_fill(~ref_mask.unsqueeze(1), float("-inf")).softmax(dim=2).nan_to_num(),
            to_dense_batch(ref_scores.squeeze(1), ref_batch, batch_size=batch_size)[0],
        )[src_mask]
        ref_cross = torch.einsum(
            "bnm,bn->bm",
            similarity.masked_fill(~src_mask.unsqueeze(2), float("-inf")).softmax(dim=1).nan_to_num(),
            to_dense_batch(src_scores.squeeze(1), src_batch, batch_size=batch_size)[0],
        )[ref_mask]

        latent = torch.cat([scores, torch.cat([src_cross, ref_cross]).unsqueeze(1), x], dim=1)
        out = self.decoder(latent, stages, groups, batch_size)

        fine = stages[0]
        fine_src = fine["batch"] < batch_size
        descriptors = F.normalize(out[:, : self.num_features], p=2, dim=1)
        overlap, saliency = torch.sigmoid(out[:, self.num_features]), torch.sigmoid(out[:, self.num_features + 1])
        return {
            "src_pos": fine["pos"][fine_src],
            "src_batch": fine["batch"][fine_src],
            "src_feats": descriptors[fine_src],
            "src_overlap": overlap[fine_src],
            "src_saliency": saliency[fine_src],
            "ref_pos": fine["pos"][~fine_src],
            "ref_batch": fine["batch"][~fine_src] - batch_size,
            "ref_feats": descriptors[~fine_src],
            "ref_overlap": overlap[~fine_src],
            "ref_saliency": saliency[~fine_src],
        }

    def forward(
        self,
        x: OptTensor,
        pos: Tensor,
        batch: Tensor,
        ref_x: OptTensor,
        ref_pos: Tensor,
        ref_batch: Tensor,
    ) -> PredatorOutput:
        r"""Predict the descriptor, overlap and saliency of every point of a batch of source / reference pairs.

        Args:
            x: Source features of shape $(N, C)$; `None` uses a constant feature of `in_channels` ones.
            pos: Source coordinates of shape $(N, 3)$.
            batch: Pair index of every source point, shape $(N,)$, sorted.
            ref_x: Reference features of shape $(M, C)$, or `None`.
            ref_pos: Reference coordinates of shape $(M, 3)$.
            ref_batch: Pair index of every reference point, shape $(M,)$, sorted.

        Returns:
            The `PredatorOutput` of the batch, decoded into transforms by `decode`.
        """
        stages, groups = self.forward_features(x, pos, batch, ref_x, ref_pos, ref_batch)
        return self.forward_head(stages, groups)

    def sample_points(
        self, scores: Tensor, batch: Tensor, batch_size: int, generator: Optional[torch.Generator]
    ) -> Tensor:
        r"""Indices of `num_samples` points of every cloud drawn without replacement with probability proportional to
        `scores`, or of all its points when it has no more, sorted by cloud."""
        dense, mask = to_dense_batch(scores, batch, batch_size=batch_size)
        index, _ = to_dense_batch(torch.arange(scores.size(0), device=scores.device), batch, batch_size=batch_size)
        # Weighted sampling without replacement as the top keys log(p) + Gumbel noise (Efraimidis-Spirakis).
        uniform = torch.rand(dense.shape, generator=generator, device=dense.device).clamp(min=1e-20)
        keys = torch.log(dense) - torch.log(-torch.log(uniform))
        keys = keys.masked_fill(~mask, float("-inf"))
        num_samples = min(self.num_samples, dense.size(1))
        top = keys.topk(num_samples, dim=1).indices
        selected = mask.gather(1, top)
        return index.gather(1, top)[selected].sort().values

    @torch.no_grad()
    def decode(self, output: PredatorOutput, generator: Optional[torch.Generator] = None) -> Registration3D:
        r"""Estimate the transform of every pair by RANSAC on descriptor matches between sampled points.

        RANSAC runs on the nearest reference descriptor of every sampled source point; the returned correspondences
        are the mutual nearest descriptors among them.

        Args:
            output: The `forward` output of a batch.
            generator: Random generator of the point sampling and of RANSAC.

        Returns:
            A `Registration3D` with the `transform` $(B, 4, 4)$ of every pair and the mutual descriptor matches of the
            sampled points as `src_points`, `ref_points`, `scores` (the descriptor similarity) and `batch`.
        """
        src_batch, ref_batch = output["src_batch"], output["ref_batch"]
        batch_size = int(src_batch.max()) + 1 if src_batch.numel() else 0
        src_index = self.sample_points(output["src_overlap"] * output["src_saliency"], src_batch, batch_size, generator)
        ref_index = self.sample_points(output["ref_overlap"] * output["ref_saliency"], ref_batch, batch_size, generator)
        src_points, src_feats, src_batch = (
            output["src_pos"][src_index],
            output["src_feats"][src_index],
            src_batch[src_index],
        )
        ref_points, ref_feats, ref_batch = (
            output["ref_pos"][ref_index],
            output["ref_feats"][ref_index],
            ref_batch[ref_index],
        )

        correspondences = knn(ref_feats, src_feats, k=1, batch_x=ref_batch, batch_y=src_batch, batch_size=batch_size)
        transform = ransac_registration(
            src_points,
            ref_points,
            correspondences,
            self.distance_threshold,
            sample_size=self.ransac_sample_size,
            max_iterations=self.max_iterations,
            max_validations=self.max_validations,
            batch=src_batch,
            ref_batch=ref_batch,
            batch_size=batch_size,
            generator=generator,
        )
        src_corr, ref_corr = correspondences
        ref_nearest, src_nearest = knn(
            src_feats, ref_feats, k=1, batch_x=src_batch, batch_y=ref_batch, batch_size=batch_size
        )
        nearest_src = torch.full_like(ref_batch, -1).index_copy_(0, ref_nearest, src_nearest)  # of every reference
        mutual = nearest_src[ref_corr] == src_corr
        src_corr, ref_corr = src_corr[mutual], ref_corr[mutual]
        return {
            "transform": transform,
            "src_points": src_points[src_corr],
            "ref_points": ref_points[ref_corr],
            "scores": (src_feats[src_corr] * ref_feats[ref_corr]).sum(dim=1),
            "batch": src_batch[src_corr],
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
    "predator.3dmatch.prs-eth",
    task="registration",
    input_keys=_REGISTRATION_INPUT_KEYS,
    transform=T.Compose(
        [
            T.RandomSample(keys=DataKeys.POS, num_samples=30000, allow_fewer=True),
            T.RandomSample(keys=DataKeys.REF_POS, num_samples=30000, allow_fewer=True),
        ]
    ),
    weights=WeightsDict(
        url="hf://torch-pointcloud/predator.3dmatch.prs-eth/resolve/0000000000000000000000000000000000000000/model.safetensors",
        dataset="3dmatch",
        metrics={
            "RR": 88.40,
            "FMR": 96.65,
            "IR": 58.03,
            "3DLoMatch/RR": 59.20,
            "3DLoMatch/FMR": 78.93,
            "3DLoMatch/IR": 26.68,
        },
        author="prs-eth",
        license="MIT",
    ),
    hparams=dict(
        in_channels=1,
        stem_channels=64,
        encoder_channels=[128, 256, 512, 1024],
        depths=[1, 2, 2, 2],
        decoder_channels=[[129], [64], [34]],
        voxel_sizes=[0.05, 0.1, 0.2],
        radii=[0.0625, 0.125, 0.25, 0.5],
        kp_sigma=[0.05, 0.1, 0.2, 0.4],
        max_num_neighbors=[38, 36, 36, 38],
        num_samples=5000,
        distance_threshold=0.05,
        ransac_sample_size=3,
    ),
)
def predator_3dmatch(**hparams: Any) -> PredatorRegistration:
    return PredatorRegistration(**hparams)


@register_model(
    "predator.kitti.prs-eth",
    task="registration",
    input_keys=_REGISTRATION_INPUT_KEYS,
    transform=T.Compose(
        [
            T.Voxelize(pos_key=DataKeys.POS, pos_reduce="mean", size=0.3, origin="min"),
            T.Voxelize(pos_key=DataKeys.REF_POS, pos_reduce="mean", size=0.3, origin="min"),
        ]
    ),
    weights=WeightsDict(
        url="hf://torch-pointcloud/predator.kitti.prs-eth/resolve/0000000000000000000000000000000000000000/model.safetensors",
        dataset="kitti",
        metrics={"RR": 99.82, "RRE": 0.283, "RTE": 6.76},
        author="prs-eth",
        license="MIT",
    ),
    hparams=dict(
        in_channels=1,
        stem_channels=128,
        encoder_channels=[256, 512, 1024, 2048],
        depths=[1, 2, 2, 2],
        decoder_channels=[[129], [64], [34]],
        voxel_sizes=[0.6, 1.2, 2.4],
        radii=[1.275, 2.55, 5.1, 10.2],
        kp_sigma=[0.6, 1.2, 2.4, 4.8],
        max_num_neighbors=[51, 62, 71, 76],
        num_samples=5000,
        distance_threshold=0.3,
        ransac_sample_size=4,
    ),
)
def predator_kitti(**hparams: Any) -> PredatorRegistration:
    return PredatorRegistration(**hparams)


@register_model(
    "predator.modelnet40.prs-eth",
    task="registration",
    input_keys=_REGISTRATION_INPUT_KEYS,
    weights=WeightsDict(
        url="hf://torch-pointcloud/predator.modelnet40.prs-eth/resolve/0000000000000000000000000000000000000000/model.safetensors",
        dataset="modelnet40",
        metrics={
            "RRE": 1.752,
            "RTE": 0.018,
            "RMSE": 0.018,
            "ModelLoNet/RRE": 4.994,
            "ModelLoNet/RTE": 0.131,
            "ModelLoNet/RMSE": 0.128,
        },
        author="prs-eth",
        license="MIT",
    ),
    hparams=dict(
        in_channels=1,
        stem_channels=256,
        encoder_channels=[512, 1024, 2048],
        depths=[2, 2, 2],
        decoder_channels=[[129, 129], [64, 98]],
        voxel_sizes=[0.12, 0.24],
        radii=[0.165, 0.33, 0.66],
        kp_sigma=[0.12, 0.24, 0.48],
        max_num_neighbors=[48, 40, 43],
        num_samples=450,
        distance_threshold=0.025,
        ransac_sample_size=3,
    ),
)
def predator_modelnet40(**hparams: Any) -> PredatorRegistration:
    return PredatorRegistration(**hparams)
