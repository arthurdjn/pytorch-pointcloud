"""SGIFormer semantic-guided and geometric-enhanced interleaving transformer for instance segmentation.

{{ paper("2407.11564") }}
"""

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple, TypedDict, Union

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import MLP
from torch_geometric.utils import scatter

import torch_pointcloud.transforms as T
from torch_pointcloud.datasets.scannet import SCANNET20_CLASSES, SCANNET200_CLASSES
from torch_pointcloud.layers import MaskedQueryDecoderLayer, PositionEmbeddingFourier
from torch_pointcloud.layers.norms import create_norm
from torch_pointcloud.models._base import InstanceSegmentationModel
from torch_pointcloud.models._registry import WeightsDict, register_model
from torch_pointcloud.models.spformer_unet import SPFormerUNetDecoder, SPFormerUNetEncoder
from torch_pointcloud.ops.mask import matrix_nms
from torch_pointcloud.ops.superpoint import point_mask_index, superpoint_pool
from torch_pointcloud.utils.conversion import ensure_tuple, ensure_tuple_size
from torch_pointcloud.utils.data import DataKeys, offset_index
from torch_pointcloud.utils.state_dict import transform_state_dict
from torch_pointcloud.utils.types import InstanceSegmentation3D

if TYPE_CHECKING:
    from spconv.pytorch import SparseConvTensor


class SGIFormerPrediction(TypedDict):
    r"""Predictions of one SGIFormer decoder layer for a batch of $B$ scenes, $Q$ queries and $S$ superpoints.

    Attributes:
        class_logits: Per-query class logits with a trailing no-object slot, shape $(B, Q, C + 1)$.
        mask_logits: Per-query mask logits over the superpoints of its scene, shape $(Q, S)$: column $s$ holds the
            logits of the $Q$ queries of the scene `superpoint_batch[s]`.
    """

    class_logits: Tensor
    mask_logits: Tensor


class SGIFormerOutput(SGIFormerPrediction):
    r"""Raw SGIFormer output: the last decoder layer's predictions, the earlier layers', the voxel predictions that
    place the queries and the superpoint layout.

    Attributes:
        voxel_class_logits: Per-voxel class logits with a trailing no-object slot, shape $(V, C + 1)$.
        voxel_offsets: Per-voxel offset to the center of its instance, shape $(V, 3)$.
        superpoint_index: Packed superpoint index of every input point, shape $(N,)$, in $[0, S)$.
        superpoint_batch: Scene index of every superpoint, shape $(S,)$, sorted.
        aux_outputs: Predictions of the initial queries and of every decoder layer but the last, in order.
    """

    voxel_class_logits: Tensor
    voxel_offsets: Tensor
    superpoint_index: Tensor
    superpoint_batch: Tensor
    aux_outputs: List[SGIFormerPrediction]


class SGIFormerSourceLayer(nn.Module):
    r"""SGIFormer source layer: the sources of each scene attend to its queries, then to each other.

    The counterpart of `MaskedQueryDecoderLayer` for decoders that update their sources (e.g. superpoint features)
    between two query updates. Both attentions are post-normalized residuals; the position embedding of the sources is
    added to the attention queries, and to the self-attention keys.

    Args:
        embed_dim: Source and query embedding dimension.
        num_heads: Number of attention heads.
        dropout: Dropout probability of the attention weights and of every residual.

    Shape:
        - Input: the sources $(S_b, D)$ and their position embeddings $(S_b, D)$ of each scene, and the queries
          $(B, Q, D)$.
        - Output: the refined sources $(S_b, D)$ of each scene.

    Example:
        ```pycon
        >>> import torch
        >>> from torch_pointcloud.models.sgiformer import SGIFormerSourceLayer
        >>> layer = SGIFormerSourceLayer(16, num_heads=2)
        >>> sources = [torch.randn(7, 16), torch.randn(4, 16)]
        >>> pos = [torch.randn(7, 16), torch.randn(4, 16)]
        >>> [source.shape for source in layer(sources, pos, torch.randn(2, 5, 16))]
        [torch.Size([7, 16]), torch.Size([4, 16])]

        ```
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm0 = nn.LayerNorm(embed_dim)
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, sources: Sequence[Tensor], pos: Sequence[Tensor], queries: Tensor) -> List[Tensor]:
        refined = []
        for query, source, pos_embed in zip(queries, sources, pos, strict=True):
            target = (source + pos_embed)[None]
            out = self.cross_attn(target, query[None], query[None], need_weights=False)[0]
            source = self.norm0(self.dropout(out[0]) + source)

            target = (source + pos_embed)[None]
            out = self.self_attn(target, target, source[None], need_weights=False)[0]
            refined.append(self.norm1(self.dropout(out[0]) + source))
        return refined


class SGIFormerQueryDecoder(nn.Module):
    r"""SGIFormer query decoder: voxel-sampled and learned queries refined against superpoints that are refined too.

    Two voxel heads predict a class and an offset to the instance center for every voxel. The `sample_ratio` voxels
    of a scene with the highest class confidence (no-object excluded) are pooled into `num_sampled_queries` queries
    by a learned softmax weighting, and `num_learned_queries` learned queries follow them. The superpoint positions
    are the mean of the shifted voxel positions of their points, embedded with Fourier features normalized to the
    scene's extent. Every layer refines the queries with a `MaskedQueryDecoderLayer` whose sources are the
    superpoint features plus their position embedding, then refines the superpoint features against the new
    queries with a `SGIFormerSourceLayer`. The queries before the first layer and after every layer predict
    class logits and mask logits, the dot product of the normalized query with mask embeddings projected once from
    the initial superpoint features. Each layer's cross-attention is restricted to the superpoints the previous
    prediction's mask covers (sigmoid $\geq 0.5$), or to all of them when it covers none.

    Args:
        in_channels: Width of the voxel and superpoint features.
        num_classes: Number of instance classes; the class heads add a no-object slot.
        num_sampled_queries: Number of queries pooled from the voxels of a scene.
        num_learned_queries: Number of learned queries.
        sample_ratio: Fraction of the voxels of a scene the sampled queries are pooled from.
        embed_dim: Query embedding dimension.
        num_layers: Number of decoder layers.
        num_heads: Number of attention heads.
        mlp_dim: Hidden width of the feed-forward blocks.
        dropout: Dropout probability.
        act: Activation of the feed-forward blocks.
        norm: Normalization of the voxel heads, passed to `create_norm`.
        norm_kwargs: Extra keyword arguments for the normalization of the voxel heads (e.g. `eps`, `momentum`).

    Shape:
        - Input: voxel features $(V, C)$, positions $(V, 3)$ and scene index $(V,)$, superpoint features $(S, C)$, the
          packed superpoint $(N,)$ and voxel $(N,)$ of every point, and the scene index of every superpoint $(S,)$.
          Scene indices are sorted and contiguous ($0 \ldots B - 1$).
        - Output: the predictions after every layer (see `SGIFormerPrediction`), the voxel class logits $(V, C + 1)$
          and the voxel offsets $(V, 3)$.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        *,
        num_sampled_queries: int,
        num_learned_queries: int,
        sample_ratio: float,
        embed_dim: int,
        num_layers: int,
        num_heads: int,
        mlp_dim: int,
        dropout: float = 0.0,
        act: Union[str, Callable, None] = "gelu",
        norm: Union[str, Callable, None] = "batch_norm",
        norm_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.sample_ratio = sample_ratio
        self.embed_dim = embed_dim
        self.head_norm = norm
        self.head_norm_kwargs = norm_kwargs
        self.voxel_class_head = self.configure_voxel_class_head()
        self.voxel_offset_head = MLP(
            [in_channels, in_channels, 3],
            act="relu",
            norm=create_norm(norm, in_channels, **(norm_kwargs or {})),
        )
        self.voxel_proj = nn.Sequential(nn.Linear(in_channels, embed_dim), nn.LayerNorm(embed_dim), nn.ReLU())
        self.query_sample_proj = nn.Sequential(
            nn.Linear(embed_dim, num_sampled_queries), nn.LayerNorm(num_sampled_queries), nn.ReLU()
        )
        self.query_embed = nn.Embedding(num_learned_queries, embed_dim)
        self.input_proj = nn.Sequential(nn.Linear(in_channels, embed_dim), nn.LayerNorm(embed_dim), nn.ReLU())
        self.mask_proj = MLP([embed_dim, embed_dim], act="relu", norm=None, plain_last=False)
        self.pos_embedding = PositionEmbeddingFourier(embed_dim)
        self.layers = nn.ModuleList(
            [
                MaskedQueryDecoderLayer(embed_dim, num_heads, mlp_dim, dropout=dropout, act=act)
                for _ in range(num_layers)
            ]
        )
        self.superpoint_layers = nn.ModuleList(
            [SGIFormerSourceLayer(embed_dim, num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.class_head = self.configure_class_head()

    def configure_voxel_class_head(self) -> nn.Module:
        """Build the voxel class head for the current `num_classes`, with the trailing no-object slot."""
        return MLP(
            [self.in_channels, self.in_channels, self.num_classes + 1],
            act="relu",
            norm=create_norm(self.head_norm, self.in_channels, **(self.head_norm_kwargs or {})),
        )

    def configure_class_head(self) -> nn.Module:
        """Build the query class head for the current `num_classes`, with the trailing no-object slot."""
        return MLP([self.embed_dim, self.embed_dim, self.num_classes + 1], act="relu", norm=None)

    def reset_classifier(self, num_classes: int) -> None:
        """Rebuild the voxel and query class heads for `num_classes` classes, keeping the mask and offset branches."""
        self.num_classes = num_classes
        self.voxel_class_head = self.configure_voxel_class_head()
        self.class_head = self.configure_class_head()

    def sample_queries(self, x: Tensor, voxel_class_logits: Tensor, batch: Tensor) -> Tensor:
        r"""Pool the queries of every scene from its most confident voxels, followed by the learned queries.

        Args:
            x: Voxel features, shape $(V, C)$.
            voxel_class_logits: Voxel class logits with the no-object slot last, shape $(V, C + 1)$.
            batch: Scene index of every voxel, shape $(V,)$, sorted.

        Returns:
            The queries of every scene, shape $(B, Q, D)$.
        """
        sizes = torch.bincount(batch).tolist()
        confidence = voxel_class_logits.softmax(dim=-1)[:, :-1].max(dim=-1).values
        features = self.voxel_proj(x)
        queries = []
        for scene_confidence, scene_features in zip(confidence.split(sizes), features.split(sizes)):
            index = scene_confidence.topk(int(self.sample_ratio * scene_confidence.numel()), sorted=False).indices
            selected = scene_features[index]
            weights = self.query_sample_proj(selected).T.softmax(dim=-1)
            queries.append(torch.cat([weights @ selected, self.query_embed.weight]))
        return torch.stack(queries)

    def predict(self, queries: Tensor, mask_features: Sequence[Tensor]) -> Tuple[SGIFormerPrediction, List[Tensor]]:
        r"""Predict classes and masks from the queries, and the attention masks of the next layer.

        Args:
            queries: Query embeddings, shape $(B, Q, D)$.
            mask_features: Mask embeddings of each scene's superpoints, shapes $(S_b, D)$.

        Returns:
            The `SGIFormerPrediction` and the per-scene attention masks $(Q, S_b)$.
        """
        queries = self.norm(queries)
        mask_logits = [torch.einsum("nd,md->nm", query, features) for query, features in zip(queries, mask_features)]
        attn_masks = [logits.detach().sigmoid() < 0.5 for logits in mask_logits]
        prediction: SGIFormerPrediction = {
            "class_logits": self.class_head(queries),
            "mask_logits": torch.cat(mask_logits, dim=1),
        }
        return prediction, attn_masks

    def forward(
        self,
        x: Tensor,
        pos: Tensor,
        batch: Tensor,
        superpoint_x: Tensor,
        superpoint_index: Tensor,
        superpoint_batch: Tensor,
        inverse: Tensor,
    ) -> Tuple[List[SGIFormerPrediction], Tensor, Tensor]:
        voxel_class_logits = self.voxel_class_head(x)
        voxel_offsets = self.voxel_offset_head(x)
        queries = self.sample_queries(x, voxel_class_logits, batch)

        num_superpoints = superpoint_batch.numel()
        superpoint_pos = scatter(
            (pos + voxel_offsets)[inverse],
            superpoint_index,
            dim=0,
            dim_size=num_superpoints,
            reduce="mean",
        )
        lo = scatter(superpoint_pos, superpoint_batch, dim=0, reduce="min")[superpoint_batch]
        hi = scatter(superpoint_pos, superpoint_batch, dim=0, reduce="max")[superpoint_batch]
        sizes = torch.bincount(superpoint_batch).tolist()
        pos_embeds = self.pos_embedding(superpoint_pos, (lo, hi)).split(sizes)
        features = self.input_proj(superpoint_x)
        mask_features = self.mask_proj(features).split(sizes)
        scene_features: Sequence[Tensor] = features.split(sizes)

        prediction, attn_masks = self.predict(queries, mask_features)
        predictions = [prediction]
        for layer, superpoint_layer in zip(self.layers, self.superpoint_layers):
            sources = [features + pos_embed for features, pos_embed in zip(scene_features, pos_embeds)]
            queries = layer(queries, sources, attn_masks)
            scene_features = superpoint_layer(scene_features, pos_embeds, queries)
            prediction, attn_masks = self.predict(queries, mask_features)
            predictions.append(prediction)
        return predictions, voxel_class_logits, voxel_offsets


class SGIFormerInstanceSegmentation(InstanceSegmentationModel):
    r"""SGIFormer: semantic-guided and geometric-enhanced interleaving transformer for 3D instance segmentation.

    Reference: :github: [RayYoh/SGIFormer](https://github.com/RayYoh/SGIFormer).
    The SPFormer sparse U-Net (`SPFormerUNetEncoder` and `SPFormerUNetDecoder`) encodes the voxels; the voxel
    features are gathered back to the points and averaged over each superpoint. A [`SGIFormerQueryDecoder`](#)
    places queries from the voxels its semantic head is most confident about and refines them against the
    superpoints, which it refines in turn. `decode` keeps the `num_instances` best (query, class) pairs of every
    scene, rescores them with matrix NMS and expands the masks to the points.

    `forward` takes the voxelized scenes (`x`, their positions `pos`, `pos_grid` and the voxel `batch`) and three
    per-point tensors: `superpoint`, the superpoint id of every point within its scene (any integer ids), `inverse`,
    the voxel row of every point within its scene, and `batch_inverse`, the scene of every point. Collating with
    `cat_keys=[DataKeys.INVERSE]` produces `batch_inverse`. Scene indices are contiguous, $0 \ldots B - 1$, as `collate`
    emits them. `pos` is in the units the checkpoint was trained with (meters for the registered ones); the superpoint
    position embedding normalizes it to each scene's extent.

    Any over-segmentation of a scene into small groups of similar points can serve as `superpoint`. The registered
    checkpoints were trained on the mesh segments of ScanNet (`ScanNet(return_superpoint=True)`).

    Args:
        in_channels: Number of input voxel feature channels.
        num_classes: Number of instance classes.
        channels: Per-level U-Net channel widths, deepest level last.
        depths: Residual blocks per U-Net level; an `int` is broadcast to every level.
        stem_kernel_size: Kernel size of the submanifold stem convolution.
        spatial_padding: Padding (in voxels) added to the inferred spatial shape.
        act: U-Net activation passed to `create_act`.
        act_kwargs: Extra keyword arguments for the U-Net activation.
        norm: Normalization of the U-Net and the voxel heads, passed to `create_norm`.
        norm_kwargs: Extra keyword arguments for the U-Net normalization (e.g. `eps`, `momentum`).
        num_sampled_queries: Number of queries pooled from the voxels of a scene.
        num_learned_queries: Number of learned queries.
        sample_ratio: Fraction of the voxels of a scene the sampled queries are pooled from.
        embed_dim: Query embedding dimension.
        num_layers: Number of query decoder layers.
        num_heads: Number of attention heads.
        mlp_dim: Hidden width of the query decoder feed-forward blocks.
        dropout: Dropout probability of the query decoder.
        head_act: Activation of the query decoder feed-forward blocks.
        head_norm_kwargs: Extra keyword arguments for the normalization of the voxel heads (e.g. `eps`, `momentum`).
        num_instances: Number of (query, class) pairs `decode` keeps per scene.
        mask_threshold: Mask probability above which `decode` assigns a superpoint to an instance.

    Shape:
        - Input: voxel features $(V, \text{in\_channels})$, voxel positions $(V, 3)$, voxel grid coordinates $(V, 3)$,
          voxel batch $(V,)$, point superpoint ids $(N,)$, point-to-voxel `inverse` $(N,)$ and point batch $(N,)$.
        - Output: `SGIFormerOutput`, decoded by `decode` into sparse point masks (`InstanceSegmentation3D`).
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        *,
        channels: Sequence[int] = (32, 64, 96, 128, 160),
        depths: Union[int, Sequence[int]] = 2,
        stem_kernel_size: int = 3,
        spatial_padding: int = 96,
        act: Union[str, Callable, None] = "relu",
        act_kwargs: Optional[Dict[str, Any]] = None,
        norm: Union[str, Callable, None] = "batch_norm",
        norm_kwargs: Optional[Dict[str, Any]] = None,
        num_sampled_queries: int = 200,
        num_learned_queries: int = 200,
        sample_ratio: float = 0.4,
        embed_dim: int = 256,
        num_layers: int = 3,
        num_heads: int = 8,
        mlp_dim: int = 1024,
        dropout: float = 0.0,
        head_act: Union[str, Callable, None] = "gelu",
        head_norm_kwargs: Optional[Dict[str, Any]] = None,
        num_instances: int = 200,
        mask_threshold: float = 0.55,
    ) -> None:
        super().__init__(in_channels=in_channels, num_classes=num_classes)
        self.channels = ensure_tuple(channels)
        self.depths = ensure_tuple_size(depths, size=len(self.channels), extra_msg="`depths` must match `channels`.")
        self.stem_kernel_size = stem_kernel_size
        self.spatial_padding = spatial_padding
        self.act = act
        self.act_kwargs = act_kwargs
        self.norm = norm
        self.norm_kwargs = norm_kwargs
        self.num_sampled_queries = num_sampled_queries
        self.num_learned_queries = num_learned_queries
        self.sample_ratio = sample_ratio
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.dropout = dropout
        self.head_act = head_act
        self.head_norm_kwargs = head_norm_kwargs
        self.num_instances = num_instances
        self.mask_threshold = mask_threshold

        self.encoder = self.configure_encoder()
        self.decoder = self.configure_decoder()
        self.head = self.configure_head()

    def configure_encoder(self) -> SPFormerUNetEncoder:
        """Build the sparse encoder producing the bottleneck features and the per-stage skips."""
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
        """Build the sparse decoder upsampling the bottleneck back to the input voxels."""
        return SPFormerUNetDecoder(
            self.channels,
            self.depths,
            act=self.act,
            act_kwargs=self.act_kwargs,
            norm=self.norm,
            norm_kwargs=self.norm_kwargs,
        )

    def configure_head(self) -> SGIFormerQueryDecoder:
        """Build the query decoder predicting the instances from the voxel and superpoint features."""
        return SGIFormerQueryDecoder(
            self.num_features,
            self.num_classes,
            num_sampled_queries=self.num_sampled_queries,
            num_learned_queries=self.num_learned_queries,
            sample_ratio=self.sample_ratio,
            embed_dim=self.embed_dim,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            mlp_dim=self.mlp_dim,
            dropout=self.dropout,
            act=self.head_act,
            norm=self.norm,
            norm_kwargs=self.head_norm_kwargs,
        )

    @property
    def num_features(self) -> int:
        """Channel count $C$ of the voxel and superpoint features entering the query decoder."""
        return self.channels[0]

    def reset_classifier(self, num_classes: int) -> None:
        if num_classes < 1:
            raise ValueError(f"An instance segmentation model needs at least one class, got num_classes={num_classes}.")

        self.num_classes = num_classes
        self.head.reset_classifier(num_classes)

    def forward_features(
        self,
        x: Tensor,
        pos_grid: Tensor,
        batch: Tensor,
        superpoint: Tensor,
        inverse: Tensor,
        batch_inverse: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        r"""Encode the voxels and average their features over each superpoint.

        Args:
            x: Voxel features, shape $(V, C_\text{in})$.
            pos_grid: Voxel grid coordinates, shape $(V, 3)$.
            batch: Voxel batch index, shape $(V,)$.
            superpoint: Superpoint id of every point within its scene, shape $(N,)$.
            inverse: Voxel row of every point within its scene, shape $(N,)$.
            batch_inverse: Scene index of every point, shape $(N,)$.

        Returns:
            The voxel features $(V, C)$, the superpoint features $(S, C)$, the packed superpoint index of every point
            $(N,)$, the scene index of every superpoint $(S,)$, sorted, and the packed voxel index of every point
            $(N,)$.
        """
        bottleneck, skips = self.encoder(x, pos_grid, batch, return_intermediates=True)
        sparse_x: "SparseConvTensor" = self.decoder(bottleneck, skips)
        inverse = offset_index(inverse, batch_inverse, batch)
        voxel_x = sparse_x.features
        superpoint_x, superpoint_index, superpoint_batch = superpoint_pool(voxel_x[inverse], superpoint, batch_inverse)
        return voxel_x, superpoint_x, superpoint_index, superpoint_batch, inverse

    def forward_head(
        self,
        x: Tensor,
        pos: Tensor,
        batch: Tensor,
        superpoint_x: Tensor,
        superpoint_index: Tensor,
        superpoint_batch: Tensor,
        inverse: Tensor,
    ) -> SGIFormerOutput:
        r"""Predict the instance candidates of every scene from its voxel and superpoint features.

        Args:
            x: Voxel features, shape $(V, C)$.
            pos: Voxel positions, shape $(V, 3)$.
            batch: Voxel batch index, shape $(V,)$.
            superpoint_x: Superpoint features, shape $(S, C)$.
            superpoint_index: Packed superpoint index of every point, shape $(N,)$.
            superpoint_batch: Scene index of every superpoint, shape $(S,)$, sorted.
            inverse: Packed voxel index of every point, shape $(N,)$.

        Returns:
            The `SGIFormerOutput` of the batch.
        """
        predictions, voxel_class_logits, voxel_offsets = self.head(
            x,
            pos,
            batch,
            superpoint_x,
            superpoint_index,
            superpoint_batch,
            inverse,
        )
        *aux_outputs, last = predictions
        return {
            "class_logits": last["class_logits"],
            "mask_logits": last["mask_logits"],
            "voxel_class_logits": voxel_class_logits,
            "voxel_offsets": voxel_offsets,
            "superpoint_index": superpoint_index,
            "superpoint_batch": superpoint_batch,
            "aux_outputs": aux_outputs,
        }

    def forward(
        self,
        x: Tensor,
        pos: Tensor,
        pos_grid: Tensor,
        batch: Tensor,
        superpoint: Tensor,
        inverse: Tensor,
        batch_inverse: Tensor,
    ) -> SGIFormerOutput:
        voxel_x, superpoint_x, superpoint_index, superpoint_batch, inverse = self.forward_features(
            x,
            pos_grid,
            batch,
            superpoint,
            inverse,
            batch_inverse,
        )
        return self.forward_head(voxel_x, pos, batch, superpoint_x, superpoint_index, superpoint_batch, inverse)

    @torch.no_grad()
    def decode(self, output: SGIFormerOutput) -> InstanceSegmentation3D:
        r"""Decode the raw output into the `num_instances` best instance masks of every scene.

        Every (query, class) pair is scored by its class probability; the `num_instances` best pairs of a scene
        become instances. A score is multiplied by the mean mask probability over the superpoints with a positive
        logit, then decayed by linear matrix NMS (`ops.mask.matrix_nms`) on the mask probabilities. A mask keeps the
        superpoints whose probability exceeds `mask_threshold`.

        Args:
            output: The `forward` output.

        Returns:
            The packed instances: `mask_index` $(2, M)$, the (instance, point) pairs of their masks over the points of
            the batch, sorted by instance, then `labels`, `scores` and `batch` $(K,)$.
        """
        class_scores = output["class_logits"].softmax(dim=-1)[..., :-1]
        superpoint_index, superpoint_batch = output["superpoint_index"], output["superpoint_batch"]
        num_scenes, num_queries, num_classes = class_scores.shape
        num_kept = min(self.num_instances, num_queries * num_classes)
        score, pair = class_scores.flatten(1).topk(num_kept, dim=1)
        label = pair % num_classes
        # Row s holds the mask logits of the pairs kept in the scene of superpoint s.
        mask_logits = output["mask_logits"].t().gather(1, (pair // num_classes)[superpoint_batch])  # (S, K)
        # Summed over a scene in half precision, the mask probabilities are wrong from their third decimal.
        mask_probs = mask_logits.to(torch.promote_types(mask_logits.dtype, torch.float32)).sigmoid()
        positive = mask_logits > 0
        mask_score = scatter(mask_probs * positive, superpoint_batch, dim=0, dim_size=num_scenes, reduce="sum")
        mask_size = scatter(positive.long(), superpoint_batch, dim=0, dim_size=num_scenes, reduce="sum")
        score = score * mask_score / (mask_size + 1e-6)

        sizes = torch.bincount(superpoint_batch, minlength=num_scenes).tolist()
        scores = [
            matrix_nms(scene_probs.t(), scene_label, scene_score, kernel="linear")
            for scene_probs, scene_label, scene_score in zip(mask_probs.split(sizes), label, score)
        ]
        column, kept = (mask_probs > self.mask_threshold).nonzero(as_tuple=True)
        instance = superpoint_batch[column] * num_kept + kept
        order = torch.argsort(instance, stable=True)
        mask_index = torch.stack([instance[order], column[order]])
        return {
            "mask_index": point_mask_index(mask_index, superpoint_index),
            "labels": label.flatten(),
            "scores": torch.cat(scores),
            "batch": torch.arange(num_scenes, device=pair.device).repeat_interleave(num_kept),
        }


def checkpoint_filter_fn(state_dict: Dict[str, Any], model: nn.Module) -> Dict[str, Any]:
    """Rename the keys of a released SGIFormer training checkpoint to the `SGIFormerInstanceSegmentation` ones, as
    the `pretrained_filter_fn` of a `WeightsDict`.

    The released U-Net nests its levels (`unet.u.u.blocks`): level $l$ holds the encoder blocks of stage $l$, the
    stride-2 convolution down to stage $l + 1$ (`conv`), and the upsampling and decoder blocks back to stage $l$
    (`deconv`, `blocks_tail`), which `model` numbers in execution order, deepest first. The `module.` prefix of a
    distributed training checkpoint is stripped, and every batch norm is held under `module`, as PyG wraps it.

    Args:
        state_dict: State dict keyed as in the released checkpoint file.
        model: `SGIFormerInstanceSegmentation` the state dict is loaded into.

    Returns:
        The state dict keyed as `model` expects.
    """
    assert isinstance(model, SGIFormerInstanceSegmentation)
    num_levels = len(model.channels)
    mapping = {
        "backbone.input_conv.0.weight": "encoder.stem.weight",
        "backbone.output_layer.0.{param}": "decoder.output_layer.0.module.{param}",
    }
    for level in range(num_levels):
        source = "backbone.unet." + "u." * level
        stages = [(f"{source}blocks.", f"encoder.blocks.{level}.blocks.")]
        if level < num_levels - 1:
            decoder_block = f"decoder.blocks.{num_levels - 2 - level}."
            stages.append((f"{source}blocks_tail.", f"{decoder_block}blocks."))
            mapping[f"{source}conv.0.{{param}}"] = f"encoder.blocks.{level + 1}.downsample.0.module.{{param}}"
            mapping[f"{source}conv.2.weight"] = f"encoder.blocks.{level + 1}.downsample.2.weight"
            mapping[f"{source}deconv.0.{{param}}"] = f"{decoder_block}upsample.0.module.{{param}}"
            mapping[f"{source}deconv.2.weight"] = f"{decoder_block}upsample.2.weight"
        for prefix, target in stages:
            mapping[prefix + "{block}.i_branch.0.weight"] = target + "{block}.i_branch.weight"
            mapping[prefix + "{block}.conv_branch.2.weight"] = target + "{block}.conv_branch.2.weight"
            mapping[prefix + "{block}.conv_branch.5.weight"] = target + "{block}.conv_branch.5.weight"
            mapping[prefix + "{block}.conv_branch.0.{param}"] = target + "{block}.conv_branch.0.module.{param}"
            mapping[prefix + "{block}.conv_branch.3.{param}"] = target + "{block}.conv_branch.3.module.{param}"
    for name, target in (("vx_seg_head", "voxel_class_head"), ("vx_bias_head", "voxel_offset_head")):
        mapping[f"decoder.{name}.0.{{param}}"] = f"head.{target}.lins.0.{{param}}"
        mapping[f"decoder.{name}.1.{{param}}"] = f"head.{target}.norms.0.module.{{param}}"
        mapping[f"decoder.{name}.3.{{param}}"] = f"head.{target}.lins.1.{{param}}"
    for name, target in (
        ("cross_attn_layers.{i}.attn", "layers.{i}.cross_attn"),
        ("self_attn_layers.{i}.attn", "layers.{i}.self_attn"),
        ("feat_query_attn_layers.{i}.attn", "superpoint_layers.{i}.cross_attn"),
        ("feat_self_attn_layers.{i}.attn", "superpoint_layers.{i}.self_attn"),
    ):
        mapping[f"decoder.{name}.{{param}}"] = f"head.{target}.{{param}}"
        mapping[f"decoder.{name}.out_proj.{{param}}"] = f"head.{target}.out_proj.{{param}}"
    mapping.update(
        {
            "decoder.cross_attn_layers.{i}.norm.{param}": "head.layers.{i}.norm0.{param}",
            "decoder.self_attn_layers.{i}.norm.{param}": "head.layers.{i}.norm1.{param}",
            "decoder.ffn_layers.{i}.net.0.{param}": "head.layers.{i}.mlp.lins.0.{param}",
            "decoder.ffn_layers.{i}.net.3.{param}": "head.layers.{i}.mlp.lins.1.{param}",
            "decoder.ffn_layers.{i}.norm.{param}": "head.layers.{i}.norm2.{param}",
            "decoder.feat_query_attn_layers.{i}.norm.{param}": "head.superpoint_layers.{i}.norm0.{param}",
            "decoder.feat_self_attn_layers.{i}.norm.{param}": "head.superpoint_layers.{i}.norm1.{param}",
            "decoder.vx_feat_proj.{i}.{param}": "head.voxel_proj.{i}.{param}",
            "decoder.rep_layer.{i}.{param}": "head.query_sample_proj.{i}.{param}",
            "decoder.query_learn.weight": "head.query_embed.weight",
            "decoder.sp_feat_proj.{i}.{param}": "head.input_proj.{i}.{param}",
            "decoder.x_mask.0.{param}": "head.mask_proj.lins.0.{param}",
            "decoder.sp_pos.gauss_B": "head.pos_embedding.gauss_b",
            "decoder.out_norm.{param}": "head.norm.{param}",
            "decoder.out_cls.0.{param}": "head.class_head.lins.0.{param}",
            "decoder.out_cls.2.{param}": "head.class_head.lins.1.{param}",
        }
    )
    state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    return transform_state_dict(state_dict, mapping)


def _scannet_transform(labels: Sequence[int]) -> T.Compose:
    return T.Compose(
        [
            T.Relabel(keys=DataKeys.SEGMENT, labels=labels, default=-1, allow_missing_keys=True),
            T.CopyItems(keys=DataKeys.POS, dst_keys=DataKeys.ORIGIN_POS),
            T.Normalize(keys=DataKeys.COLOR, mean=[127.5, 127.5, 127.5], std=[127.5, 127.5, 127.5]),
            T.Shift(keys=DataKeys.POS, method="centroid"),
            # The authors validate (and pick their checkpoints) on scenes turned by 0.35 pi about the vertical axis.
            T.Rotate(keys=DataKeys.POS, angle=63.0),
            T.Cat(keys=[DataKeys.COLOR, DataKeys.POS], dst_key=DataKeys.X, dim=1),
            # 2 cm voxels from the minimum: positions and features are averaged per voxel, the labels stay per point,
            # the resolution of `superpoint` and of the decoded masks.
            T.Voxelize(
                pos_key=DataKeys.POS,
                pos_reduce="mean",
                size=0.02,
                origin="min",
                keys=DataKeys.X,
                dst_pos_grid_key=DataKeys.POS_GRID,
                dst_inverse_key=DataKeys.INVERSE,
            ),
        ]
    )


@register_model(
    "sgiformer-small.scannet.lei-yao",
    task="instance-segmentation",
    input_keys=("x", "pos", "pos_grid", "batch", "superpoint", "inverse", "batch_inverse"),
    weights=WeightsDict(
        url="hf://RayYoh/SGIFormer/resolve/ee7501fa24f04fd65e7663ad33e287d7eca2ed95/insseg-scannet-sgiformer-spunet/model/model_best.pth",
        pretrained_filter_fn=checkpoint_filter_fn,
        dataset="scannet",
        metrics={"mAP": 59.21, "mAP@0.5": 78.82, "mAP@0.25": 86.44},
        classes=SCANNET20_CLASSES[2:],
        author="lei-yao",
        license="MIT",
    ),
    transform=_scannet_transform(range(3, 21)),
    hparams=dict(
        in_channels=6,
        num_classes=18,
        channels=[32, 64, 96, 128, 160],
        depths=2,
        norm_kwargs=dict(eps=1e-4, momentum=0.1),
        head_norm_kwargs=dict(eps=1e-3, momentum=0.01),
        num_instances=200,
    ),
)
def sgiformer_small_scannet(**hparams: Any) -> SGIFormerInstanceSegmentation:
    return SGIFormerInstanceSegmentation(**hparams)


@register_model(
    "sgiformer-large.scannet.lei-yao",
    task="instance-segmentation",
    input_keys=("x", "pos", "pos_grid", "batch", "superpoint", "inverse", "batch_inverse"),
    weights=WeightsDict(
        url="hf://RayYoh/SGIFormer/resolve/ee7501fa24f04fd65e7663ad33e287d7eca2ed95/insseg-scannet-sgiformer-l-spunet/model/model_best.pth",
        pretrained_filter_fn=checkpoint_filter_fn,
        dataset="scannet",
        metrics={"mAP": 61.73, "mAP@0.5": 82.09, "mAP@0.25": 89.39},
        classes=SCANNET20_CLASSES[2:],
        author="lei-yao",
        license="MIT",
    ),
    transform=_scannet_transform(range(3, 21)),
    hparams=dict(
        in_channels=6,
        num_classes=18,
        channels=[32, 64, 96, 128, 160, 192, 224],
        depths=2,
        norm_kwargs=dict(eps=1e-4, momentum=0.1),
        head_norm_kwargs=dict(eps=1e-3, momentum=0.01),
        num_instances=200,
    ),
)
def sgiformer_large_scannet(**hparams: Any) -> SGIFormerInstanceSegmentation:
    return SGIFormerInstanceSegmentation(**hparams)


@register_model(
    "sgiformer-small.scannet200.lei-yao",
    task="instance-segmentation",
    input_keys=("x", "pos", "pos_grid", "batch", "superpoint", "inverse", "batch_inverse"),
    weights=WeightsDict(
        url="hf://RayYoh/SGIFormer/resolve/ee7501fa24f04fd65e7663ad33e287d7eca2ed95/insseg-scannet200-sgiformer-spunet/model/model_best.pth",
        pretrained_filter_fn=checkpoint_filter_fn,
        dataset="scannet200",
        metrics={"mAP": 28.80, "mAP@0.5": 38.50, "mAP@0.25": 43.39},
        classes=[SCANNET200_CLASSES[1], *SCANNET200_CLASSES[3:]],
        author="lei-yao",
        license="MIT",
    ),
    # The 198 classes are the ScanNet200 benchmark ones but wall (1) and floor (3).
    transform=_scannet_transform([2, *range(4, 201)]),
    hparams=dict(
        in_channels=6,
        num_classes=198,
        channels=[32, 64, 96, 128, 160],
        depths=2,
        norm_kwargs=dict(eps=1e-4, momentum=0.1),
        head_norm_kwargs=dict(eps=1e-3, momentum=0.01),
        num_instances=600,
    ),
)
def sgiformer_small_scannet200(**hparams: Any) -> SGIFormerInstanceSegmentation:
    return SGIFormerInstanceSegmentation(**hparams)
