"""Reusable neural network blocks shared across the model architectures."""

from ._modules import (
    ModuleLike,
    ModuleName,
    ModuleRegistryDict,
    RegisteredModuleLike,
    create_module,
)
from .act import create_act
from .affine import Affine, affine
from .anchors import (
    AnchorGroupHead,
    AnchorHead,
    AnchorHeadMultiOutput,
    AnchorHeadOutput,
    MultiGroupAnchorHead,
    MultiLevelAnchorHead,
    MultiLevelAnchorHeadOutput,
    prediction_branch,
)
from .attention_gate import AttentionGate
from .bev_backbone import BEVBackbone, BEVPyramidBackbone, BEVResidualBackbone, ResidualBlock2d
from .center_head import CenterHead, CenterHeadOutput, SeparateHead
from .conv2d_blocks import Conv2dBlock
from .conv3d_blocks import Conv3dBlock
from .curvenet_blocks import (
    CurveAggregation,
    CurveGrouping,
    CurveInterventionConv,
    CurveNetFeaturePropagation,
    CurveWalk,
    LocalPointFeatureAggregation,
)
from .cylinder3d_blocks import AsymmetricResidualBlock, AsymmetricUpsampleBlock, DimensionDecompositionBlock
from .dropouts import (
    DropoutLike,
    DropoutName,
    DropPath,
    create_dropout,
    drop_path,
)
from .fps import FPS
from .geometric_affine import GeometricAffineConv, NormalizeType
from .geotransformer_blocks import GeometricAttention, GeometricStructureEmbedding, GeometricTransformerLayer
from .grid_pool import GridPool
from .grouped_vector_attention import GroupedVectorAttention
from .kpconv_blocks import KPConv, KPConvBlock, KPResidualBlock, create_kernel_points
from .linear_blocks import LinearBlock
from .masked_query_decoder_layer import MaskedQueryDecoderLayer
from .norms import GroupNorm, InstanceNorm, create_norm
from .octree_attention import OctreeAttention, OctreeRelativePositionEncoding, OctreeT
from .octree_blocks import OctreeConvBlock, OctreeDeconvBlock
from .optimal_transport import LogOptimalTransport
from .part_segmentation_decoder import PartSegmentationDecoder
from .pct_blocks import OffsetAttention, PCTNeighborEmbedding
from .pdnorm import PDNorm
from .point_patch_embed import PointPatchEmbed
from .point_transformer_conv import PointTransformerConv
from .pointconv_blocks import (
    PointConv,
    PointConvDensity,
    PointConvDensityGlobalSetAbstraction,
    PointConvDensitySetAbstraction,
    PointConvGlobalSetAbstraction,
    PointConvSetAbstraction,
)
from .pointnet2_blocks import (
    PointNet2Conv,
    PointNet2DecomposedQuerySetAbstraction,
    PointNet2FeaturePropagation,
    PointNet2GlobalSetAbstraction,
    PointNet2QuerySetAbstraction,
    PointNet2SetAbstraction,
)
from .pointnext_blocks import (
    PointNeXtConv,
    PointNeXtResidualBlock,
    PointNeXtSetAbstraction,
)
from .pools import (
    AdaptivePoolLike,
    AdaptivePoolName,
    CatPool,
    MaxPool,
    MeanPool,
    MinPool,
    MulPool,
    PoolLike,
    PoolName,
    SumPool,
    create_adaptive_pool,
    create_pool,
)
from .positional_encoding import PositionEmbeddingFourier, PositionEmbeddingSine
from .predator_blocks import CrossAttentionBlock, EdgeConvBlock
from .pvcnn_blocks import PVConv, SE3d, Voxelization
from .radius_max_pool import RadiusMaxPool
from .randlanet_blocks import (
    AttentivePooling,
    LocalFeatureAggregation,
    LocalSpatialEncoding,
    RandLANetResidualBlock,
)
from .rope import AxialRoPE, Point3DRoPE
from .serialized_attention import (
    PatchLayout,
    RelativePositionalEncoding,
    SerializedAttention,
    SerializedAttentionRoPE,
    SerializedAttentionRPE,
    patch_layout,
)
from .serialized_pool import SerializedPool, SerializedUpsample
from .spconv_blocks import (
    SparseBasicBlock,
    SparseBasicStage,
    SparseConvBlock,
    SparseModule,
    SparseResidualBlock,
    StridedSparseConv3d,
    StridedSparseConvTranspose3d,
    SubMConv3dBlock,
    SubMConv3dResidualBlock,
)
from .tnet import DynamicTNet, TNet
from .torchsparse_blocks import TorchSparseConvBlock, TorchSparseResidualBlock
from .transformer import (
    Attention,
    CrossAttention,
    PackedAttention,
    PackedTransformerBlock,
    TransformerBlock,
    TransformerCrossEncoderLayer,
    TransformerDecoderLayer,
    TransformerEncoderLayer,
)
from .transfusion_head import (
    TransFusionDecoderLayer,
    TransFusionHead,
    TransFusionHeadOutput,
    TransFusionPredictionHead,
)
from .vfe import DynamicMaxVFE, DynamicMeanVFE, PillarFeatureLayer
from .view import View
from .voxel_grid_pool import VoxelGridPool
from .voxel_patch import VoxelPatchEmbed, VoxelPatchExpand
from .xconv import XConv

__all__ = [
    "ModuleLike",
    "ModuleName",
    "ModuleRegistryDict",
    "RegisteredModuleLike",
    "create_module",
    "create_act",
    "Affine",
    "affine",
    "AnchorGroupHead",
    "AnchorHead",
    "AnchorHeadMultiOutput",
    "AnchorHeadOutput",
    "MultiGroupAnchorHead",
    "MultiLevelAnchorHead",
    "MultiLevelAnchorHeadOutput",
    "prediction_branch",
    "AttentionGate",
    "BEVBackbone",
    "BEVPyramidBackbone",
    "BEVResidualBackbone",
    "ResidualBlock2d",
    "CenterHead",
    "CenterHeadOutput",
    "SeparateHead",
    "Conv2dBlock",
    "Conv3dBlock",
    "CurveAggregation",
    "CurveGrouping",
    "CurveInterventionConv",
    "CurveNetFeaturePropagation",
    "CurveWalk",
    "LocalPointFeatureAggregation",
    "AsymmetricResidualBlock",
    "AsymmetricUpsampleBlock",
    "DimensionDecompositionBlock",
    "DropoutLike",
    "DropoutName",
    "DropPath",
    "create_dropout",
    "drop_path",
    "FPS",
    "GeometricAffineConv",
    "NormalizeType",
    "GeometricAttention",
    "GeometricStructureEmbedding",
    "GeometricTransformerLayer",
    "GridPool",
    "GroupedVectorAttention",
    "KPConv",
    "KPConvBlock",
    "KPResidualBlock",
    "create_kernel_points",
    "LinearBlock",
    "GroupNorm",
    "InstanceNorm",
    "MaskedQueryDecoderLayer",
    "create_norm",
    "OctreeAttention",
    "OctreeRelativePositionEncoding",
    "OctreeT",
    "OctreeConvBlock",
    "OctreeDeconvBlock",
    "LogOptimalTransport",
    "PartSegmentationDecoder",
    "OffsetAttention",
    "PCTNeighborEmbedding",
    "PDNorm",
    "PointPatchEmbed",
    "PointTransformerConv",
    "PointConv",
    "PointConvDensity",
    "PointConvDensityGlobalSetAbstraction",
    "PointConvDensitySetAbstraction",
    "PointConvGlobalSetAbstraction",
    "PointConvSetAbstraction",
    "PointNet2Conv",
    "PointNet2DecomposedQuerySetAbstraction",
    "PointNet2FeaturePropagation",
    "PointNet2GlobalSetAbstraction",
    "PointNet2QuerySetAbstraction",
    "PointNet2SetAbstraction",
    "PointNeXtConv",
    "PointNeXtResidualBlock",
    "PointNeXtSetAbstraction",
    "AdaptivePoolLike",
    "AdaptivePoolName",
    "CatPool",
    "MaxPool",
    "MeanPool",
    "MinPool",
    "MulPool",
    "PoolLike",
    "PoolName",
    "SumPool",
    "create_adaptive_pool",
    "create_pool",
    "PVConv",
    "SE3d",
    "Voxelization",
    "RadiusMaxPool",
    "AttentivePooling",
    "LocalFeatureAggregation",
    "LocalSpatialEncoding",
    "RandLANetResidualBlock",
    "AxialRoPE",
    "Point3DRoPE",
    "PatchLayout",
    "RelativePositionalEncoding",
    "PositionEmbeddingFourier",
    "PositionEmbeddingSine",
    "CrossAttentionBlock",
    "EdgeConvBlock",
    "SerializedAttention",
    "SerializedAttentionRoPE",
    "SerializedAttentionRPE",
    "patch_layout",
    "SerializedPool",
    "SerializedUpsample",
    "SparseBasicBlock",
    "SparseBasicStage",
    "SparseConvBlock",
    "SparseModule",
    "SparseResidualBlock",
    "StridedSparseConv3d",
    "StridedSparseConvTranspose3d",
    "SubMConv3dBlock",
    "SubMConv3dResidualBlock",
    "DynamicTNet",
    "TNet",
    "TorchSparseConvBlock",
    "TorchSparseResidualBlock",
    "Attention",
    "CrossAttention",
    "PackedAttention",
    "PackedTransformerBlock",
    "TransformerBlock",
    "TransformerCrossEncoderLayer",
    "TransformerDecoderLayer",
    "TransformerEncoderLayer",
    "TransFusionDecoderLayer",
    "TransFusionHead",
    "TransFusionHeadOutput",
    "TransFusionPredictionHead",
    "DynamicMaxVFE",
    "DynamicMeanVFE",
    "PillarFeatureLayer",
    "View",
    "VoxelGridPool",
    "VoxelPatchEmbed",
    "VoxelPatchExpand",
    "XConv",
]
