"""Model architectures, the `create_model` factory, and the pretrained weight registry."""

from ._base import (
    ClassificationModel,
    DetectionModel,
    InstanceSegmentationModel,
    OpenVocabularySegmentationModel,
    PartSegmentationModel,
    PretrainingModel,
    RegistrationModel,
    SemanticSegmentationModel,
)
from ._registry import (
    DeprecatedModelDict,
    ModelDict,
    ModelInfoDict,
    Task,
    WeightsDict,
    create_model,
    deprecated_model,
    list_models,
    model_info,
    register_model,
)
from .act import ACTDiscreteVAE, ACTPretraining
from .centerpoint import CenterPointDetection, CenterPointPillarsDetection
from .concerto import ConcertoSegmentation
from .curvenet import CurveNetClassification, CurveNetPartSegmentation
from .cylinder3d import Cylinder3DSegmentation
from .dgcnn import DGCNNClassification, DGCNNPartSegmentation, DGCNNSegmentation
from .fcaf3d import FCAF3DDetection
from .find3d import Find3DOpenVocabularySegmentation
from .forainet import ForAINetInstanceSegmentation
from .geotransformer import GeoTransformerRegistration
from .groupfree3d import GroupFree3DDetection
from .kpconv import KPFCNNClassification, KPFCNNSegmentation
from .lion import LIONDetection
from .litept import LitePTSegmentation
from .minkunet import MinkUNetSegmentation
from .octformer import OctFormerClassification, OctFormerSegmentation
from .openscene import OpenSceneOpenVocabularySegmentation
from .parta2 import PartA2Detection
from .pcp_mae import PCPMAEClassification, PCPMAEPretraining
from .pct import PCTClassification
from .point2vec import Point2VecClassification, Point2VecPartSegmentation, Point2VecPretraining
from .point_bert import PointBERTClassification, PointBERTDiscreteVAE, PointBERTPretraining
from .point_m2ae import PointM2AEClassification, PointM2AEPartSegmentation, PointM2AEPretraining
from .point_mae import PointMAEClassification, PointMAEPartSegmentation, PointMAEPretraining
from .point_mamba import PointMambaClassification, PointMambaPretraining
from .point_transformer import PointTransformerClassification, PointTransformerSegmentation
from .point_transformer_v2 import PointTransformerV2Classification, PointTransformerV2Segmentation
from .point_transformer_v3 import PointTransformerV3Classification, PointTransformerV3Segmentation
from .pointcnn import PointCNNClassification, PointCNNSegmentation
from .pointconv import PointConvDensityClassification
from .pointgpt import PointGPTClassification, PointGPTPartSegmentation, PointGPTPretraining
from .pointmlp import PointMLPClassification, PointMLPSegmentation
from .pointnet import PointNetClassification, PointNetSegmentation
from .pointnet2 import PointNet2Classification, PointNet2PartSegmentation, PointNet2Segmentation
from .pointnext import PointNeXtClassification, PointNeXtPartSegmentation, PointNeXtSegmentation
from .pointpillars import PointPillarsDetection, PointPillarsFPNDetection, PointPillarsMultiHeadDetection
from .pointrcnn import PointRCNNDetection
from .predator import PredatorRegistration
from .pv_rcnn import PVRCNNDetection
from .pvcnn import PVCNNClassification, PVCNNPartSegmentation, PVCNNSegmentation
from .pvcnn2 import PVCNN2Classification, PVCNN2Segmentation
from .randlanet import RandLANetClassification, RandLANetSegmentation
from .recon import ReConClassification, ReConPartSegmentation, ReConPretraining
from .regionplc import RegionPLCOpenVocabularySegmentation
from .regtr import RegTRRegistration
from .second import SECONDDetection, SECONDIoUDetection, SECONDMultiHeadDetection
from .sgiformer import SGIFormerInstanceSegmentation
from .softgroup import SoftGroupInstanceSegmentation
from .sonata import SonataSegmentation
from .spformer import SPFormerInstanceSegmentation
from .spformer_unet import SPFormerUNetSegmentation
from .sphereformer import SphereFormerSegmentation
from .spunet import SparseUNetSegmentation
from .spvcnn import SPVCNNClassification, SPVCNNSegmentation
from .threedetr import ThreeDETRDetection
from .tr3d import TR3DDetection
from .transfusion import TransFusionDetection
from .utonia import UtoniaSegmentation
from .volt import VoltSegmentation
from .votenet import VoteNetDetection
from .voxel_mamba import VoxelMambaDetection
from .voxel_rcnn import VoxelRCNNDetection
from .voxelnext import VoxelNeXtDetection

__all__ = [
    "ClassificationModel",
    "DetectionModel",
    "InstanceSegmentationModel",
    "PartA2Detection",
    "OpenVocabularySegmentationModel",
    "PartSegmentationModel",
    "PretrainingModel",
    "RegistrationModel",
    "SemanticSegmentationModel",
    "DeprecatedModelDict",
    "ModelDict",
    "ModelInfoDict",
    "Task",
    "WeightsDict",
    "create_model",
    "deprecated_model",
    "list_models",
    "model_info",
    "register_model",
    "CenterPointDetection",
    "CenterPointPillarsDetection",
    "ConcertoSegmentation",
    "CurveNetClassification",
    "CurveNetPartSegmentation",
    "Cylinder3DSegmentation",
    "DGCNNClassification",
    "DGCNNPartSegmentation",
    "DGCNNSegmentation",
    "FCAF3DDetection",
    "Find3DOpenVocabularySegmentation",
    "ForAINetInstanceSegmentation",
    "GeoTransformerRegistration",
    "GroupFree3DDetection",
    "KPFCNNClassification",
    "KPFCNNSegmentation",
    "LIONDetection",
    "LitePTSegmentation",
    "MinkUNetSegmentation",
    "OctFormerClassification",
    "OctFormerSegmentation",
    "OpenSceneOpenVocabularySegmentation",
    "PCTClassification",
    "PointBERTClassification",
    "PointBERTDiscreteVAE",
    "PointBERTPretraining",
    "PointM2AEClassification",
    "PointM2AEPartSegmentation",
    "PointM2AEPretraining",
    "PointMAEClassification",
    "PointMAEPartSegmentation",
    "PointMAEPretraining",
    "ACTDiscreteVAE",
    "ACTPretraining",
    "PCPMAEClassification",
    "PCPMAEPretraining",
    "Point2VecClassification",
    "Point2VecPartSegmentation",
    "Point2VecPretraining",
    "ReConClassification",
    "ReConPartSegmentation",
    "ReConPretraining",
    "RegTRRegistration",
    "PointMambaClassification",
    "PointMambaPretraining",
    "PointTransformerClassification",
    "PointTransformerSegmentation",
    "PointTransformerV2Classification",
    "PointTransformerV2Segmentation",
    "PointTransformerV3Classification",
    "PointTransformerV3Segmentation",
    "PointCNNClassification",
    "PointCNNSegmentation",
    "PointConvDensityClassification",
    "PointGPTClassification",
    "PointGPTPartSegmentation",
    "PointGPTPretraining",
    "PointMLPClassification",
    "PointMLPSegmentation",
    "PointNetClassification",
    "PointNetSegmentation",
    "PointNet2Classification",
    "PointNet2PartSegmentation",
    "PointNet2Segmentation",
    "PointNeXtClassification",
    "PointNeXtPartSegmentation",
    "PointNeXtSegmentation",
    "PointPillarsDetection",
    "PointPillarsFPNDetection",
    "PointPillarsMultiHeadDetection",
    "PointRCNNDetection",
    "PredatorRegistration",
    "PVRCNNDetection",
    "PVCNNClassification",
    "PVCNNPartSegmentation",
    "PVCNNSegmentation",
    "PVCNN2Classification",
    "PVCNN2Segmentation",
    "RandLANetClassification",
    "RandLANetSegmentation",
    "RegionPLCOpenVocabularySegmentation",
    "SECONDDetection",
    "SECONDIoUDetection",
    "SECONDMultiHeadDetection",
    "SonataSegmentation",
    "SGIFormerInstanceSegmentation",
    "SoftGroupInstanceSegmentation",
    "SPFormerInstanceSegmentation",
    "SPFormerUNetSegmentation",
    "SphereFormerSegmentation",
    "SparseUNetSegmentation",
    "SPVCNNClassification",
    "SPVCNNSegmentation",
    "ThreeDETRDetection",
    "TR3DDetection",
    "TransFusionDetection",
    "UtoniaSegmentation",
    "VoltSegmentation",
    "VoteNetDetection",
    "VoxelMambaDetection",
    "VoxelNeXtDetection",
    "VoxelRCNNDetection",
]
