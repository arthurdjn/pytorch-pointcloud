"""Render a Hugging Face model card for every pretrained checkpoint in the registry.

One `README.md` is written into `<cache>/<checkpoint>/`, the directory that mirrors the checkpoint's Hub repository
(`torch-pointcloud/<checkpoint>`, whose weights sit in the cache under `<cache>/<checkpoint>/<revision>/`). Push it
with `upload_model_hub.py --cards`.

Dataset, license, metrics and weight provenance come from the registry entry, paper links from `docs/data/papers.json`
and BibTeX from this skill's `references/refs.bib`. Parameter counts and the shape of the forward call are read off the
instantiated model, so a card never drifts from the code it documents: rendering a card builds its model, which is why
`--only` matters when a family's optional dependency is not installed.

Usage:
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/build_model_cards.py --out /tmp/cards
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/build_model_cards.py --only "pointnext-*" --out /tmp/cards
    uv run --no-sync python .claude/skills/hf-model-cards/scripts/build_model_cards.py   # write into the models cache
"""

import argparse
import inspect
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from hub_common import (
    HF_NAMESPACE,
    card_path,
    check_repo_root,
    registered_checkpoints,
)
from torch import Tensor

from torch_pointcloud.config import MODELS_DIR
from torch_pointcloud.models import create_model
from torch_pointcloud.models._registry import _REGISTERED_MODELS, Task, WeightsDict
from torch_pointcloud.transforms import Compose

ROOT_DIR = check_repo_root()
PAPERS_PATH = ROOT_DIR / "docs" / "data" / "papers.json"
REFS_PATH = Path(__file__).resolve().parents[1] / "references" / "refs.bib"
REPO_URL = "https://github.com/arthurdjn/pytorch-pointcloud"
INSTALL_URL = "https://pytorch-pointcloud.org/latest/installation/"
# Optional packages a checkpoint cannot run without, beyond a bare `pip install torch-pointcloud`, keyed by module or,
# when the checkpoints of a module differ, by checkpoint.
MODULE_EXTRAS: Dict[str, Tuple[str, ...]] = {
    "act": ("pyg-lib",),
    "centerpoint": ("spconv",),
    "concerto": ("spconv",),
    "curvenet": ("pyg-lib",),
    "cylinder3d": ("spconv",),
    "dgcnn": ("pyg-lib",),
    "fcaf3d": ("spconv",),
    "forainet": ("spconv", "pyg-lib"),
    "geotransformer": ("pyg-lib",),
    "groupfree3d": ("pyg-lib",),
    "kpconv": ("pyg-lib",),
    "lion": ("spconv", "mamba-ssm"),
    "litept": ("spconv",),
    "minkunet": ("spconv", "pyg-lib"),
    "octformer": ("ocnn", "dwconv"),
    "openscene": ("spconv", "pyg-lib", "transformers"),
    "parta2": ("spconv",),
    "pcp_mae": ("pyg-lib",),
    "pct": ("pyg-lib",),
    "point_bert": ("pyg-lib",),
    "point_m2ae": ("pyg-lib",),
    "point_mae": ("pyg-lib",),
    "point_mamba": ("mamba-ssm", "pyg-lib"),
    "point_transformer": ("pyg-lib",),
    "point_transformer_v3": ("spconv",),
    "pointconv": ("pyg-lib",),
    "pointgpt": ("pyg-lib",),
    "pointmlp": ("pyg-lib",),
    "pointnet.scanobjectnn-hardest.openpoints": ("pyg-lib",),
    "pointnet2": ("pyg-lib",),
    "pointnext": ("pyg-lib",),
    "pointpillars": ("spconv",),
    "pointrcnn": ("pyg-lib",),
    "predator": ("pyg-lib",),
    "ptv3-base.s3dis-area5.pointcept": ("spconv", "pyg-lib"),
    "ptv3-ppt.s3dis-area5.pointcept": ("spconv", "pyg-lib"),
    "pv_rcnn": ("spconv", "pyg-lib"),
    "pvcnn2": ("pyg-lib",),
    "randlanet": ("pyg-lib",),
    "recon": ("pyg-lib",),
    "regionplc": ("spconv", "pyg-lib", "transformers"),
    "regtr": ("pyg-lib",),
    "second": ("spconv",),
    "softgroup": ("spconv", "pyg-lib"),
    "sonata": ("spconv",),
    "spformer": ("spconv", "pyg-lib"),
    "spformer_unet": ("spconv", "pyg-lib"),
    "spunet": ("spconv",),
    "spvcnn": ("torchsparse", "pyg-lib"),
    "threedetr": ("pyg-lib",),
    "tr3d": ("spconv",),
    "transfusion": ("spconv",),
    "utonia": ("spconv",),
    "votenet": ("pyg-lib",),
    "voxel_rcnn": ("spconv", "pyg-lib"),
    "voxelnext": ("spconv",),
}
PACKAGE_BIBTEX = """@software{dujardin2026pytorchpointcloud,
  author  = {Arthur Dujardin},
  title   = {PyTorch PointCloud},
  year    = {2026},
  doi     = {10.5281/zenodo.22159632},
  url     = {https://github.com/arthurdjn/pytorch-pointcloud},
}"""

ARCHITECTURES: Dict[str, Dict[str, str]] = {
    "act": {
        "title": "ACT",
        "summary": "masked point transformer distilled from a 2D image transformer",
        "bibkey": "dong2023act",
    },
    "forainet": {
        "title": "ForAINet",
        "summary": "PointGroup network with an instance embedding head, for individual trees",
        "bibkey": "xiang2024forainet",
    },
    "centerpoint": {
        "title": "CenterPoint",
        "summary": "center-based detector over a BEV heatmap",
        "bibkey": "yin2021centerpoint",
    },
    "concerto": {"title": "Concerto", "summary": "joint 2D-3D representation encoder", "bibkey": "concerto2025"},
    "groupfree3d": {
        "title": "Group-Free 3D",
        "summary": "transformer detector over sampled object candidates",
        "bibkey": "liu2021groupfree",
    },
    "threedetr": {
        "tag": "3detr",
        "title": "3DETR",
        "summary": "end-to-end set-prediction transformer detector",
        "bibkey": "misra2021detr3d",
    },
    "curvenet": {
        "title": "CurveNet",
        "summary": "curve grouping and aggregation over learned walks",
        "bibkey": "xiang2021curvenet",
    },
    "pct": {"title": "PCT", "summary": "offset-attention point cloud transformer", "bibkey": "guo2021pct"},
    "dgcnn": {
        "title": "DGCNN",
        "summary": "dynamic graph convolution over EdgeConv features",
        "bibkey": "wang2019dgcnn",
    },
    "geotransformer": {
        "title": "GeoTransformer",
        "summary": "geometric transformer for point cloud registration",
        "bibkey": "qin2022geotransformer",
    },
    "fcaf3d": {
        "title": "FCAF3D",
        "summary": "fully convolutional anchor-free sparse voxel detector",
        "bibkey": "rukhovich2022fcaf3d",
    },
    "kpconv": {"title": "KPConv", "summary": "deformable kernel point convolution", "bibkey": "thomas2019kpconv"},
    "lion": {"title": "LION", "summary": "linear group RNN detector over voxel windows", "bibkey": "liu2024lion"},
    "litept": {
        "title": "LitePT",
        "summary": "convolutions in the early stages, attention with 3D rotary embedding in the late ones",
        "bibkey": "yue2026litept",
    },
    "octformer": {"title": "OctFormer", "summary": "octree-based windowed transformer", "bibkey": "wang2023octformer"},
    "parta2": {
        "title": "Part-A2",
        "summary": "part-aware two-stage voxel detector",
        "bibkey": "shi2020parta2",
        "tag": "part-a2",
    },
    "point_bert": {"title": "Point-BERT", "summary": "masked point modeling transformer", "bibkey": "yu2022pointbert"},
    "point_m2ae": {
        "title": "Point-M2AE",
        "summary": "multi-scale masked autoencoder",
        "bibkey": "zhang2022pointm2ae",
    },
    "pcp_mae": {
        "title": "PCP-MAE",
        "summary": "masked point autoencoder predicting the masked centers",
        "bibkey": "zhang2024pcpmae",
    },
    "point_mae": {"title": "Point-MAE", "summary": "masked point autoencoder", "bibkey": "pang2022pointmae"},
    "point_mamba": {
        "title": "PointMamba",
        "summary": "state space model over serialized points",
        "bibkey": "liang2024pointmamba",
    },
    "point_transformer": {
        "title": "Point Transformer",
        "summary": "vector self-attention over local neighborhoods",
        "bibkey": "zhao2021pointtransformer",
    },
    "point_transformer_v3": {
        "title": "Point Transformer V3",
        "summary": "serialized neighborhood attention",
        "bibkey": "wu2024ptv3",
    },
    "pointconv": {
        "title": "PointConv",
        "summary": "density-reweighted continuous convolution",
        "bibkey": "wu2019pointconv",
    },
    "pointgpt": {
        "title": "PointGPT",
        "summary": "autoregressive generative pretraining transformer",
        "bibkey": "chen2023pointgpt",
    },
    "pointmlp": {
        "title": "PointMLP",
        "summary": "residual MLP with geometric affine grouping",
        "bibkey": "ma2022pointmlp",
    },
    "pointnet": {
        "title": "PointNet",
        "summary": "shared per-point MLP with input and feature transforms",
        "bibkey": "qi2017pointnet",
    },
    "pointnet2": {"title": "PointNet++", "summary": "hierarchical set abstraction", "bibkey": "qi2017pointnet2"},
    "pointnext": {
        "title": "PointNeXt",
        "summary": "scaled PointNet++ with inverted residual blocks",
        "bibkey": "qian2022pointnext",
    },
    "pointpillars": {
        "title": "PointPillars",
        "summary": "pillar encoder with a 2D backbone",
        "bibkey": "lang2019pointpillars",
    },
    "pointrcnn": {
        "title": "PointRCNN",
        "summary": "two-stage point-based proposal and refinement",
        "bibkey": "shi2019pointrcnn",
    },
    "pv_rcnn": {
        "title": "PV-RCNN",
        "summary": "two-stage detector over voxel features and point keypoints",
        "bibkey": "shi2020pvrcnn",
    },
    "pvcnn": {"title": "PVCNN", "summary": "fused point branch and voxel branch", "bibkey": "liu2019pvcnn"},
    "pvcnn2": {
        "title": "PVCNN++",
        "summary": "point-voxel convolutions over a set-abstraction hierarchy",
        "bibkey": "liu2019pvcnn",
        "collection": "PVCNN",
    },
    "randlanet": {
        "title": "RandLA-Net",
        "summary": "random sampling with local feature aggregation",
        "bibkey": "hu2020randlanet",
    },
    "second": {"title": "SECOND", "summary": "sparse convolutional voxel detector", "bibkey": "yan2018second"},
    "sonata": {"title": "Sonata", "summary": "self-distilled point representation encoder", "bibkey": "wu2025sonata"},
    "spformer": {
        "title": "SPFormer",
        "summary": "superpoint transformer",
        "bibkey": "sun2023spformer",
    },
    "spformer_unet": {
        "title": "SPFormer-UNet",
        "summary": "sparse convolutional U-Net from SPFormer",
        "bibkey": "sun2023spformer",
    },
    "cylinder3d": {
        "title": "Cylinder3D",
        "summary": "cylindrical partition and asymmetric sparse convolutions",
        "bibkey": "zhu2021cylinder3d",
    },
    "openscene": {
        "title": "OpenScene",
        "summary": "sparse convolutional U-Net distilled into CLIP's text space",
        "bibkey": "peng2023openscene",
    },
    "minkunet": {"title": "MinkUNet", "summary": "sparse residual U-Net", "bibkey": "choy2019minkowski"},
    "spunet": {"title": "SpUNet", "summary": "sparse convolutional U-Net", "bibkey": "choy2019minkowski"},
    "spvcnn": {"title": "SPVCNN", "summary": "sparse point-voxel convolution", "bibkey": "tang2020spvnas"},
    "transfusion": {
        "title": "TransFusion-L",
        "summary": "LiDAR-only detector with a transformer query head over the BEV map",
        "bibkey": "bai2022transfusion",
    },
    "tr3d": {
        "title": "TR3D",
        "summary": "fast fully convolutional sparse voxel detector",
        "bibkey": "rukhovich2023tr3d",
    },
    "utonia": {"title": "Utonia", "summary": "single encoder across point cloud domains", "bibkey": "utonia2026"},
    "volt": {"title": "Volt", "summary": "plain transformer over volumetric patch tokens", "bibkey": "yilmaz2026volt"},
    "votenet": {"title": "VoteNet", "summary": "deep Hough voting detector", "bibkey": "qi2019votenet"},
    "voxel_rcnn": {
        "title": "Voxel R-CNN",
        "summary": "two-stage voxel detector with voxel RoI pooling",
        "bibkey": "deng2021voxelrcnn",
    },
    "voxelnext": {"title": "VoxelNeXt", "summary": "fully sparse voxel detector", "bibkey": "chen2023voxelnext"},
    "recon": {
        "title": "ReCon",
        "summary": "masked point transformer with cross-modal contrastive queries",
        "bibkey": "qi2023recon",
    },
    "predator": {
        "title": "Predator",
        "summary": "overlap attention and point descriptors for low-overlap registration",
        "bibkey": "huang2021predator",
    },
    "regionplc": {
        "title": "RegionPLC",
        "summary": "sparse convolutional U-Net aligned with CLIP's text space through region captions",
        "bibkey": "yang2024regionplc",
        "verb": "Trained",
    },
    "regtr": {
        "title": "RegTR",
        "summary": "transformer regressing point correspondences for registration",
        "bibkey": "yew2022regtr",
    },
    "softgroup": {
        "title": "SoftGroup",
        "summary": "soft semantic grouping with top-down proposal refinement",
        "bibkey": "vu2022softgroup",
    },
}

WEIGHT_SOURCES: Dict[str, str] = {
    "an-tao": "antao97/dgcnn.pytorch",
    "dingkang-liang": "LMD0311/PointMamba",
    "guangyan-chen": "CGuangyan-BIT/PointGPT",
    "heig-vd-geo": "https://huggingface.co/heig-vd-geo/PTv3_GridNet-HD_baseline",
    "hugues-thomas": "HuguesTHOMAS/KPConv-PyTorch",
    "jiahao-sun": "sunjiahao1999/SPFormer",
    "jayakumar-pujar": "https://huggingface.co/jayakumarpujar/Ptv3",
    "kadir-yilmaz": "https://huggingface.co/KadirYilmaz/Volt",
    "labelmaker": "https://huggingface.co/labelmaker/PTv3-ARKit-LabelMaker",
    "prs-eth": "prs-eth/LitePT",
    "mit-han-lab": "mit-han-lab/spvnas",
    "mmdet3d": "open-mmlab/mmdetection3d",
    "nibio": "SmartForest-no/SegmentAnyTree",
    "octree-nn": "octree-nn/octformer",
    "open3d": "isl-org/Open3D-ML",
    "openpcdet": "open-mmlab/OpenPCDet",
    "jiawei-ren": "jiawei-ren/ModelNet-C",
    "openpoints": "guochengqian/PointNeXt",
    "pointcept": "Pointcept/Pointcept",
    "songyou-peng": "pengsongyou/openscene",
    "strawberry-eat-mango": "Strawberry-Eat-Mango/PCT_Pytorch",
    "tiange-xiang": "tiangexiang/CurveNet",
    "renrui-zhang": "ZrrSkywalker/Point-M2AE",
    "runpei-dong": "RunpeiDong/ACT",
    "tsung-han-wu": "tsunghan-wu/RandLA-Net-pytorch",
    "wenxuan-wu": "DylanWusee/pointconv_pytorch",
    "xu-ma": "ma-xu/pointMLP-pytorch",
    "xiangdong-zhang": "aHapBean/PCP-MAE",
    "xinge-zhu": "xinge008/Cylinder3D",
    "xu-yan": "yanx27/Pointnet_Pointnet2_pytorch",
    "xumin-yu": "Julie-tang00/Point-BERT",
    "yatian-pang": "Pang-Yatian/Point-MAE",
    "yuenan-hou": "cardwing/Codes-for-PVKD",
    "ze-liu": "zeliu98/Group-Free-3D",
    "zekun-qi": "qizekun/ReCon",
    "zhe-liu": "happinesslz/LION",
    "zheng-qin": "qinzheng93/GeoTransformer",
    "cvmi-lab": "CVMI-Lab/PLA",
    "thang-vu": "thangvubk/SoftGroup",
    "zi-jian-yew": "yewzijian/RegTR",
}

FAIR_SOURCES: Dict[str, str] = {
    "threedetr": "facebookresearch/3detr",
    "sonata": "facebookresearch/sonata",
    "votenet": "facebookresearch/votenet",
}

POINTCEPT_SOURCES: Dict[str, str] = {
    "concerto": "Pointcept/Concerto",
    "utonia": "Pointcept/Utonia",
}

PVCNN_SOURCE = "mit-han-lab/pvcnn"

DATASETS: Dict[str, Dict[str, str]] = {
    "3dmatch": {"title": "3DMatch", "tag": "3dmatch", "bibkey": "zeng20173dmatch"},
    "dales": {"title": "DALES", "tag": "dales", "bibkey": "varney2020dales"},
    "for-instance": {"title": "FOR-instance", "tag": "for-instance", "bibkey": "puliti2023forinstance"},
    "gridnet-hd": {"title": "GridNet-HD", "tag": "gridnet-hd", "bibkey": "carreaud2026gridnethd"},
    "kitti": {"title": "KITTI", "tag": "kitti", "bibkey": "geiger2012kitti"},
    "labeled-hybrid": {"title": "LabeledHybrid", "tag": "labeled-hybrid", "bibkey": "chen2023pointgpt"},
    "modelnet40": {"title": "ModelNet40", "tag": "modelnet40", "bibkey": "wu2015modelnet"},
    "nuscenes": {"title": "nuScenes", "tag": "nuscenes", "bibkey": "caesar2020nuscenes"},
    "parislille3d": {"title": "Paris-Lille-3D", "tag": "parislille3d", "bibkey": "roynard2018parislille3d"},
    "s3dis": {"title": "S3DIS (6-fold)", "tag": "s3dis", "bibkey": "armeni2016s3dis"},
    "s3dis-area1": {"title": "S3DIS (Area 1)", "tag": "s3dis", "bibkey": "armeni2016s3dis"},
    "s3dis-area2": {"title": "S3DIS (Area 2)", "tag": "s3dis", "bibkey": "armeni2016s3dis"},
    "s3dis-area3": {"title": "S3DIS (Area 3)", "tag": "s3dis", "bibkey": "armeni2016s3dis"},
    "s3dis-area4": {"title": "S3DIS (Area 4)", "tag": "s3dis", "bibkey": "armeni2016s3dis"},
    "s3dis-area5": {"title": "S3DIS (Area 5)", "tag": "s3dis", "bibkey": "armeni2016s3dis"},
    "s3dis-area6": {"title": "S3DIS (Area 6)", "tag": "s3dis", "bibkey": "armeni2016s3dis"},
    "scannet": {"title": "ScanNet", "tag": "scannet", "bibkey": "dai2017scannet"},
    "scannet17": {"title": "ScanNet (17 classes)", "tag": "scannet", "bibkey": "dai2017scannet"},
    "scannet20": {"title": "ScanNet (20 classes)", "tag": "scannet", "bibkey": "dai2017scannet"},
    "scannet200": {"title": "ScanNet200", "tag": "scannet200", "bibkey": "dai2017scannet"},
    "scanobjectnn": {"title": "ScanObjectNN", "tag": "scanobjectnn", "bibkey": "uy2019scanobjectnn"},
    "scanobjectnn-augmentedrot-scale75": {
        "title": "ScanObjectNN (PB_T50_RS)",
        "tag": "scanobjectnn",
        "bibkey": "uy2019scanobjectnn",
    },
    "scanobjectnn-hardest": {
        "title": "ScanObjectNN (PB_T50_RS)",
        "tag": "scanobjectnn",
        "bibkey": "uy2019scanobjectnn",
    },
    "scanobjectnn-nobg": {
        "title": "ScanObjectNN (no background)",
        "tag": "scanobjectnn",
        "bibkey": "uy2019scanobjectnn",
    },
    "scanobjectnn-objbg": {"title": "ScanObjectNN (OBJ_BG)", "tag": "scanobjectnn", "bibkey": "uy2019scanobjectnn"},
    "scanobjectnn-objonly": {"title": "ScanObjectNN (OBJ_ONLY)", "tag": "scanobjectnn", "bibkey": "uy2019scanobjectnn"},
    "semantic3d": {"title": "Semantic3D", "tag": "semantic3d", "bibkey": "hackel2017semantic3d"},
    "semantickitti": {"title": "SemanticKITTI", "tag": "semantickitti", "bibkey": "behley2019semantickitti"},
    "shapenet55": {"title": "ShapeNet-55", "tag": "shapenet", "bibkey": "chang2015shapenet"},
    "shapenetpart": {"title": "ShapeNetPart", "tag": "shapenetpart", "bibkey": "yi2016shapenetpart"},
    "structured3d": {"title": "Structured3D", "tag": "structured3d", "bibkey": "zheng2020structured3d"},
    "sunrgbd": {"title": "SUN RGB-D", "tag": "sunrgbd", "bibkey": "song2015sunrgbd"},
    "unlabeled-hybrid": {"title": "UnlabeledHybrid", "tag": "unlabeled-hybrid", "bibkey": "chen2023pointgpt"},
    "toronto3d": {"title": "Toronto-3D", "tag": "toronto3d", "bibkey": "tan2020toronto3d"},
}

TASK_TITLES: Dict[str, str] = {
    "pretraining": "Self-supervised pretraining",
    "classification": "Point cloud classification",
    "semantic-segmentation": "Point cloud semantic segmentation",
    "part-segmentation": "Point cloud part segmentation",
    "instance-segmentation": "Point cloud instance segmentation",
    "open-vocabulary-segmentation": "Open-vocabulary point cloud segmentation",
    "detection": "3D object detection",
    "registration": "Point cloud registration",
}
TASK_SUMMARIES: Dict[str, str] = {
    "pretraining": "self-supervised pretraining",
    "classification": "point cloud classification",
    "semantic-segmentation": "point cloud semantic segmentation",
    "part-segmentation": "point cloud part segmentation",
    "instance-segmentation": "point cloud instance segmentation",
    "open-vocabulary-segmentation": "open-vocabulary point cloud segmentation",
    "detection": "3D object detection",
    "registration": "point cloud registration",
}
TASK_TAGS: Dict[str, str] = {
    "pretraining": "self-supervised",
    "classification": "classification",
    "semantic-segmentation": "segmentation",
    "part-segmentation": "segmentation",
    "instance-segmentation": "instance-segmentation",
    "open-vocabulary-segmentation": "segmentation",
    "detection": "object-detection",
    "registration": "registration",
}
HF_LICENSES: Dict[str, str] = {
    "Apache-2.0": "apache-2.0",
    "BSD-3-Clause": "bsd-3-clause",
    "CC-BY-NC-4.0": "cc-by-nc-4.0",
    "MIT": "mit",
}
MODEL_INDEX_TASKS: Dict[str, str] = {
    "classification": "point-cloud-classification",
    "semantic-segmentation": "point-cloud-segmentation",
    "part-segmentation": "point-cloud-part-segmentation",
    "instance-segmentation": "point-cloud-instance-segmentation",
    "open-vocabulary-segmentation": "point-cloud-segmentation",
    "detection": "3d-object-detection",
    "registration": "point-cloud-registration",
}
BASE_MODELS: Dict[str, str] = {
    "act": "act.pretrain.runpei-dong",
    "concerto-large-lp": "concerto-large.pretrain.pointcept",
    "pcp-mae": "pcp-mae.pretrain.xiangdong-zhang",
    "point-bert-base": "point-bert-base.pretrain.xumin-yu",
    "point-m2ae-base": "point-m2ae-base.pretrain.renrui-zhang",
    "point-mae-base": "point-mae-base.pretrain.yatian-pang",
    "point-mamba-base": "point-mamba-base.pretrain.dingkang-liang",
    "pointgpt-b": "pointgpt-b.labeled-hybrid.guangyan-chen",
    "pointgpt-b.labeled-hybrid.guangyan-chen": "pointgpt-b.pretrain.guangyan-chen",
    "pointgpt-l": "pointgpt-l.labeled-hybrid.guangyan-chen",
    "pointgpt-l.labeled-hybrid.guangyan-chen": "pointgpt-l.pretrain.guangyan-chen",
    "pointgpt-s": "pointgpt-s.pretrain.guangyan-chen",
    "recon": "recon.pretrain.zekun-qi",
    "sonata-lp": "sonata-base.pretrain.fair",
    "utonia-lp": "utonia.pretrain.pointcept",
}
SAMPLE_VALUES: Dict[str, str] = {
    "pos": "torch.randn(num_points, 3)",
    "ref_pos": "torch.randn(num_points, 3)",
    "color": "torch.rand(num_points, 3) * 255",
    "normal": "torch.randn(num_points, 3)",
    "intensity": "torch.rand(num_points, 1)",
    "return_number": "torch.randint(1, 4, (num_points, 1))",
    "number_of_returns": "torch.full((num_points, 1), 3)",
    "timestamp": "torch.zeros(num_points, 1)",
    "gps_time": "torch.zeros(num_points, 1)",
    "norm_pos": "torch.rand(num_points, 3)",
    "category": "torch.tensor(0)",
    "segment": "torch.zeros(num_points, dtype=torch.long)",
    "instance": "torch.zeros(num_points, dtype=torch.long)",
    "superpoint": "torch.randint(0, 64, (num_points,))",
    "face": "torch.randint(0, num_points, (2 * num_points, 3))",
    "block_center": "torch.zeros(3)",
    "scene_max": "torch.ones(3)",
}

KEY_ORDER = (
    "pos",
    "ref_pos",
    "color",
    "normal",
    "intensity",
    "return_number",
    "number_of_returns",
    "timestamp",
    "gps_time",
    "norm_pos",
    "category",
    "segment",
    "instance",
    "superpoint",
)

# Forward parameters whose sample key is named differently: voxel detectors read `voxel`, the reference cloud of a
# registration pair gets its batch index from `collate(cat_keys=["ref_pos"])`.
FORWARD_KEYS: Dict[str, str] = {"voxels": "voxel", "batch_voxel": "batch_pos_voxel", "ref_batch": "batch_ref_pos"}
# Features are optional inputs read with `data.get`, never sample keys.
FEATURE_KEYS = ("x", "ref_x")
# Extras that install from PyPI, whatever the torch and CUDA build.
PYPI_EXTRAS = {"transformers"}
# The vocabulary an open-vocabulary card asks for, by the dataset of the checkpoint.
PROMPTS: Dict[str, Tuple[str, str, str]] = {
    "nuscenes": ("car", "road", "tree"),
    "scannet17": ("chair", "table", "wall"),
    "scannet20": ("chair", "table", "wall"),
}
CUDA_ONLY_MODULES = {
    "centerpoint",
    "concerto",
    "cylinder3d",
    "fcaf3d",
    "forainet",
    "lion",
    "litept",
    "minkunet",
    "octformer",
    "parta2",
    "point_mamba",
    "point_transformer_v3",
    "pv_rcnn",
    "regionplc",
    "second",
    "softgroup",
    "sonata",
    "openscene",
    "spformer",
    "spformer_unet",
    "spunet",
    "spvcnn",
    "tr3d",
    "transfusion",
    "utonia",
    "volt",
    "voxel_rcnn",
    "voxelnext",
}
ARTICLES: Dict[str, str] = {"SPVCNN": "An", "Utonia": "A"}
# Checkpoints released under their own name and paper, keyed by the name before the first `.`: the card names them,
# links their paper and cites it before the architecture's.
CHECKPOINT_PAPERS: Dict[str, Dict[str, str]] = {
    "segment-any-tree": {"title": "SegmentAnyTree", "paper": "2401.15739", "bibkey": "wielgosz2024segmentanytree"},
}
# Facts a checkpoint's registry entry cannot carry: extra training data, or a protocol the scores do not follow.
CHECKPOINT_NOTES: Dict[str, str] = {
    "groupfree3d-l6-o256.sunrgbd.ze-liu": (
        "Trained and scored with the authors' SUN RGB-D protocol, which sizes each ground-truth box by the "
        "axis-aligned extent of the oriented box and keeps its heading. These scores do not compare with detectors "
        "scored against the oriented boxes themselves."
    ),
    "regionplc-sparseunet16.scannet20.cvmi-lab": "Scored on ScanNet over 17 classes, without wall, floor and other furniture: these scores do not compare with 20-class ones.",
    "regionplc-sparseunet16-openscene.scannet20.cvmi-lab": "Scored on ScanNet over 17 classes, without wall, floor and other furniture: these scores do not compare with 20-class ones.",
    "regionplc-sparseunet32.scannet20.cvmi-lab": "Scored on ScanNet over 17 classes, without wall, floor and other furniture: these scores do not compare with 20-class ones.",
    "regionplc-sparseunet32-openscene.scannet20.cvmi-lab": "Scored on ScanNet over 17 classes, without wall, floor and other furniture: these scores do not compare with 20-class ones.",
    "volt-s-joint.scannet20.kadir-yilmaz": "Trained jointly on ScanNet, ScanNet200, ScanNet++ and ARKitScenes, with one classifier per label set; this checkpoint keeps the ScanNet (20 classes) classifier. ScanNet++ and ARKitScenes come with their own non-commercial terms.",
    "volt-s-joint.scannet200.kadir-yilmaz": "Trained jointly on ScanNet, ScanNet200, ScanNet++ and ARKitScenes, with one classifier per label set; this checkpoint keeps the ScanNet200 classifier. ScanNet++ and ARKitScenes come with their own non-commercial terms.",
    "volt-b-joint.scannet20.kadir-yilmaz": "Trained jointly on ScanNet, ScanNet200, ScanNet++ and ARKitScenes, with one classifier per label set; this checkpoint keeps the ScanNet (20 classes) classifier. ScanNet++ and ARKitScenes come with their own non-commercial terms.",
    "volt-b-joint.scannet200.kadir-yilmaz": "Trained jointly on ScanNet, ScanNet200, ScanNet++ and ARKitScenes, with one classifier per label set; this checkpoint keeps the ScanNet200 classifier. ScanNet++ and ARKitScenes come with their own non-commercial terms.",
    "volt-s.nuscenes.kadir-yilmaz": (
        "The `simple/` metrics are single-pass scores on the validation split. The authors report 80.49 mIoU in a "
        "single pass and 81.11 with their 10-view test-time augmentation."
    ),
    "volt-s.semantickitti.kadir-yilmaz": (
        "The `simple/` metrics are single-pass scores on the validation split. The authors report 69.39 mIoU in a "
        "single pass and 70.30 with their 10-view test-time augmentation."
    ),
    "ptv3-ppt.scannet20.pointcept": (
        "Trained jointly on ScanNet and Structured3D with "
        "[Point Prompt Training](https://arxiv.org/abs/2308.09718): one set of normalization layers per dataset, "
        "and a head that scored the classes against the CLIP ViT-B/16 text embeddings of their names. This checkpoint "
        "keeps the ScanNet normalization layers and loads the head as one linear layer over the 20 ScanNet classes: it "
        "predicts the same classes, with less sharp probabilities."
    ),
    "ptv3-ppt.s3dis-area5.pointcept": (
        "Trained jointly on ScanNet, S3DIS (Area 5 held out) and Structured3D with "
        "[Point Prompt Training](https://arxiv.org/abs/2308.09718): one set of normalization layers per dataset, "
        "and a head that scored the classes against the CLIP ViT-B/16 text embeddings of their names. This checkpoint "
        "keeps the S3DIS normalization layers and loads the head as one linear layer over the 13 S3DIS classes: it "
        "predicts the same classes, with less sharp probabilities."
    ),
    "ptv3-ppt.scannet20.labelmaker": (
        "Trained jointly on ScanNet, ScanNet200, ScanNet++, Structured3D and ARKit LabelMaker (ARKitScenes with "
        "automatic labels) with [Point Prompt Training](https://arxiv.org/abs/2308.09718): one set of "
        "normalization layers and one classifier per label set. This checkpoint keeps those of "
        "ScanNet (20 classes). ScanNet++ and ARKitScenes come with their own non-commercial terms."
    ),
    "ptv3-ppt.scannet200.labelmaker": (
        "Trained jointly on ScanNet, ScanNet200, ScanNet++, Structured3D and ARKit LabelMaker (ARKitScenes with "
        "automatic labels) with [Point Prompt Training](https://arxiv.org/abs/2308.09718): one set of "
        "normalization layers and one classifier per label set. This checkpoint keeps those of "
        "ScanNet200. ScanNet++ and ARKitScenes come with their own non-commercial terms."
    ),
}
# Side, in the dataset's units, of the flat synthetic patch a registration card pairs: a Gaussian cloud is far
# sparser than a scan and floods the coarse matching with superpoints.
REGISTRATION_EXTENTS: Dict[str, float] = {"3dmatch": 2.0, "kitti": 60.0, "modelnet40": 1.0}


def load_papers() -> Dict[str, Dict[str, str]]:
    """Load the cached paper metadata keyed by arXiv identifier or slug."""
    with PAPERS_PATH.open() as stream:
        papers: Dict[str, Dict[str, str]] = json.load(stream)
    return papers


def load_bibtex() -> Dict[str, str]:
    """Split `references/refs.bib` into its entries, keyed by citation key."""
    text = REFS_PATH.read_text()
    entries: Dict[str, str] = {}
    for match in re.finditer(r"^@\w+\{([^,]+),", text, flags=re.MULTILINE):
        depth, index = 0, text.index("{", match.start())
        for index, char in enumerate(text[match.start() :], start=match.start()):
            depth += (char == "{") - (char == "}")
            if depth == 0 and char == "}":
                break
        entries[match.group(1)] = text[match.start() : index + 1]
    return entries


def paper_key(module: str) -> Optional[str]:
    """Read the `{{ paper(...) }}` identifier a model module declares in its header."""
    source = (ROOT_DIR / "src" / "torch_pointcloud" / "models" / f"{module}.py").read_text()
    match = re.search(r'paper\("([^"]+)"', source)
    return match.group(1) if match else None


def paper_url(key: str, papers: Dict[str, Dict[str, str]]) -> str:
    """Resolve a paper identifier to its canonical URL."""
    return papers.get(key, {}).get("url") or f"https://arxiv.org/abs/{key}"


def weight_source(module: str, author: str) -> str:
    """Return the upstream repository the checkpoint was converted from."""
    if author == "fair":
        return FAIR_SOURCES[module]
    if module in POINTCEPT_SOURCES:
        return POINTCEPT_SOURCES[module]
    if module in ("pvcnn", "pvcnn2") or (module == "pointnet2" and author == "mit-han-lab"):
        return PVCNN_SOURCE
    if module == "forainet" and author == "prs-eth":
        return "prs-eth/ForAINet"
    if module == "predator" and author == "prs-eth":
        return "prs-eth/OverlapPredator"
    return WEIGHT_SOURCES[author]


def source_link(source: str) -> str:
    """Markdown link to the upstream release: a GitHub `owner/repo`, or a full URL (e.g. a Hugging Face repository)."""
    if source.startswith("https://"):
        return f"[{source.split('/', 3)[-1]}]({source})"
    return f"[{source}](https://github.com/{source})"


def step_keys(step: Any, attrs: Any) -> set:
    """Collect the sample keys a transform step names through `attrs`."""
    keys: set = set()
    for attr in attrs:
        value = getattr(step, attr, None)
        if isinstance(value, str):
            keys.add(value)
        elif isinstance(value, (list, tuple)):
            keys.update(item for item in value if isinstance(item, str))
    return keys


def sample_keys(transform: Optional[Any], model: Any) -> List[str]:
    """List the sample keys a checkpoint needs, minus the ones its transform (`dst_*` keys) or `collate` produces."""
    steps = [] if transform is None else transform.transforms if isinstance(transform, Compose) else [transform]
    produced: set = {"batch", "batch_ref_pos", "batch_pos_voxel", "batch_inverse"}
    needed: List[str] = []
    for step in steps:
        named = [attr for attr in vars(step) if attr == "keys" or attr.endswith(("_key", "_keys"))]
        reads = [attr for attr in named if not attr.startswith("dst_")]
        writes = [attr for attr in named if attr.startswith("dst_")]
        for key in sorted(step_keys(step, reads)):
            if key not in produced and key not in needed:
                needed.append(key)
        produced |= step_keys(step, writes)
    for name in forward_parameters(model.forward) + optional_forward_parameters(model, model.forward):
        key = FORWARD_KEYS.get(name, name)
        if key not in FEATURE_KEYS and key != "depth" and key not in produced and key not in needed:
            needed.append(key)
    return sorted(needed, key=lambda key: (KEY_ORDER.index(key) if key in KEY_ORDER else len(KEY_ORDER), key))


def forward_parameters(forward: Any) -> List[str]:
    """List the parameters a forward method requires, in call order."""
    parameters = inspect.signature(forward).parameters.items()
    return [name for name, parameter in parameters if parameter.default is inspect.Parameter.empty]


def optional_forward_parameters(model: Any, forward: Any) -> List[str]:
    """List the optional parameters of a forward method a card passes anyway: only `pos`."""
    parameters = inspect.signature(forward).parameters.items()
    optional = [name for name, parameter in parameters if parameter.default is not inspect.Parameter.empty]
    return [n for n in optional if n == "pos"]


def forward_call(model: Any, task: Task, method: str = "forward", output: Optional[str] = None) -> str:
    """Build a call to `model.<method>`, from the required parameters of its own signature."""
    arguments = []
    for name in forward_parameters(getattr(model, method)):
        if name in FEATURE_KEYS:
            arguments.append(f'data.get("{name}")')
        elif name == "depth":
            arguments.append('data["octree"].depth')
        else:
            arguments.append(f'data["{FORWARD_KEYS.get(name, name)}"]')
    arguments += [f'{name}=data["{name}"]' for name in optional_forward_parameters(model, getattr(model, method))]
    returns = inspect.signature(model.forward).return_annotation
    if task == "open-vocabulary-segmentation":
        output = output or "embeddings"
    output = output or ("logits" if returns in (Tensor, "Tensor") else "out")
    callee = "model" if method == "forward" else f"model.{method}"
    call = f"{output} = {callee}({', '.join(arguments)})"
    if len(call) <= 96:
        return f"    {call}"
    joined = ",\n".join(f"        {argument}" for argument in arguments)
    return f"    {output} = {callee}(\n{joined},\n    )"


def metric_type(metric: str) -> str:
    """Map a registry metric name to its Hub `model-index` metric type."""
    if metric.startswith(("mAP", "AP/")):
        return "map"
    if metric.endswith("mIoU"):
        return "mean_iou"
    if metric.endswith(("RR", "FMR")):
        return "recall"
    if metric.endswith("IR"):
        return "inlier_ratio"
    if metric.endswith(("RRE", "RTE", "RMSE")):
        return metric.rsplit("/", 1)[-1].lower()
    return "accuracy"


def extras(name: str, module: str, hparams: Dict[str, Any]) -> List[str]:
    """List the optional packages a checkpoint needs, adding `flash-attn` when it is registered with it."""
    packages = list(MODULE_EXTRAS.get(name, MODULE_EXTRAS.get(module, ())))
    if hparams.get("use_flash_attn"):
        packages.append("flash-attn")
    return packages


def install(name: str, module: str, hparams: Dict[str, Any]) -> str:
    """Build the install section: the package, and the optional builds this checkpoint additionally needs."""
    packages = extras(name, module, hparams)
    from_pypi = [package for package in packages if package in PYPI_EXTRAS]
    packages = [package for package in packages if package not in PYPI_EXTRAS]
    block = f"```bash\npip install {' '.join(['torch-pointcloud', *from_pypi])}\n```"
    if not packages:
        return block
    names = ", ".join(f"`{package}`" for package in packages[:-1])
    names = f"{names} and `{packages[-1]}`" if names else f"`{packages[-1]}`"
    verb = "needs" if len(packages) == 1 else "need"
    return (
        f"{block}\n\nThis checkpoint also needs {names}, which {verb} a build matching your torch and CUDA: "
        f"see the [installation guide]({INSTALL_URL})."
    )


def base_model(name: str, task: Task) -> Optional[str]:
    """Return the registered pretraining checkpoint a fine-tuned checkpoint descends from, if any."""
    parent = BASE_MODELS.get(name, BASE_MODELS.get(name.split(".")[0]))
    return parent if parent and parent != name and task != "pretraining" else None


def card_metrics(weights: WeightsDict) -> List[Tuple[str, float]]:
    """The registered metrics of a checkpoint as `(name, value)` pairs, empty for pretraining-only weights."""
    return [(metric, float(value)) for metric, value in (weights.get("metrics") or {}).items()]


def frontmatter(name: str, task: Task, module: str, weights: WeightsDict, metrics: List[Tuple[str, float]]) -> str:
    """Build the Hugging Face metadata block of a card."""
    lines = [f"license: {HF_LICENSES[weights['license']]}", "library_name: torch-pointcloud", "tags:"]
    architecture_tag = ARCHITECTURES[module].get("tag", module.replace("_", "-"))
    for tag in ["point-cloud", "3d", "pytorch", "torch-pointcloud", architecture_tag, TASK_TAGS[task]]:
        lines.append(f"- {tag}")
    dataset = weights.get("dataset")
    if dataset:
        lines += ["datasets:", f"- {DATASETS[dataset]['tag']}"]
    parent = base_model(name, task)
    if parent:
        lines.append(f"base_model: {HF_NAMESPACE}/{parent}")
    if metrics and dataset and task in MODEL_INDEX_TASKS:
        lines += [
            "model-index:",
            f"- name: {name}",
            "  results:",
            "  - task:",
            f"      type: {MODEL_INDEX_TASKS[task]}",
            "    dataset:",
            f"      name: {DATASETS[dataset]['title']}",
            f"      type: {DATASETS[dataset]['tag']}",
            "    metrics:",
        ]
        for metric, value in metrics:
            lines += [f"    - name: {metric}", f"      type: {metric_type(metric)}", f"      value: {value:g}"]
    return "---\n" + "\n".join(lines) + "\n---"


def collate_arguments(model: Any) -> str:
    """The extra `collate` arguments a checkpoint's inputs need, read off the names of its forward parameters."""
    parameters = forward_parameters(model.forward)
    arguments = ""
    # A voxel detector indexes its batch by voxel, not by point, so `collate` counts the voxels.
    if "voxels" in parameters:
        arguments = ', batch_from="pos_voxel"'
    # A detector taking a `batch_voxel` index gets it by collating the voxel coordinates as a `cat_keys` entry.
    if "batch_voxel" in parameters:
        arguments = ', cat_keys=["pos_voxel"]'
    # The reference cloud of a registration pair is ragged, so it collates as a `cat_keys` entry.
    if "ref_pos" in parameters:
        arguments += ', cat_keys=["ref_pos"]'
    # Per-point maps of a voxel model (`inverse`) are ragged too: their `batch_inverse` is the point batch.
    if "batch_inverse" in parameters:
        arguments += ', cat_keys=["inverse"]'
    return arguments


def sample_lines(task: Task, model: Any, transform: Optional[Any], dataset: Optional[str]) -> List[str]:
    """The lines of the usage snippet that build the synthetic `sample` dict."""
    if task == "registration":
        assert dataset is not None
        extent = REGISTRATION_EXTENTS[dataset]
        return [
            "# synthetic pair: a surface patch at the scale of the training scans, the source shifted off the reference",
            "num_points = 8192",
            f"extent = torch.tensor([{extent:g}, {extent:g}, {extent / 50:g}])",
            "sample = {",
            '    "pos": torch.rand(num_points, 3) * extent + 0.1 * extent,',
            '    "ref_pos": torch.rand(num_points, 3) * extent,',
            "}",
        ]
    lines = ["# synthetic sample with the keys a dataset provides", "num_points = 8192", "sample = {"]
    lines += [f'    "{key}": {SAMPLE_VALUES[key]},' for key in sample_keys(transform, model)]
    lines.append("}")
    return lines


def usage(name: str, task: Task, module: str, model: Any, transform: Optional[Any], dataset: Optional[str]) -> str:
    """Build the inference snippet of a card: create the model, build a sample, collate it, run the forward."""
    cuda = module in CUDA_ONLY_MODULES
    lines = [
        "```python",
        "import torch",
        "import torch_pointcloud as tp",
        "from torch_pointcloud.utils.data import collate",
    ]
    if task == "open-vocabulary-segmentation":
        lines.append("from transformers import AutoTokenizer, CLIPTextModelWithProjection")
    lines += [
        "",
        "model, info = tp.create_model(",
        f'    "{name}",',
        "    pretrained=True,",
        "    return_info=True,",
        ")",
        "model = model.cuda().eval()  # GPU-only kernels" if cuda else "model = model.eval()",
        "",
    ]

    lines += sample_lines(task, model, transform, dataset)
    collate_extra = collate_arguments(model)
    if transform is not None:
        lines += ['data = info["transform"](sample)', f"data = collate([data]{collate_extra})"]
    else:
        lines.append(f"data = collate([sample]{collate_extra})")
    if cuda:
        lines.append("data = {key: value.cuda() for key, value in data.items()}")

    lines += ["", "with torch.no_grad():", forward_call(model, task)]
    if task == "registration":
        lines.append("    registration = model.decode(out)  # transform (B, 4, 4) and the correspondences")
    if task == "instance-segmentation":
        lines.append("    instances = model.decode(out)  # mask_index (2, M), labels, scores and batch (K,)")
    if task == "open-vocabulary-segmentation":
        assert dataset is not None
        names = ", ".join(f'"{prompt}"' for prompt in PROMPTS[dataset])
        lines += [
            "",
            "# label every point with the nearest prompt of a vocabulary of your choice",
            'weights = info["weights"]',
            'text_model, revision = weights["text_model"], weights["text_revision"]',
            "tokenizer = AutoTokenizer.from_pretrained(text_model, revision=revision)",
            "text_encoder = CLIPTextModelWithProjection.from_pretrained(text_model, revision=revision)",
            f'prompts = [weights["prompt_template"].format(name) for name in ({names})]',
            "with torch.no_grad():",
            '    text = text_encoder(**tokenizer(prompts, padding=True, return_tensors="pt")).text_embeds',
            f"text = torch.nn.functional.normalize(text, dim=1){'.cuda()' if cuda else ''}",
            "similarity = embeddings @ text.t()  # (N, 3) cosine similarities of unit vectors",
            "labels = similarity.argmax(dim=1)",
        ]
    lines.append("```")
    return "\n".join(lines)


def features(task: Task, module: str, model: Any) -> Optional[str]:
    """Build the feature-extraction snippet, or `None` when the checkpoint has no head to drop."""
    shape = {
        "classification": "(B, {})",
        "semantic-segmentation": "(N, {})",
        "part-segmentation": "(N, {})",
        "open-vocabulary-segmentation": "(N, {})",
    }
    output = "embeddings" if task == "classification" else "features"
    if task == "instance-segmentation" and "superpoint" in forward_parameters(model.forward):
        backbone = forward_call(model, task, "forward_features", "features, superpoint, superpoint_batch")
        comment = f"# {model.num_features} channels per superpoint"
        return "\n".join(["```python", "with torch.no_grad():", f"{backbone}  {comment}", "```"])
    if task == "instance-segmentation":
        backbone = forward_call(model, task, "forward_features", output)
        per_point = "inverse" in forward_parameters(model.forward_features)
        comment = f"# (N, {model.num_features}) per point" if per_point else f"# (V, {model.num_features}) per voxel"
        return "\n".join(["```python", "with torch.no_grad():", f"{backbone}  {comment}", "```"])
    if task == "detection":
        backbone = forward_call(model, task, "forward_features", output)
        return "\n".join(["```python", "with torch.no_grad():", f"{backbone}  # {model.num_features} channels", "```"])
    if task not in shape:
        return None
    backbone = forward_call(model, task, "forward_features", output)
    headless = forward_call(model, task, "forward", output) + f"  # {shape[task].format(model.num_features)}"
    lines = [
        "```python",
        "with torch.no_grad():",
        backbone,
        "",
        "model.reset_classifier(num_classes=0)",
        "with torch.no_grad():",
        headless,
        "```",
    ]
    return "\n".join(lines)


def citation(name: str, module: str, dataset: Optional[str], bibtex: Dict[str, str]) -> str:
    """Build the BibTeX block of a card: the checkpoint's own paper, the architecture, the benchmark, and this
    package."""
    keys = [ARCHITECTURES[module]["bibkey"]]
    checkpoint_paper = CHECKPOINT_PAPERS.get(name.split(".")[0])
    if checkpoint_paper:
        keys.insert(0, checkpoint_paper["bibkey"])
    dataset_key = DATASETS.get(dataset or "", {}).get("bibkey")
    if dataset_key and dataset_key not in keys:
        keys.append(dataset_key)
    entries = [bibtex[key] for key in keys] + [PACKAGE_BIBTEX]
    return "```bibtex\n" + "\n\n".join(entries) + "\n```"


def summary(name: str, task: Task, module: str, weights: WeightsDict, dataset_title: Optional[str]) -> str:
    """The paragraph under the title, with the non-commercial notice when the license calls for one."""
    architecture = ARCHITECTURES[module]
    arch_title = architecture["title"]
    article = ARTICLES.get(arch_title, "An" if arch_title[0] in "AEIOU" else "A")
    text = f"{article} {arch_title} {TASK_SUMMARIES[task]} model ({architecture['summary']})."

    checkpoint_paper = CHECKPOINT_PAPERS.get(name.split(".")[0])
    if checkpoint_paper:
        text += f" Released as {checkpoint_paper['title']}."
    if dataset_title:
        verb = {"pretraining": "Pretrained", "open-vocabulary-segmentation": "Distilled"}.get(task, "Trained")
        verb = architecture.get("verb", verb)
        text += f" {verb} on {dataset_title}."
    if weights["license"] == "CC-BY-NC-4.0":
        source = weight_source(module, weights["author"])
        text += (
            f"\n\n> **Non-commercial.** These weights are released by {source_link(source)} under "
            "CC BY-NC 4.0 and may be used for research and evaluation only."
        )
    return text


def model_stats(model: Any, task: Task, weights: WeightsDict) -> List[str]:
    """The Model Stats bullets, read off the instantiated model."""
    stats = [f"  - Params (M): {sum(p.numel() for p in model.parameters()) / 1e6:.1f}"]
    if getattr(model, "in_channels", None):
        stats.append(f"  - Input channels: {model.in_channels}")
    if getattr(model, "num_classes", None):
        stats.append(f"  - Classes: {model.num_classes}")
    if getattr(model, "embed_dim", None) and task == "open-vocabulary-segmentation":
        stats.append(f"  - Embedding: {model.embed_dim}, aligned with `{weights['text_model']}`")
    if task != "pretraining" and getattr(model, "num_features", None):
        stats.append(f"  - Features: {model.num_features}")
    return stats


def details(
    name: str,
    task: Task,
    module: str,
    model: Any,
    weights: WeightsDict,
    dataset_title: Optional[str],
    metrics: List[Tuple[str, float]],
    papers: Dict[str, Dict[str, str]],
) -> str:
    """The Model Details list: type, stats, dataset, metrics, paper, weight source and library."""
    checkpoint_paper = CHECKPOINT_PAPERS.get(name.split(".")[0])
    key = checkpoint_paper["paper"] if checkpoint_paper else paper_key(module)
    assert key is not None
    source = weight_source(module, weights["author"])

    lines = [f"- **Model Type:** {TASK_TITLES[task]}", "- **Model Stats:**", *model_stats(model, task, weights)]
    if dataset_title:
        lines.append(f"- **Dataset:** {dataset_title}")
    if metrics:
        lines.append("- **Metrics:** " + ", ".join(f"{metric} {value:g}" for metric, value in metrics))
    lines += [
        f"- **Paper:** [{papers[key]['title']}]({paper_url(key, papers)})",
        f"- **Converted from:** {source_link(source)} ({weights['license']})",
        f"- **Library:** [torch-pointcloud]({REPO_URL})",
    ]
    return "\n".join(lines)


def render(name: str, task: Task, papers: Dict[str, Dict[str, str]], bibtex: Dict[str, str]) -> str:
    """Render the complete model card of one registered checkpoint."""
    entry = _REGISTERED_MODELS[task][name]
    weights = entry["weights"]
    assert weights is not None
    module = entry["fn"].__module__.rsplit(".", 1)[-1]
    model = create_model(name, task=task)
    dataset = weights.get("dataset")
    dataset_title = DATASETS[dataset]["title"] if dataset else None
    metrics = card_metrics(weights)

    sections = [
        frontmatter(name, task, module, weights, metrics),
        f"# Model card for {name}",
        summary(name, task, module, weights, dataset_title),
        "## Model Details",
        details(name, task, module, model, weights, dataset_title, metrics, papers),
    ]
    if name in CHECKPOINT_NOTES:
        sections.append(CHECKPOINT_NOTES[name])
    sections += ["## Install", install(name, module, entry["hparams"])]
    sections += ["## Usage", usage(name, task, module, model, entry["transform"], dataset)]
    extraction = features(task, module, model)
    if extraction:
        sections += ["## Feature extraction", extraction]
    sections += ["## Citation", citation(name, module, dataset, bibtex)]
    return "\n\n".join(sections) + "\n"


def build(out_dir: Optional[Path], only: str) -> None:
    """Write a card for every registered checkpoint matching `only` that ships pretrained weights."""
    papers, bibtex = load_papers(), load_bibtex()
    written = 0
    for name, (task, entry) in registered_checkpoints(only).items():
        weights = entry["weights"]
        assert weights is not None
        path = card_path(weights, out_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render(name, task, papers, bibtex))
        written += 1
    print(f"Wrote {written} model cards to {Path(out_dir or MODELS_DIR).as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Hugging Face model cards for the pretrained checkpoints.")
    parser.add_argument("--only", default="*", help="Glob over checkpoint names (default: all).")
    parser.add_argument("--out", default=None, type=Path, help="Write elsewhere than the models cache.")
    args = parser.parse_args()
    build(args.out, args.only)


if __name__ == "__main__":
    main()
