"""Run every example script end to end on the dummy datasets shipped under `tests/data/datasets`."""

import importlib.util
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from typing import Iterator, Tuple

import pytest

from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.imports import (
    _CUDA_AVAILABLE,
    _DWCONV_AVAILABLE,
    _FLASH_ATTN_AVAILABLE,
    _LASPY_AVAILABLE,
    _MAMBA_SSM_AVAILABLE,
    _OCNN_AVAILABLE,
    _PYG_LIB_AVAILABLE,
    _SPCONV_AVAILABLE,
    _TORCHSPARSE_AVAILABLE,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"
DATASETS_DIR = Path(__file__).resolve().parents[1] / "data" / "datasets"
TIMEOUT = 900

_REQUIRES_CUDA = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
_REQUIRES_SPCONV = pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
_REQUIRES_TORCHSPARSE = pytest.mark.skipif(not _TORCHSPARSE_AVAILABLE, reason="torchsparse is not installed")
_REQUIRES_OCNN = pytest.mark.skipif(not _OCNN_AVAILABLE, reason="ocnn is not installed")
_REQUIRES_DWCONV = pytest.mark.skipif(not _DWCONV_AVAILABLE, reason="dwconv is not installed")
_REQUIRES_MAMBA = pytest.mark.skipif(not _MAMBA_SSM_AVAILABLE, reason="mamba-ssm is not installed")
_REQUIRES_PYG_LIB = pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
_REQUIRES_LASPY = pytest.mark.skipif(not _LASPY_AVAILABLE, reason="laspy is not installed")
_REQUIRES_FLASH_ATTN = pytest.mark.skipif(not _FLASH_ATTN_AVAILABLE, reason="flash-attn is not installed")

_CLUSTER = (_REQUIRES_PYG_LIB,)
_GPU_SPCONV = (_REQUIRES_SPCONV, _REQUIRES_CUDA)
_GPU_TORCHSPARSE = (_REQUIRES_TORCHSPARSE, _REQUIRES_CUDA)
_GPU_OCTREE = (_REQUIRES_OCNN, _REQUIRES_DWCONV, _REQUIRES_CUDA)
_GPU_MAMBA = (_REQUIRES_MAMBA, _REQUIRES_CUDA, _REQUIRES_PYG_LIB)
_GPU_FLASH_ATTN = (_REQUIRES_FLASH_ATTN, _REQUIRES_CUDA)

# Benchmarks load registry weights, so they also carry the `pretrained` marker. Checkpoints without a dummy
# dataset here (SUN RGB-D, ScanNet200, the KITTI split files) and the unreleased SphereFormer weights have no row.
BENCHMARKS = [
    pytest.param("spunet/segmentation_scannet_benchmark.py", ("--limit", "1"), marks=_GPU_SPCONV, id="spunet/scannet"),
    pytest.param(
        "spformer_unet/segmentation_scannet_benchmark.py",
        ("--limit", "1"),
        marks=_GPU_SPCONV,
        id="spformer_unet/scannet",
    ),
    pytest.param("kpconv/segmentation_s3dis_benchmark.py", ("--limit", "1"), marks=_CLUSTER, id="kpconv/s3dis"),
    pytest.param(
        "kpconv/segmentation_semantickitti_benchmark.py",
        ("--limit", "1"),
        marks=_CLUSTER,
        id="kpconv/semantickitti",
    ),
    pytest.param("kpconv/segmentation_toronto3d_benchmark.py", (), marks=_CLUSTER, id="kpconv/toronto3d"),
    pytest.param("kpconv/segmentation_parislille3d_benchmark.py", (), marks=_CLUSTER, id="kpconv/parislille3d"),
    pytest.param("pointnext/segmentation_s3dis_benchmark.py", ("--limit", "1"), marks=_CLUSTER, id="pointnext/s3dis"),
    pytest.param(
        "pointnext/part_segmentation_shapenetpart_benchmark.py",
        ("--limit", "4"),
        marks=_CLUSTER,
        id="pointnext/shapenetpart",
    ),
    pytest.param(
        "pointnext/classification_scanobjectnn_benchmark.py",
        ("--model", "pointnext-sm.scanobjectnn-hardest.openpoints", "--limit", "8"),
        marks=_CLUSTER,
        id="pointnext/scanobjectnn",
    ),
    pytest.param("pointnet/segmentation_s3dis_benchmark.py", ("--limit", "1"), id="pointnet/s3dis"),
    pytest.param("pointnet/classification_modelnet40_benchmark.py", ("--limit", "4"), id="pointnet/modelnet40"),
    pytest.param(
        "pointnet/classification_scanobjectnn_benchmark.py",
        ("--limit", "8"),
        marks=_CLUSTER,
        id="pointnet/scanobjectnn",
    ),
    pytest.param(
        "pointnet2/segmentation_s3dis_benchmark.py",
        ("--model", "pointnet2.s3dis-area5.xu-yan", "--limit", "1"),
        marks=_CLUSTER,
        id="pointnet2/s3dis-xu-yan",
    ),
    pytest.param(
        "pointnet2/segmentation_s3dis_benchmark.py",
        ("--model", "pointnet2.s3dis-area5.openpoints", "--limit", "1"),
        marks=_CLUSTER,
        id="pointnet2/s3dis-openpoints",
    ),
    pytest.param(
        "pointnet2/classification_modelnet40_benchmark.py",
        ("--model", "pointnet2-msg.modelnet40.xu-yan", "--limit", "8"),
        marks=_CLUSTER,
        id="pointnet2/modelnet40",
    ),
    pytest.param(
        "pointnet2/classification_scanobjectnn_benchmark.py",
        ("--model", "pointnet2.scanobjectnn-hardest.openpoints", "--limit", "8"),
        marks=_CLUSTER,
        id="pointnet2/scanobjectnn",
    ),
    pytest.param("pvcnn/segmentation_s3dis_benchmark.py", ("--limit", "1"), marks=_CLUSTER, id="pvcnn/s3dis"),
    pytest.param(
        "pvcnn/part_segmentation_shapenetpart_benchmark.py",
        ("--limit", "4", "--num-votes", "2"),
        marks=_CLUSTER,
        id="pvcnn/shapenetpart",
    ),
    pytest.param(
        "pointnet2/part_segmentation_shapenetpart_benchmark.py",
        ("--model", "pointnet2-msg.shapenetpart.mit-han-lab", "--limit", "4", "--num-votes", "2"),
        marks=_CLUSTER,
        id="pointnet2/shapenetpart",
    ),
    pytest.param("sonata/segmentation_scannet_benchmark.py", ("--limit", "1"), marks=_GPU_SPCONV, id="sonata/scannet"),
    pytest.param(
        "concerto/segmentation_scannet_benchmark.py", ("--limit", "1"), marks=_GPU_SPCONV, id="concerto/scannet"
    ),
    pytest.param("utonia/segmentation_scannet_benchmark.py", ("--limit", "1"), marks=_GPU_SPCONV, id="utonia/scannet"),
    pytest.param(
        "point_transformer_v3/segmentation_scannet_benchmark.py",
        ("--model", "ptv3-base.scannet20.pointcept", "--limit", "1"),
        marks=_GPU_SPCONV,
        id="ptv3/scannet",
    ),
    pytest.param(
        "point_transformer_v3/segmentation_dales_benchmark.py",
        ("--model", "ptv3.dales.jayakumar-pujar", "--limit", "1"),
        marks=_GPU_SPCONV,
        id="ptv3/dales",
    ),
    pytest.param(
        "point_transformer_v3/segmentation_nuscenes_benchmark.py",
        ("--model", "ptv3-base.nuscenes.pointcept", "--split", "mini", "--limit", "1"),
        marks=_GPU_SPCONV,
        id="ptv3/nuscenes",
    ),
    pytest.param(
        "point_transformer_v3/segmentation_nuscenes_benchmark.py",
        ("--model", "ptv3-base.nuscenes.pointcept", "--split", "mini", "--limit", "1", "--simple"),
        marks=_GPU_SPCONV,
        id="ptv3/nuscenes-simple",
    ),
    pytest.param("volt/segmentation_scannet_benchmark.py", ("--limit", "1"), marks=_GPU_FLASH_ATTN, id="volt/scannet"),
    pytest.param(
        "volt/segmentation_scannet_benchmark.py",
        ("--limit", "1", "--simple"),
        marks=_GPU_FLASH_ATTN,
        id="volt/scannet-simple",
    ),
    pytest.param(
        "volt/segmentation_nuscenes_benchmark.py",
        ("--split", "mini", "--limit", "1"),
        marks=_GPU_FLASH_ATTN,
        id="volt/nuscenes",
    ),
    pytest.param(
        "volt/segmentation_nuscenes_benchmark.py",
        ("--split", "mini", "--limit", "1", "--simple"),
        marks=_GPU_FLASH_ATTN,
        id="volt/nuscenes-simple",
    ),
    pytest.param(
        "volt/segmentation_semantickitti_benchmark.py",
        ("--limit", "1"),
        marks=_GPU_FLASH_ATTN,
        id="volt/semantickitti",
    ),
    pytest.param(
        "volt/segmentation_semantickitti_benchmark.py",
        ("--limit", "1", "--simple"),
        marks=_GPU_FLASH_ATTN,
        id="volt/semantickitti-simple",
    ),
    pytest.param(
        "point_transformer_v3/segmentation_gridnethd_benchmark.py",
        ("--model", "ptv3.gridnet-hd.heig-vd-geo", "--limit", "1"),
        marks=(*_GPU_SPCONV, _REQUIRES_LASPY),
        id="ptv3/gridnethd",
    ),
    pytest.param(
        "litept/segmentation_scannet_benchmark.py",
        ("--model", "litept-small.scannet20.prs-eth", "--limit", "1"),
        marks=_GPU_SPCONV,
        id="litept/scannet",
    ),
    pytest.param(
        "litept/segmentation_nuscenes_benchmark.py",
        ("--model", "litept-small.nuscenes.prs-eth", "--split", "mini", "--limit", "1"),
        marks=_GPU_SPCONV,
        id="litept/nuscenes",
    ),
    pytest.param(
        "litept/segmentation_nuscenes_benchmark.py",
        ("--model", "litept-small.nuscenes.prs-eth", "--split", "mini", "--limit", "1", "--simple"),
        marks=_GPU_SPCONV,
        id="litept/nuscenes-simple",
    ),
    pytest.param(
        "point_transformer/segmentation_s3dis_benchmark.py",
        ("--limit", "1"),
        marks=_CLUSTER,
        id="point_transformer/s3dis",
    ),
    pytest.param(
        "randlanet/segmentation_fractal_benchmark.py",
        ("--limit", "2"),
        marks=(_REQUIRES_PYG_LIB, _REQUIRES_LASPY),
        id="randlanet/fractal",
    ),
    pytest.param(
        "randlanet/segmentation_semantickitti_benchmark.py",
        ("--limit", "1"),
        marks=_CLUSTER,
        id="randlanet/semantickitti",
    ),
    pytest.param("randlanet/segmentation_s3dis_benchmark.py", ("--limit", "1"), marks=_CLUSTER, id="randlanet/s3dis"),
    pytest.param("randlanet/segmentation_toronto3d_benchmark.py", (), marks=_CLUSTER, id="randlanet/toronto3d"),
    pytest.param("randlanet/segmentation_parislille3d_benchmark.py", (), marks=_CLUSTER, id="randlanet/parislille3d"),
    pytest.param(
        "randlanet/segmentation_semantic3d_benchmark.py",
        ("--scenes", "bildstein_station1_xyz_intensity_rgb"),
        marks=_CLUSTER,
        id="randlanet/semantic3d",
    ),
    pytest.param(
        "minkunet/segmentation_semantickitti_benchmark.py",
        ("--limit", "1"),
        marks=_GPU_SPCONV,
        id="minkunet/semantickitti",
    ),
    pytest.param(
        "spvcnn/segmentation_semantickitti_benchmark.py",
        ("--limit", "1"),
        marks=_GPU_TORCHSPARSE,
        id="spvcnn/semantickitti",
    ),
    pytest.param(
        "cylinder3d/segmentation_semantickitti_benchmark.py",
        ("--limit", "1"),
        marks=_GPU_SPCONV,
        id="cylinder3d/semantickitti",
    ),
    pytest.param(
        "cylinder3d/segmentation_nuscenes_benchmark.py",
        ("--split", "mini", "--limit", "1"),
        marks=_GPU_SPCONV,
        id="cylinder3d/nuscenes",
    ),
    pytest.param("dgcnn/segmentation_scannet_benchmark.py", ("--limit", "1"), marks=_CLUSTER, id="dgcnn/scannet"),
    pytest.param(
        "geotransformer/registration_3dmatch_benchmark.py",
        ("--limit", "2"),
        marks=_CLUSTER,
        id="geotransformer/3dmatch",
    ),
    pytest.param(
        "geotransformer/registration_3dmatch_benchmark.py",
        ("--benchmark", "3DLoMatch", "--limit", "2"),
        marks=_CLUSTER,
        id="geotransformer/3dlomatch",
    ),
    pytest.param(
        "geotransformer/registration_modelnet40_benchmark.py",
        ("--batch-size", "2"),
        marks=_CLUSTER,
        id="geotransformer/modelnet40",
    ),
    pytest.param(
        "geotransformer/registration_kitti_benchmark.py",
        ("--limit", "2"),
        marks=_CLUSTER,
        id="geotransformer/kitti",
    ),
    pytest.param(
        "predator/registration_3dmatch_benchmark.py",
        ("--limit", "2"),
        marks=_CLUSTER,
        id="predator/3dmatch",
    ),
    pytest.param(
        "predator/registration_kitti_benchmark.py",
        ("--limit", "2"),
        marks=_CLUSTER,
        id="predator/kitti",
    ),
    pytest.param(
        "predator/registration_modelnet40_benchmark.py",
        ("--batch-size", "2"),
        marks=_CLUSTER,
        id="predator/modelnet40",
    ),
    pytest.param(
        "regtr/registration_3dmatch_benchmark.py",
        ("--benchmark", "3DLoMatch", "--limit", "2"),
        marks=_CLUSTER,
        id="regtr/3dlomatch",
    ),
    pytest.param(
        "regtr/registration_modelnet40_benchmark.py",
        ("--benchmark", "ModelLoNet", "--batch-size", "2"),
        marks=_CLUSTER,
        id="regtr/modellonet",
    ),
    pytest.param(
        "dgcnn/segmentation_s3dis_benchmark.py",
        ("--model", "dgcnn.s3dis-area5.an-tao", "--limit", "4"),
        marks=_CLUSTER,
        id="dgcnn/s3dis",
    ),
    pytest.param(
        "dgcnn/part_segmentation_shapenetpart_benchmark.py", ("--limit", "4"), marks=_CLUSTER, id="dgcnn/shapenetpart"
    ),
    pytest.param("pct/classification_modelnet40_benchmark.py", ("--limit", "4"), marks=_CLUSTER, id="pct/modelnet40"),
    pytest.param(
        "curvenet/classification_modelnet40_benchmark.py", ("--limit", "4"), marks=_CLUSTER, id="curvenet/modelnet40"
    ),
    pytest.param(
        "curvenet/part_segmentation_shapenetpart_benchmark.py",
        ("--limit", "4"),
        marks=_CLUSTER,
        id="curvenet/shapenetpart",
    ),
    pytest.param(
        "octformer/segmentation_scannet_benchmark.py",
        ("--model", "octformer-base.scannet20.octree-nn", "--limit", "1"),
        marks=_GPU_OCTREE,
        id="octformer/scannet",
    ),
    pytest.param("octformer/classification_modelnet40_benchmark.py", (), marks=_GPU_OCTREE, id="octformer/modelnet40"),
    pytest.param(
        "point_bert/classification_modelnet40_benchmark.py",
        ("--model", "point-bert-base.modelnet40.xumin-yu", "--limit", "8"),
        marks=_CLUSTER,
        id="point_bert/modelnet40",
    ),
    pytest.param(
        "point_bert/classification_scanobjectnn_benchmark.py",
        ("--model", "point-bert-base.scanobjectnn-hardest.xumin-yu", "--limit", "8"),
        marks=_CLUSTER,
        id="point_bert/scanobjectnn",
    ),
    pytest.param(
        "point_mae/classification_scanobjectnn_benchmark.py",
        ("--limit", "8"),
        marks=_CLUSTER,
        id="point_mae/scanobjectnn",
    ),
    pytest.param(
        "point_m2ae/classification_scanobjectnn_benchmark.py",
        ("--limit", "8"),
        marks=_CLUSTER,
        id="point_m2ae/scanobjectnn",
    ),
    pytest.param(
        "point_mamba/classification_scanobjectnn_benchmark.py",
        ("--limit", "8"),
        marks=_GPU_MAMBA,
        id="point_mamba/scanobjectnn",
    ),
    pytest.param(
        "point_mae/classification_modelnet40_benchmark.py",
        ("--model", "point-mae-base.modelnet40.yatian-pang", "--limit", "8"),
        marks=_CLUSTER,
        id="point_mae/modelnet40",
    ),
    pytest.param(
        "point_mae/part_segmentation_shapenetpart_benchmark.py",
        ("--limit", "8"),
        marks=_CLUSTER,
        id="point_mae/shapenetpart",
    ),
    pytest.param(
        "recon/classification_scanobjectnn_benchmark.py",
        ("--model", "recon.scanobjectnn-hardest.zekun-qi", "--limit", "8"),
        marks=_CLUSTER,
        id="recon/scanobjectnn",
    ),
    pytest.param(
        "recon/classification_modelnet40_benchmark.py",
        ("--model", "recon.modelnet40.zekun-qi", "--limit", "8"),
        marks=_CLUSTER,
        id="recon/modelnet40",
    ),
    pytest.param(
        "recon/part_segmentation_shapenetpart_benchmark.py",
        ("--limit", "8"),
        marks=_CLUSTER,
        id="recon/shapenetpart",
    ),
    pytest.param(
        "act/classification_scanobjectnn_benchmark.py",
        ("--model", "act.scanobjectnn-hardest.runpei-dong", "--limit", "8"),
        marks=_CLUSTER,
        id="act/scanobjectnn",
    ),
    pytest.param(
        "act/classification_modelnet40_benchmark.py",
        ("--model", "act.modelnet40.runpei-dong", "--limit", "8"),
        marks=_CLUSTER,
        id="act/modelnet40",
    ),
    pytest.param(
        "pcp_mae/classification_scanobjectnn_benchmark.py",
        ("--model", "pcp-mae.scanobjectnn-hardest.xiangdong-zhang", "--limit", "8"),
        marks=_CLUSTER,
        id="pcp_mae/scanobjectnn",
    ),
    pytest.param(
        "pcp_mae/classification_modelnet40_benchmark.py",
        ("--model", "pcp-mae.modelnet40.xiangdong-zhang", "--limit", "8"),
        marks=_CLUSTER,
        id="pcp_mae/modelnet40",
    ),
    pytest.param(
        "point2vec/classification_scanobjectnn_benchmark.py",
        ("--limit", "8"),
        marks=_CLUSTER,
        id="point2vec/scanobjectnn",
    ),
    pytest.param(
        "point2vec/part_segmentation_shapenetpart_benchmark.py",
        ("--limit", "8"),
        marks=_CLUSTER,
        id="point2vec/shapenetpart",
    ),
    pytest.param(
        "point_m2ae/classification_modelnet40_benchmark.py",
        ("--model", "point-m2ae-base.modelnet40.renrui-zhang", "--limit", "8"),
        marks=_CLUSTER,
        id="point_m2ae/modelnet40",
    ),
    pytest.param(
        "point_m2ae/part_segmentation_shapenetpart_benchmark.py",
        ("--limit", "8"),
        marks=_CLUSTER,
        id="point_m2ae/shapenetpart",
    ),
    pytest.param(
        "pointgpt/classification_scanobjectnn_benchmark.py",
        ("--model", "pointgpt-s.scanobjectnn-objonly.guangyan-chen", "--limit", "8"),
        marks=_CLUSTER,
        id="pointgpt/scanobjectnn",
    ),
    pytest.param(
        "pointgpt/part_segmentation_shapenetpart_benchmark.py",
        ("--model", "pointgpt-s.shapenetpart.guangyan-chen", "--limit", "8"),
        marks=_CLUSTER,
        id="pointgpt/shapenetpart",
    ),
    pytest.param(
        "point_mamba/classification_modelnet40_benchmark.py",
        ("--model", "point-mamba-base.modelnet40.dingkang-liang", "--limit", "8"),
        marks=_GPU_MAMBA,
        id="point_mamba/modelnet40",
    ),
    pytest.param(
        "pointmlp/classification_scanobjectnn_benchmark.py",
        ("--model", "pointmlp-base.scanobjectnn-hardest.xu-ma", "--limit", "8"),
        marks=_CLUSTER,
        id="pointmlp/scanobjectnn",
    ),
    pytest.param(
        "pointconv/classification_modelnet40_benchmark.py", ("--limit", "8"), marks=_CLUSTER, id="pointconv/modelnet40"
    ),
    pytest.param(
        "votenet/detection_scannet_benchmark.py",
        ("--model", "votenet.scannet.fair", "--limit", "2"),
        marks=_CLUSTER,
        id="votenet/scannet",
    ),
    pytest.param(
        "fcaf3d/detection_benchmark.py",
        ("--dataset", "scannet", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="fcaf3d/scannet",
    ),
    pytest.param(
        "fcaf3d/detection_benchmark.py",
        ("--dataset", "sunrgbd", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="fcaf3d/sunrgbd",
    ),
    pytest.param(
        "fcaf3d/detection_benchmark.py",
        ("--dataset", "s3dis", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="fcaf3d/s3dis",
    ),
    pytest.param(
        "tr3d/detection_benchmark.py",
        ("--dataset", "scannet", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="tr3d/scannet",
    ),
    pytest.param(
        "tr3d/detection_benchmark.py",
        ("--dataset", "sunrgbd", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="tr3d/sunrgbd",
    ),
    pytest.param(
        "tr3d/detection_benchmark.py",
        ("--dataset", "s3dis", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="tr3d/s3dis",
    ),
    pytest.param(
        "votenet/detection_scannet_benchmark.py",
        ("--model", "votenet.scannet.mmdet3d", "--limit", "2"),
        marks=_CLUSTER,
        id="votenet/scannet-mmdet3d",
    ),
    pytest.param(
        "votenet/detection_sunrgbd_benchmark.py",
        ("--model", "votenet.sunrgbd.mmdet3d", "--limit", "2"),
        marks=_CLUSTER,
        id="votenet/sunrgbd-mmdet3d",
    ),
    pytest.param(
        "threedetr/detection_sunrgbd_benchmark.py",
        ("--model", "3detr-m.sunrgbd.fair", "--limit", "2"),
        marks=_CLUSTER,
        id="3detr/sunrgbd",
    ),
    pytest.param(
        "threedetr/detection_scannet_benchmark.py",
        ("--model", "3detr-m.scannet.fair", "--limit", "2"),
        marks=_CLUSTER,
        id="3detr/scannet",
    ),
    pytest.param(
        "anchor_detectors/detection_kitti_openpcdet_benchmark.py",
        ("--model", "second.kitti.openpcdet", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="anchor_detectors/second.kitti.openpcdet",
    ),
    pytest.param(
        "anchor_detectors/detection_nuscenes_openpcdet_benchmark.py",
        ("--model", "second-multihead.nuscenes.openpcdet", "--split", "mini", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="anchor_detectors/second-multihead.nuscenes.openpcdet",
    ),
    pytest.param(
        "anchor_detectors/detection_kitti_openpcdet_benchmark.py",
        ("--model", "pointpillars.kitti.openpcdet", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="anchor_detectors/pointpillars.kitti.openpcdet",
    ),
    pytest.param(
        "anchor_detectors/detection_nuscenes_openpcdet_benchmark.py",
        ("--model", "pointpillars-multihead.nuscenes.openpcdet", "--split", "mini", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="anchor_detectors/pointpillars-multihead.nuscenes.openpcdet",
    ),
    pytest.param(
        "anchor_detectors/detection_nuscenes_mmdet3d_benchmark.py",
        ("--model", "pointpillars.nuscenes.mmdet3d", "--split", "mini", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="anchor_detectors/pointpillars.nuscenes.mmdet3d",
    ),
    pytest.param(
        "anchor_detectors/detection_nuscenes_mmdet3d_benchmark.py",
        ("--model", "pointpillars-fpn.nuscenes.mmdet3d", "--split", "mini", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="anchor_detectors/pointpillars-fpn.nuscenes.mmdet3d",
    ),
    pytest.param(
        "anchor_detectors/detection_kitti_mmdet3d_benchmark.py",
        ("--model", "pointpillars.kitti.mmdet3d", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="anchor_detectors/pointpillars.kitti.mmdet3d",
    ),
    pytest.param(
        "anchor_detectors/detection_kitti_mmdet3d_benchmark.py",
        ("--model", "pointpillars.kitti-car.mmdet3d", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="anchor_detectors/pointpillars.kitti-car.mmdet3d",
    ),
    pytest.param(
        "anchor_detectors/detection_kitti_mmdet3d_benchmark.py",
        ("--model", "second.kitti.mmdet3d", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="anchor_detectors/second.kitti.mmdet3d",
    ),
    pytest.param(
        "anchor_detectors/detection_kitti_mmdet3d_benchmark.py",
        ("--model", "second.kitti-car.mmdet3d", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="anchor_detectors/second.kitti-car.mmdet3d",
    ),
    pytest.param(
        "anchor_detectors/detection_kitti_mmdet3d_benchmark.py",
        ("--model", "second-dynamic-voxel.kitti.mmdet3d", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="anchor_detectors/second-dynamic-voxel.kitti.mmdet3d",
    ),
    pytest.param(
        "anchor_detectors/detection_kitti_openpcdet_benchmark.py",
        ("--model", "second-iou.kitti.openpcdet", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="anchor_detectors/second-iou.kitti.openpcdet",
    ),
    pytest.param("pointrcnn/detection_kitti_benchmark.py", ("--limit", "2"), marks=_CLUSTER, id="pointrcnn/kitti"),
    pytest.param(
        "pointrcnn/detection_kitti_benchmark.py",
        ("--model", "pointrcnn-iou.kitti.openpcdet", "--limit", "2"),
        marks=_CLUSTER,
        id="pointrcnn/kitti-iou",
    ),
    pytest.param(
        "parta2/detection_kitti_benchmark.py",
        ("--model", "part-a2.kitti.mmdet3d", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="parta2/kitti",
    ),
    pytest.param(
        "parta2/detection_kitti_benchmark.py",
        ("--model", "part-a2.kitti-car.mmdet3d", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="parta2/kitti-car",
    ),
    pytest.param(
        "pv_rcnn/detection_kitti_benchmark.py",
        ("--model", "pv-rcnn.kitti.mmdet3d", "--limit", "2"),
        marks=(*_GPU_SPCONV, _REQUIRES_PYG_LIB),
        id="pv_rcnn/kitti",
    ),
    pytest.param(
        "voxel_rcnn/detection_kitti_benchmark.py",
        ("--model", "voxel-rcnn.kitti-car.openpcdet", "--limit", "2"),
        marks=(*_GPU_SPCONV, _REQUIRES_PYG_LIB),
        id="voxel_rcnn/kitti-car",
    ),
    pytest.param(
        "voxelnext/detection_nuscenes_benchmark.py",
        ("--split", "mini", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="voxelnext/nuscenes",
    ),
    pytest.param(
        "centerpoint/detection_nuscenes_benchmark.py",
        ("--model", "centerpoint-voxel01.nuscenes.mmdet3d", "--split", "mini", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="centerpoint/nuscenes",
    ),
    pytest.param(
        "centerpoint/detection_nuscenes_benchmark.py",
        ("--model", "centerpoint-pillar02.nuscenes.mmdet3d", "--split", "mini", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="centerpoint-pillars/nuscenes",
    ),
    pytest.param(
        "transfusion/detection_nuscenes_benchmark.py",
        ("--split", "mini", "--limit", "2"),
        marks=_GPU_SPCONV,
        id="transfusion/nuscenes",
    ),
    pytest.param(
        "lion/detection_nuscenes_benchmark.py",
        ("--split", "mini", "--limit", "2"),
        marks=_GPU_MAMBA,
        id="lion/nuscenes",
    ),
]

# The reproduction scripts (one per reference recipe) validate on `--limit-val-batches` scenes.
_SMOKE_RECIPE = ("--limit-train-batches", "2", "--limit-val-batches", "2", "--epochs", "1", "--eval-every", "1")
# One classification and one segmentation dataset per training script; VoteNet has no SUN RGB-D dummy data.
TRAININGS = [
    pytest.param(
        "dgcnn/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="dgcnn/modelnet40",
    ),
    pytest.param(
        "dgcnn/part_segmentation_shapenetpart_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="dgcnn/shapenetpart",
    ),
    pytest.param(
        "geotransformer/registration_3dmatch_train.py", _SMOKE_RECIPE, marks=_CLUSTER, id="geotransformer/3dmatch"
    ),
    pytest.param(
        "pct/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="pct/modelnet40",
    ),
    pytest.param(
        "curvenet/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="curvenet/modelnet40",
    ),
    pytest.param(
        "curvenet/part_segmentation_shapenetpart_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="curvenet/shapenetpart",
    ),
    pytest.param(
        "kpconv/segmentation_s3dis_train.py", (*_SMOKE_RECIPE, "--batch-size", "2"), marks=_CLUSTER, id="kpconv/s3dis"
    ),
    pytest.param(
        "kpconv/segmentation_s3dis_train.py",
        (*_SMOKE_RECIPE, "--model", "kpfcnn-base-sm-deform.s3dis-area5.hugues-thomas", "--batch-size", "2"),
        marks=_CLUSTER,
        id="kpconv/s3dis-deform",
    ),
    pytest.param(
        "point_mae/classification_scanobjectnn_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="point_mae/finetune",
    ),
    pytest.param(
        "recon/classification_scanobjectnn_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="recon/finetune",
    ),
    pytest.param(
        "act/classification_scanobjectnn_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="act/finetune",
    ),
    pytest.param(
        "pcp_mae/classification_scanobjectnn_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="pcp_mae/finetune",
    ),
    pytest.param(
        "point2vec/classification_scanobjectnn_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="point2vec/finetune",
    ),
    pytest.param(
        "point_bert/classification_scanobjectnn_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="point_bert/finetune",
    ),
    pytest.param(
        "point_m2ae/classification_scanobjectnn_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="point_m2ae/finetune",
    ),
    pytest.param(
        "point_mamba/classification_scanobjectnn_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_GPU_MAMBA,
        id="point_mamba/finetune",
    ),
    pytest.param(
        "pointgpt/classification_scanobjectnn_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="pointgpt/scanobjectnn",
    ),
    pytest.param(
        "pointgpt/part_segmentation_shapenetpart_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="pointgpt/shapenetpart-train",
    ),
    pytest.param(
        "pointmlp/classification_scanobjectnn_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_CLUSTER,
        id="pointmlp/scanobjectnn",
    ),
    pytest.param(
        "pointmlp/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="pointmlp/modelnet40",
    ),
    pytest.param(
        "pointnet2/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_CLUSTER,
        id="pointnet2/modelnet40-ssg",
    ),
    pytest.param(
        "pointnet2/segmentation_s3dis_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_CLUSTER,
        id="pointnet2/s3dis-xu-yan",
    ),
    pytest.param(
        "pointnet2/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--model", "pointnet2-msg.modelnet40.xu-yan", "--batch-size", "2"),
        marks=_CLUSTER,
        id="pointnet2/modelnet40-msg",
    ),
    pytest.param(
        "pointnet/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2", "--val-batch-size", "2"),
        id="pointnet/modelnet40-jiawei-ren",
    ),
    pytest.param(
        "pointnet/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--model", "pointnet.modelnet40", "--batch-size", "2", "--val-batch-size", "2"),
        id="pointnet/modelnet40",
    ),
    pytest.param(
        "pointnet/classification_scanobjectnn_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="pointnet/scanobjectnn",
    ),
    pytest.param("pointnet/segmentation_s3dis_train.py", (*_SMOKE_RECIPE, "--batch-size", "2"), id="pointnet/s3dis"),
    pytest.param(
        "pointnext/classification_scanobjectnn_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="pointnext/scanobjectnn",
    ),
    pytest.param(
        "pointnet2/classification_scanobjectnn_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="pointnet2/scanobjectnn-train",
    ),
    pytest.param(
        "pointnext/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="pointnext/modelnet40",
    ),
    pytest.param(
        "pointnext/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--model", "pointnet2.modelnet40.openpoints", "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="pointnet2/modelnet40-openpoints",
    ),
    pytest.param(
        "pointnext/segmentation_s3dis_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_CLUSTER,
        id="pointnext/s3dis",
    ),
    pytest.param(
        "pointnext/segmentation_s3dis_train.py",
        (*_SMOKE_RECIPE, "--model", "pointnet2", "--batch-size", "2"),
        marks=_CLUSTER,
        id="pointnet2/s3dis-openpoints",
    ),
    pytest.param(
        "pointnext/part_segmentation_shapenetpart_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_CLUSTER,
        id="pointnext/shapenetpart",
    ),
    pytest.param(
        "spunet/segmentation_scannet_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="spunet/scannet",
    ),
    pytest.param(
        "sonata/segmentation_scannet_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="sonata/scannet-train",
    ),
    pytest.param(
        "concerto/segmentation_scannet_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="concerto/scannet-train",
    ),
    pytest.param(
        "utonia/segmentation_scannet_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="utonia/scannet-train",
    ),
    pytest.param(
        "point_transformer_v3/segmentation_scannet_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="point_transformer_v3/scannet",
    ),
    pytest.param(
        "point_transformer_v3/segmentation_s3dis_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="point_transformer_v3/s3dis",
    ),
    pytest.param(
        "litept/segmentation_scannet_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="litept/scannet-train",
    ),
    pytest.param(
        "pvcnn/segmentation_s3dis_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="pvcnn/s3dis",
    ),
    pytest.param(
        "pvcnn/segmentation_s3dis_train.py",
        (*_SMOKE_RECIPE, "--model", "pvcnn2.s3dis-area5.mit-han-lab", "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="pvcnn/s3dis-pvcnn2",
    ),
    pytest.param(
        "pvcnn/part_segmentation_shapenetpart_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2", "--val-batch-size", "2"),
        marks=_CLUSTER,
        id="pvcnn/shapenetpart",
    ),
    pytest.param(
        "pointnet2/part_segmentation_shapenetpart_train.py",
        (
            *_SMOKE_RECIPE,
            "--model",
            "pointnet2-msg.shapenetpart.mit-han-lab",
            "--batch-size",
            "2",
            "--val-batch-size",
            "2",
        ),
        marks=_CLUSTER,
        id="pointnet2/shapenetpart",
    ),
    pytest.param(
        "randlanet/segmentation_semantickitti_train.py",
        (
            *_SMOKE_RECIPE,
            "--train-sequences",
            "00",
            "--val-sequences",
            "08",
            "--batch-size",
            "2",
            "--val-batch-size",
            "2",
        ),
        marks=_CLUSTER,
        id="randlanet/semantickitti",
    ),
    pytest.param(
        "minkunet/segmentation_semantickitti_train.py",
        (
            *_SMOKE_RECIPE,
            "--train-sequences",
            "00",
            "--val-sequences",
            "08",
            "--batch-size",
            "2",
            "--warmup-iters",
            "1",
            "--max-voxels",
            "256",
        ),
        marks=_GPU_SPCONV,
        id="minkunet/semantickitti",
    ),
    pytest.param(
        "spvcnn/segmentation_semantickitti_train.py",
        (
            *_SMOKE_RECIPE,
            "--train-sequences",
            "00",
            "--val-sequences",
            "08",
            "--batch-size",
            "2",
            "--val-batch-size",
            "1",
            "--warmup-iters",
            "1",
        ),
        marks=_GPU_TORCHSPARSE,
        id="spvcnn/semantickitti",
    ),
    pytest.param(
        "cylinder3d/segmentation_semantickitti_train.py",
        (
            *_SMOKE_RECIPE,
            "--train-sequences",
            "00",
            "--val-sequences",
            "08",
            "--batch-size",
            "2",
            "--warmup-iters",
            "1",
        ),
        marks=_GPU_SPCONV,
        id="cylinder3d/semantickitti",
    ),
    pytest.param(
        "sphereformer/segmentation_semantickitti_train.py",
        (*_SMOKE_RECIPE, "--train-sequences", "00", "--val-sequences", "08", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="sphereformer/semantickitti",
    ),
    pytest.param(
        "octformer/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_GPU_OCTREE,
        id="octformer/modelnet40",
    ),
    pytest.param(
        "point_bert/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="point_bert/modelnet40",
    ),
    pytest.param(
        "point_m2ae/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="point_m2ae/modelnet40",
    ),
    pytest.param(
        "point_mae/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="point_mae/modelnet40",
    ),
    pytest.param(
        "recon/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="recon/modelnet40",
    ),
    pytest.param(
        "act/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="act/modelnet40",
    ),
    pytest.param(
        "pcp_mae/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="pcp_mae/modelnet40",
    ),
    pytest.param(
        "point2vec/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="point2vec/modelnet40",
    ),
    pytest.param(
        "point_mamba/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_GPU_MAMBA,
        id="point_mamba/modelnet40",
    ),
    pytest.param(
        "pointconv/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_CLUSTER,
        id="pointconv/modelnet40",
    ),
    pytest.param(
        "pointgpt/classification_modelnet40_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="pointgpt/modelnet40",
    ),
    pytest.param(
        "threedetr/detection_scannet_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_CLUSTER,
        id="threedetr/scannet",
    ),
    pytest.param(
        "threedetr/detection_sunrgbd_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_CLUSTER,
        id="threedetr/sunrgbd",
    ),
    pytest.param(
        "votenet/detection_sunrgbd_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_CLUSTER,
        id="votenet/sunrgbd-train",
    ),
    pytest.param(
        "votenet/detection_scannet_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_CLUSTER,
        id="votenet/scannet-train",
    ),
    pytest.param(
        "octformer/segmentation_scannet_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_GPU_OCTREE,
        id="octformer/scannet-train",
    ),
    pytest.param(
        "octformer/segmentation_scannet200_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_GPU_OCTREE,
        id="octformer/scannet200-train",
    ),
    pytest.param(
        "point_transformer_v3/segmentation_scannet200_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="point_transformer_v3/scannet200",
    ),
    pytest.param(
        "dgcnn/segmentation_s3dis_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_CLUSTER,
        id="dgcnn/s3dis-train",
    ),
    pytest.param(
        "dgcnn/segmentation_scannet_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_CLUSTER,
        id="dgcnn/scannet-train",
    ),
    pytest.param(
        "point_mae/part_segmentation_shapenetpart_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="point_mae/shapenetpart-train",
    ),
    pytest.param(
        "recon/part_segmentation_shapenetpart_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="recon/shapenetpart-train",
    ),
    pytest.param(
        "point2vec/part_segmentation_shapenetpart_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="point2vec/shapenetpart-train",
    ),
    pytest.param(
        "point_m2ae/part_segmentation_shapenetpart_train.py",
        (*_SMOKE_RECIPE, "--from-scratch", "--batch-size", "2"),
        marks=_CLUSTER,
        id="point_m2ae/shapenetpart-train",
    ),
    pytest.param(
        "fcaf3d/detection_train.py",
        (*_SMOKE_RECIPE, "--dataset", "scannet", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="fcaf3d/scannet-train",
    ),
    pytest.param(
        "fcaf3d/detection_train.py",
        (*_SMOKE_RECIPE, "--dataset", "sunrgbd", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="fcaf3d/sunrgbd-train",
    ),
    pytest.param(
        "fcaf3d/detection_train.py",
        (*_SMOKE_RECIPE, "--dataset", "s3dis", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="fcaf3d/s3dis-train",
    ),
    pytest.param(
        "tr3d/detection_train.py",
        (*_SMOKE_RECIPE, "--dataset", "scannet", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="tr3d/scannet-train",
    ),
    pytest.param(
        "tr3d/detection_train.py",
        (*_SMOKE_RECIPE, "--dataset", "s3dis", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="tr3d/s3dis-train",
    ),
    pytest.param(
        "tr3d/detection_train.py",
        (*_SMOKE_RECIPE, "--dataset", "sunrgbd", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="tr3d/sunrgbd-train",
    ),
    pytest.param(
        "second/detection_kitti_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="second/kitti-train",
    ),
    pytest.param(
        "pointpillars/detection_kitti_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="pointpillars/kitti-train",
    ),
    pytest.param(
        "pointrcnn/detection_kitti_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=_CLUSTER,
        id="pointrcnn/kitti-train",
    ),
    pytest.param(
        "voxel_rcnn/detection_kitti_train.py",
        (*_SMOKE_RECIPE, "--batch-size", "2"),
        marks=(*_GPU_SPCONV, _REQUIRES_PYG_LIB),
        id="voxel_rcnn/kitti-train",
    ),
    pytest.param(
        "second/detection_nuscenes_train.py",
        (*_SMOKE_RECIPE, "--split", "mini", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="second/nuscenes-train",
    ),
    pytest.param(
        "pointpillars/detection_nuscenes_train.py",
        (*_SMOKE_RECIPE, "--split", "mini", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="pointpillars/nuscenes-train",
    ),
    pytest.param(
        "voxelnext/detection_nuscenes_train.py",
        (*_SMOKE_RECIPE, "--split", "mini", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="voxelnext/nuscenes-train",
    ),
    pytest.param(
        "centerpoint/detection_nuscenes_train.py",
        (*_SMOKE_RECIPE, "--model", "centerpoint-voxel01.nuscenes.mmdet3d", "--split", "mini", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="centerpoint/nuscenes-train",
    ),
    pytest.param(
        "centerpoint/detection_nuscenes_train.py",
        (*_SMOKE_RECIPE, "--model", "centerpoint-pillar02.nuscenes.mmdet3d", "--split", "mini", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="centerpoint-pillars/nuscenes-train",
    ),
    pytest.param(
        "transfusion/detection_nuscenes_train.py",
        (*_SMOKE_RECIPE, "--split", "mini", "--batch-size", "2"),
        marks=_GPU_SPCONV,
        id="transfusion/nuscenes-train",
    ),
    pytest.param(
        "lion/detection_nuscenes_train.py",
        (*_SMOKE_RECIPE, "--split", "mini", "--batch-size", "2"),
        marks=_GPU_MAMBA,
        id="lion/nuscenes-train",
    ),
]


@pytest.fixture(scope="module")
def examples_datasets_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """One writable copy of the dummy datasets for the whole module, so dataset caches never touch the fixtures."""
    dest = tmp_path_factory.mktemp("datasets")
    shutil.copytree(DATASETS_DIR, dest, dirs_exist_ok=True)
    yield dest
    shutil.rmtree(dest, ignore_errors=True)


def _run(script: str, args: Tuple[str, ...], root: Path) -> None:
    command = [sys.executable, str(EXAMPLES_DIR / script), "--root", str(root), "--num-workers", "0", *args]
    result = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT)
    assert result.returncode == 0, f"{' '.join(command)}\n{result.stdout[-2000:]}\n{result.stderr[-4000:]}"


def _import(script: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(script, EXAMPLES_DIR / script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_script_has_a_row() -> None:
    """Every example script is exercised by at least one row, or is named here with the reason it is not."""
    without_dummy_data = {
        "dgcnn/classification_modelnet40_benchmark.py",
        "octformer/segmentation_scannet200_benchmark.py",
        "point_transformer_v3/segmentation_s3dis_benchmark.py",
        "point_transformer_v3/segmentation_scannet200_benchmark.py",
        "point2vec/classification_modelnet40_benchmark.py",
        "pointgpt/classification_modelnet40_benchmark.py",
        "pointmlp/classification_modelnet40_benchmark.py",
        "pointnext/classification_modelnet40_benchmark.py",
        "sphereformer/segmentation_semantickitti_benchmark.py",
    }
    covered = {str(param.values[0]) for param in BENCHMARKS + TRAININGS}
    scripts = {path.relative_to(EXAMPLES_DIR).as_posix() for path in EXAMPLES_DIR.glob("*/*.py")}
    assert scripts - covered == without_dummy_data


@pytest.mark.example
@pytest.mark.pretrained
@pytest.mark.parametrize("script, args", BENCHMARKS)
def test_benchmark_script(script: str, args: Tuple[str, ...], examples_datasets_dir: Path) -> None:
    _run(script, args, examples_datasets_dir)


@pytest.mark.example
@pytest.mark.parametrize("script, args", TRAININGS)
def test_training_script(script: str, args: Tuple[str, ...], examples_datasets_dir: Path) -> None:
    _run(script, args, examples_datasets_dir)


def test_kitti_training_scripts_cache_the_objects_of_their_own_classes(tmp_path: Path) -> None:
    alone, after_cars = tmp_path / "alone", tmp_path / "after_cars"
    shutil.copytree(DATASETS_DIR / "KITTI", alone / "KITTI")
    shutil.copytree(DATASETS_DIR / "KITTI", after_cars / "KITTI")
    second = _import("second/detection_kitti_train.py")
    expected = second.configure_objects(Namespace(root=str(alone), train_split_file=None, force_process=False))
    args = Namespace(root=str(after_cars), train_split_file=None, force_process=False)
    _import("voxel_rcnn/detection_kitti_train.py").configure_objects(args)
    objects = second.configure_objects(args)
    assert len(expected) > 0
    assert [int(obj[DataKeys.LABEL]) for obj in objects] == [int(obj[DataKeys.LABEL]) for obj in expected]
