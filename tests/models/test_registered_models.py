import inspect
import json
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List

import pytest
import torch
import torch.nn as nn
from packaging.version import Version

from torch_pointcloud.models import create_model, list_models, model_info
from torch_pointcloud.models._registry import _REGISTERED_MODELS, _is_non_commercial_license
from torch_pointcloud.ops.octree import build_octree
from torch_pointcloud.utils.conversion import ensure_tuple
from torch_pointcloud.utils.hub import HF_ENDPOINT, HF_URL_RE
from torch_pointcloud.utils.imports import (
    _DWCONV_AVAILABLE,
    _FLASH_ATTN_AVAILABLE,
    _MAMBA_SSM_AVAILABLE,
    _OCNN_AVAILABLE,
    _PYG_LIB_AVAILABLE,
    _SPCONV_AVAILABLE,
    _SPTR_AVAILABLE,
    _TORCHSPARSE_AVAILABLE,
)

SNAPSHOTS_DIR = Path(__file__).resolve().parents[1] / "data" / "models"
REPO_DIR = Path(__file__).resolve().parents[2]
PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"
FORMER_NAMES: list[tuple[str, str, str]] = []

CLASSIFICATION_MODELS = [
    "act.modelnet40.runpei-dong",
    "act.scanobjectnn-hardest.runpei-dong",
    "act.scanobjectnn-objbg.runpei-dong",
    "act.scanobjectnn-objonly.runpei-dong",
    "curvenet.modelnet40.tiange-xiang",
    "dgcnn.modelnet40-1024.an-tao",
    "dgcnn.modelnet40-2048.an-tao",
    "kpfcnn.modelnet40",
    "octformer-base.modelnet40.octree-nn",
    "pct.modelnet40.strawberry-eat-mango",
    "pointcnn-base",
    "pointconv-density-base",
    "pointconv-density-base.modelnet40.wenxuan-wu",
    "pcp-mae.modelnet40.xiangdong-zhang",
    "pcp-mae.scanobjectnn-hardest.xiangdong-zhang",
    "pcp-mae.scanobjectnn-objbg.xiangdong-zhang",
    "pcp-mae.scanobjectnn-objonly.xiangdong-zhang",
    "point2vec.modelnet40.karim-knaebel",
    "point2vec.scanobjectnn-hardest.karim-knaebel",
    "point-bert-base.modelnet40.xumin-yu",
    "point-bert-base.modelnet40-4k.xumin-yu",
    "point-bert-base.modelnet40-8k.xumin-yu",
    "point-bert-base.scanobjectnn-hardest.xumin-yu",
    "point-bert-base.scanobjectnn-objbg.xumin-yu",
    "point-bert-base.scanobjectnn-objonly.xumin-yu",
    "point-m2ae-base.modelnet40.renrui-zhang",
    "point-m2ae-base.scanobjectnn-hardest.renrui-zhang",
    "point-m2ae-base.scanobjectnn-objbg.renrui-zhang",
    "point-mae-base.modelnet40.yatian-pang",
    "point-mae-base.modelnet40-8k.yatian-pang",
    "point-mae-base.scanobjectnn-hardest.yatian-pang",
    "point-mae-base.scanobjectnn-objbg.yatian-pang",
    "point-mae-base.scanobjectnn-objonly.yatian-pang",
    "point-mamba-base.modelnet40.dingkang-liang",
    "point-mamba-base.scanobjectnn-objbg.dingkang-liang",
    "point-mamba-base.scanobjectnn-objonly.dingkang-liang",
    "point-mamba-base.scanobjectnn-hardest.dingkang-liang",
    "point-transformer.modelnet40",
    "pointgpt-s.modelnet40.guangyan-chen",
    "pointgpt-s.modelnet40-8k.guangyan-chen",
    "pointgpt-s.scanobjectnn-hardest.guangyan-chen",
    "pointgpt-s.scanobjectnn-objbg.guangyan-chen",
    "pointgpt-s.scanobjectnn-objonly.guangyan-chen",
    "pointgpt-b.modelnet40.guangyan-chen",
    "pointgpt-b.modelnet40-8k.guangyan-chen",
    "pointgpt-b.scanobjectnn-hardest.guangyan-chen",
    "pointgpt-b.scanobjectnn-objbg.guangyan-chen",
    "pointgpt-b.scanobjectnn-objonly.guangyan-chen",
    "pointgpt-l.modelnet40.guangyan-chen",
    "pointgpt-l.modelnet40-8k.guangyan-chen",
    "pointgpt-l.scanobjectnn-hardest.guangyan-chen",
    "pointgpt-l.scanobjectnn-objbg.guangyan-chen",
    "pointgpt-l.scanobjectnn-objonly.guangyan-chen",
    "pointgpt-b.labeled-hybrid.guangyan-chen",
    "pointgpt-l.labeled-hybrid.guangyan-chen",
    "pointmlp-base",
    "pointmlp-base.modelnet40.xu-ma",
    "pointmlp-base.scanobjectnn-hardest.xu-ma",
    "pointmlp-elite",
    "pointmlp-elite.modelnet40.xu-ma",
    "pointmlp-elite.scanobjectnn-hardest.xu-ma",
    "pointnet.modelnet40",
    "pointnet.modelnet40.jiawei-ren",
    "pointnet.scanobjectnn-hardest.openpoints",
    "pointnet2.modelnet40.openpoints",
    "pointnet2.scanobjectnn-hardest.openpoints",
    "pointnet2-msg.modelnet40.xu-yan",
    "pointnet2-ssg.modelnet40.xu-yan",
    "pointnext-base",
    "pointnext-lg",
    "pointnext-sm",
    "pointnext-sm-c64.modelnet40.openpoints",
    "pointnext-sm.scanobjectnn-hardest.openpoints",
    "pointnext-xl",
    "recon.modelnet40.zekun-qi",
    "recon.modelnet40-8k.zekun-qi",
    "recon.scanobjectnn-hardest.zekun-qi",
    "recon.scanobjectnn-objbg.zekun-qi",
    "recon.scanobjectnn-objonly.zekun-qi",
]
PRETRAINING_MODELS = [
    "act.dvae.runpei-dong",
    "act.pretrain.runpei-dong",
    "concerto-base.pretrain.pointcept",
    "concerto-base-origin.pretrain.pointcept",
    "concerto-base-siglip.pretrain.pointcept",
    "concerto-large.pretrain.pointcept",
    "concerto-large-origin.pretrain.pointcept",
    "concerto-small.pretrain.pointcept",
    "concerto-tiny.pretrain.pointcept",
    "pcp-mae.pretrain.xiangdong-zhang",
    "point2vec.pretrain.karim-knaebel",
    "point-bert-base.dvae.xumin-yu",
    "point-bert-base.pretrain.xumin-yu",
    "point-m2ae-base.pretrain.renrui-zhang",
    "point-mae-base.pretrain.yatian-pang",
    "point-mamba-base.pretrain.dingkang-liang",
    "pointgpt-s.pretrain.guangyan-chen",
    "pointgpt-b.pretrain.guangyan-chen",
    "pointgpt-l.pretrain.guangyan-chen",
    "sonata-base.pretrain.fair",
    "sonata-small.pretrain.fair",
    "utonia-base.pretrain.pointcept",
    "utonia-small.pretrain.pointcept",
    "utonia-tiny.pretrain.pointcept",
    "recon.pretrain.zekun-qi",
]
SEMANTIC_SEGMENTATION_MODELS = [
    "spformer-unet.scannet",
    "cylinder3d.semantickitti.mmdet3d",
    "cylinder3d-laser-polar-mix.semantickitti.mmdet3d",
    "cylinder3d.semantickitti.xinge-zhu",
    "cylinder3d-0p5x.nuscenes.yuenan-hou",
    "concerto-large-lp.scannet20.pointcept",
    "utonia-base-lp.scannet20.pointcept",
    "dgcnn.s3dis-area1.an-tao",
    "dgcnn.s3dis-area2.an-tao",
    "dgcnn.s3dis-area3.an-tao",
    "dgcnn.s3dis-area4.an-tao",
    "dgcnn.s3dis-area5.an-tao",
    "dgcnn.s3dis-area6.an-tao",
    "dgcnn.scannet20.an-tao",
    "kpfcnn-base.s3dis-area5.hugues-thomas",
    "kpfcnn-base-sm.s3dis-area5.hugues-thomas",
    "kpfcnn-base-deform.s3dis-area5.hugues-thomas",
    "kpfcnn-base-sm-deform.s3dis-area5.hugues-thomas",
    "kpfcnn.s3dis-area3.open3d",
    "kpfcnn.semantickitti.open3d",
    "kpfcnn.toronto3d.open3d",
    "kpfcnn-deform.parislille3d.open3d",
    "octformer-lg",
    "octformer-sm",
    "octformer-base.scannet20.octree-nn",
    "octformer-base.scannet200.octree-nn",
    "point-transformer.s3dis-area5.open3d",
    "point-transformer.scannet20",
    "pointcnn-base",
    "pointmlp-base",
    "pointmlp-elite",
    "pointnet.s3dis-area5",
    "pointnet.s3dis-area5.xu-yan",
    "pointnet.shapenetpart",
    "pointnet2.s3dis-area1.openpoints",
    "pointnet2.s3dis-area2.openpoints",
    "pointnet2.s3dis-area3.openpoints",
    "pointnet2.s3dis-area4.openpoints",
    "pointnet2.s3dis-area5.openpoints",
    "pointnet2.s3dis-area6.openpoints",
    "pointnet2.s3dis-area5.xu-yan",
    "ptv2-base.scannet20",
    "ptv2-base.scannet200",
    "ptv3-base.scannet20.pointcept",
    "ptv3-base.scannet200.pointcept",
    "ptv3-base.s3dis-area5.pointcept",
    "ptv3.dales.jayakumar-pujar",
    "ptv3-base.nuscenes.pointcept",
    "ptv3.gridnet-hd.heig-vd-geo",
    "ptv3-ppt.scannet20.pointcept",
    "ptv3-ppt.s3dis-area5.pointcept",
    "ptv3-ppt.scannet20.labelmaker",
    "ptv3-ppt.scannet200.labelmaker",
    "litept-small.scannet20.prs-eth",
    "litept-small.nuscenes.prs-eth",
    "litept-large.nuscenes.prs-eth",
    "litept-small.structured3d.prs-eth",
    "litept-base.structured3d.prs-eth",
    "litept-large.structured3d.prs-eth",
    "pvcnn.s3dis-area5.mit-han-lab",
    "pvcnn-c0p25.s3dis-area5.mit-han-lab",
    "pvcnn-c0p125.s3dis-area5.mit-han-lab",
    "pvcnn2.s3dis-area5.mit-han-lab",
    "pvcnn2-c0p5.s3dis-area5.mit-han-lab",
    "pointnext-base",
    "pointnext-base.s3dis-area1.openpoints",
    "pointnext-base.s3dis-area2.openpoints",
    "pointnext-base.s3dis-area3.openpoints",
    "pointnext-base.s3dis-area4.openpoints",
    "pointnext-base.s3dis-area5.openpoints",
    "pointnext-base.s3dis-area6.openpoints",
    "pointnext-lg",
    "pointnext-lg.s3dis-area1.openpoints",
    "pointnext-lg.s3dis-area2.openpoints",
    "pointnext-lg.s3dis-area3.openpoints",
    "pointnext-lg.s3dis-area4.openpoints",
    "pointnext-lg.s3dis-area5.openpoints",
    "pointnext-lg.s3dis-area6.openpoints",
    "pointnext-sm",
    "minkunet18-w16.semantickitti.mit-han-lab",
    "minkunet18-w20.semantickitti.mit-han-lab",
    "minkunet18-w32.semantickitti.mit-han-lab",
    "minkunet18-w16.semantickitti.mmdet3d",
    "minkunet18-w20.semantickitti.mmdet3d",
    "minkunet18-w32.semantickitti.mmdet3d",
    "minkunet34-w32-minkowski.semantickitti.mmdet3d",
    "minkunet34-w32-spconv.semantickitti.mmdet3d",
    "minkunet34-w32-spconv-amp.semantickitti.mmdet3d",
    "minkunet34-w32-torchsparse.semantickitti.mmdet3d",
    "minkunet34-w32-torchsparse-amp.semantickitti.mmdet3d",
    "minkunet34v2-w32.semantickitti.mmdet3d",
    "pointnext-sm.s3dis-area1.openpoints",
    "pointnext-sm.s3dis-area2.openpoints",
    "pointnext-sm.s3dis-area3.openpoints",
    "pointnext-sm.s3dis-area4.openpoints",
    "pointnext-sm.s3dis-area5.openpoints",
    "pointnext-sm.s3dis-area6.openpoints",
    "pointnext-xl",
    "pointnext-xl.s3dis-area1.openpoints",
    "pointnext-xl.s3dis-area2.openpoints",
    "pointnext-xl.s3dis-area3.openpoints",
    "pointnext-xl.s3dis-area4.openpoints",
    "pointnext-xl.s3dis-area5.openpoints",
    "randlanet.fractal.ignf",
    "randlanet.semantickitti.tsung-han-wu",
    "randlanet.semantickitti.open3d",
    "randlanet.s3dis-area3.open3d",
    "randlanet.toronto3d.open3d",
    "randlanet.semantic3d.open3d",
    "randlanet.parislille3d.open3d",
    "sonata-base-lp.scannet20.fair",
    "spformer-unet.scannet20",
    "spformer-unet.scannet20.open3d",
    "sphereformer.nuscenes",
    "sphereformer.semantickitti",
    "spunet-v1m1.scannet20.pointcept",
    "spvcnn-30gmacs.semantickitti.mit-han-lab",
    "spvcnn-47gmacs.semantickitti.mit-han-lab",
    "spvcnn-119gmacs.semantickitti.mit-han-lab",
    "volt-s.scannet20.kadir-yilmaz",
    "volt-s.scannet200.kadir-yilmaz",
    "volt-s.nuscenes.kadir-yilmaz",
    "volt-s.semantickitti.kadir-yilmaz",
    "volt-s-joint.scannet20.kadir-yilmaz",
    "volt-s-joint.scannet200.kadir-yilmaz",
    "volt-b-joint.scannet20.kadir-yilmaz",
    "volt-b-joint.scannet200.kadir-yilmaz",
]
OPEN_VOCABULARY_SEGMENTATION_MODELS = [
    "openscene-openseg.scannet20.songyou-peng",
    "openscene-lseg.scannet20.songyou-peng",
    "openscene-openseg.nuscenes.songyou-peng",
    "regionplc-sparseunet16.scannet20.cvmi-lab",
    "regionplc-sparseunet32.scannet20.cvmi-lab",
    "regionplc-sparseunet16-openscene.scannet20.cvmi-lab",
    "regionplc-sparseunet32-openscene.scannet20.cvmi-lab",
    "find3d.objaverse.ziqi-ma",
]

PART_SEGMENTATION_MODELS = [
    "curvenet.shapenetpart.tiange-xiang",
    "dgcnn.shapenetpart.an-tao",
    "point-m2ae-base.shapenetpart.renrui-zhang",
    "point-mae-base.shapenetpart.yatian-pang",
    "point2vec.shapenetpart.karim-knaebel",
    "pointgpt-s.shapenetpart.guangyan-chen",
    "pointgpt-b.shapenetpart.guangyan-chen",
    "pointgpt-l.shapenetpart.guangyan-chen",
    "pointnet2-ssg.shapenetpart.mit-han-lab",
    "pointnet2-msg.shapenetpart.mit-han-lab",
    "pointnext-sm.shapenetpart.openpoints",
    "pointnext-sm-c64.shapenetpart.openpoints",
    "pointnext-sm-c160.shapenetpart.openpoints",
    "pvcnn.shapenetpart.mit-han-lab",
    "pvcnn-c0p5.shapenetpart.mit-han-lab",
    "pvcnn-c0p25.shapenetpart.mit-han-lab",
    "pvcnn-dml.shapenetpart.mit-han-lab",
    "pvcnn-c0p25-dml.shapenetpart.mit-han-lab",
    "recon.shapenetpart.zekun-qi",
]
DETECTION_MODELS = [
    "3detr-m.scannet.fair",
    "3detr-m.sunrgbd.fair",
    "3detr.scannet.fair",
    "3detr.sunrgbd.fair",
    "centerpoint-pillar02.nuscenes.mmdet3d",
    "centerpoint-voxel0075.nuscenes.mmdet3d",
    "centerpoint-voxel01.nuscenes.mmdet3d",
    "fcaf3d.s3dis-area5.mmdet3d",
    "fcaf3d.scannet.mmdet3d",
    "fcaf3d.sunrgbd.mmdet3d",
    "groupfree3d-l12-o256.scannet.mmdet3d",
    "groupfree3d-l12-o256.scannet.ze-liu",
    "groupfree3d-l6-o256.scannet.mmdet3d",
    "groupfree3d-l6-o256.scannet.ze-liu",
    "groupfree3d-l6-o256.sunrgbd.ze-liu",
    "groupfree3d-w2x-l12-o256.scannet.mmdet3d",
    "groupfree3d-w2x-l12-o256.scannet.ze-liu",
    "groupfree3d-w2x-l12-o512.scannet.mmdet3d",
    "groupfree3d-w2x-l12-o512.scannet.ze-liu",
    "lion-mamba.nuscenes.zhe-liu",
    "part-a2.kitti-car.mmdet3d",
    "part-a2.kitti.mmdet3d",
    "pointpillars-fpn.nuscenes.mmdet3d",
    "pointpillars-multihead.nuscenes.openpcdet",
    "pointpillars.kitti-car.mmdet3d",
    "pointpillars.kitti.mmdet3d",
    "pointpillars.kitti.openpcdet",
    "pointpillars.nuscenes.mmdet3d",
    "pointrcnn-iou.kitti.openpcdet",
    "pointrcnn.kitti.openpcdet",
    "pv-rcnn.kitti.mmdet3d",
    "second-dynamic-voxel.kitti.mmdet3d",
    "second-iou.kitti.openpcdet",
    "second-multihead.nuscenes.openpcdet",
    "second.kitti-car.mmdet3d",
    "second.kitti.mmdet3d",
    "second.kitti.openpcdet",
    "tr3d.s3dis-area5.mmdet3d",
    "tr3d.scannet.mmdet3d",
    "tr3d.sunrgbd.mmdet3d",
    "transfusion-lidar.nuscenes.openpcdet",
    "votenet.scannet.fair",
    "votenet.scannet.mmdet3d",
    "votenet.sunrgbd.fair",
    "votenet.sunrgbd.mmdet3d",
    "voxel-mamba.waymo",
    "voxel-rcnn.kitti-car.openpcdet",
    "voxelnext.nuscenes.openpcdet",
]
INSTANCE_SEGMENTATION_MODELS = [
    "forainet.for-instance.prs-eth",
    "segment-any-tree.for-instance.nibio",
    "sgiformer-large.scannet.lei-yao",
    "sgiformer-small.scannet.lei-yao",
    "sgiformer-small.scannet200.lei-yao",
    "softgroup.scannet.thang-vu",
    "spformer.scannet.jiahao-sun",
]
REGISTRATION_MODELS = [
    "geotransformer.3dmatch.zheng-qin",
    "geotransformer.kitti.zheng-qin",
    "geotransformer.modelnet40.zheng-qin",
    "predator.3dmatch.prs-eth",
    "predator.kitti.prs-eth",
    "predator.modelnet40.prs-eth",
    "regtr.3dmatch.zi-jian-yew",
    "regtr.modelnet40.zi-jian-yew",
]


NON_COMMERCIAL_MODELS = [
    "concerto-tiny.pretrain.pointcept",
    "concerto-small.pretrain.pointcept",
    "concerto-base.pretrain.pointcept",
    "concerto-base-origin.pretrain.pointcept",
    "concerto-base-siglip.pretrain.pointcept",
    "concerto-large.pretrain.pointcept",
    "concerto-large-origin.pretrain.pointcept",
    "concerto-large-lp.scannet20.pointcept",
    "sonata-small.pretrain.fair",
    "sonata-base.pretrain.fair",
    "sonata-base-lp.scannet20.fair",
    "utonia-tiny.pretrain.pointcept",
    "utonia-small.pretrain.pointcept",
    "utonia-base.pretrain.pointcept",
    "utonia-base-lp.scannet20.pointcept",
]


def _skip_if_model_deps_missing(model_name: str) -> None:
    if model_name.startswith("point-mamba") and not _MAMBA_SSM_AVAILABLE:
        pytest.skip("mamba_ssm is not installed")
    if model_name.startswith("octformer") and not _DWCONV_AVAILABLE:
        pytest.skip("dwconv is not installed")
    if (
        model_name.startswith(("sonata", "concerto", "utonia", "ptv3", "litept", "find3d"))
        and not _FLASH_ATTN_AVAILABLE
    ):
        pytest.skip("flash_attn is not installed")
    if model_name.startswith("spvcnn") and not _TORCHSPARSE_AVAILABLE:
        pytest.skip("torchsparse is not installed")
    if (
        model_name.startswith(
            (
                "spunet",
                "spformer",
                "sgiformer",
                "softgroup",
                "minkunet",
                "cylinder3d",
                "openscene",
                "regionplc",
                "find3d",
                "forainet",
                "segment-any-tree",
            )
        )
        and not _SPCONV_AVAILABLE
    ):
        pytest.skip("spconv is not installed")
    if (
        model_name.startswith(
            (
                "second",
                "voxelnext",
                "voxel-mamba",
                "voxel-rcnn",
                "centerpoint-voxel",
                "part-a2",
                "pv-rcnn",
                "fcaf3d",
                "tr3d",
                "transfusion",
            )
        )
        and not _SPCONV_AVAILABLE
    ):
        pytest.skip("spconv is not installed")
    if model_name.startswith("voxel-mamba") and not _MAMBA_SSM_AVAILABLE:
        pytest.skip("mamba_ssm is not installed")
    if model_name.startswith(("3detr", "groupfree3d", "pointrcnn", "pv-rcnn", "voxel-rcnn")) and not _PYG_LIB_AVAILABLE:
        pytest.skip("pyg-lib is not installed")
    if model_name.startswith("lion") and not (_MAMBA_SSM_AVAILABLE and _SPCONV_AVAILABLE):
        pytest.skip("mamba_ssm or spconv is not installed")
    if model_name.startswith("sphereformer") and not (_SPCONV_AVAILABLE and _SPTR_AVAILABLE):
        pytest.skip("spconv or sptr is not installed")


# Models whose `forward` cannot run on the synthetic `data_factory` input: they expect
# serialized / octree-encoded inputs that the factory doesn't emit yet.
_UNSUPPORTED_BY_DATA_FACTORY = frozenset(
    {
        "octformer-base.modelnet40.octree-nn",
    }
)


def _skip_if_model_not_runnable(model_name: str) -> None:
    """Skip everything that can't be exercised in `test_model_forward` on this box."""
    _skip_if_model_deps_missing(model_name)
    if (
        model_name.startswith(
            (
                "point-mamba",
                "spvcnn",
                "spformer",
                "spunet",
                "minkunet",
                "octformer",
                "ptv3",
                "sonata",
                "concerto",
                "utonia",
                "litept",
                "cylinder3d",
                "openscene",
                "regionplc",
                "find3d",
            )
        )
        and not torch.cuda.is_available()
    ):
        pytest.skip(f"{model_name} requires CUDA, none available")
    if model_name.startswith("sphereformer"):
        if not torch.cuda.is_available():
            pytest.skip(f"{model_name} requires CUDA, none available")
        pytest.importorskip("sptr")
    if model_name.startswith(("ptv3", "litept")) and not _FLASH_ATTN_AVAILABLE:
        pytest.skip("flash_attn is not installed")
    if model_name in _UNSUPPORTED_BY_DATA_FACTORY:
        pytest.skip("Synthetic data factory doesn't support this model's input format yet")
    if model_name.startswith("randlanet."):
        # /4..16x decimation drops below K=16 on the synthetic 512+768 cloud; real clouds
        # are ~10^5+ points so this is purely a test-data artifact.
        pytest.skip("Synthetic test cloud is too small for /4 decimation with K=16.")


def _check_output_tensor(output: object, *, label: str, expected_shape: tuple[int, int], allow_nonfinite: bool) -> None:
    """Check a per-point/per-object logits tensor: float dtype, finite, expected shape."""
    assert isinstance(output, torch.Tensor), f"{label}: expected Tensor, got {type(output).__name__}"
    assert torch.is_floating_point(output), f"{label}: non-float dtype {output.dtype}"
    if not allow_nonfinite:
        assert torch.isfinite(output).all().item(), f"{label}: output contains NaN or Inf"
    assert tuple(output.shape) == expected_shape, (
        f"{label}: output shape {tuple(output.shape)} != expected {expected_shape}"
    )


def _check_forward_output(
    output: object,
    *,
    model_name: str,
    task: str,
    expected_shape: tuple[int, int],
) -> None:
    """Assert that `output` is structurally valid.

    We deliberately don't snapshot values: random-weight numerics are fragile across
    torch / CUDA / scatter-op versions and would flap without catching real model bugs.
    """
    label = f"{model_name} ({task})"
    # KDE-based density estimation in `pointconv-density` is numerically unstable with
    # random weights at small `in_channels`. Pretrained weights converge to finite output.
    _check_output_tensor(
        output,
        label=label,
        expected_shape=expected_shape,
        allow_nonfinite=model_name.startswith("pointconv-density"),
    )


def _check_architecture_or_regen(
    model: nn.Module,
    model_name: str,
    task: str,
    models_dir: Path,
    force_regen: bool,
) -> None:
    # Skip uninitialized lazy parameters since their shape is only known after a forward pass
    parameters = [p for p in model.parameters() if not isinstance(p, nn.parameter.UninitializedParameter)]
    state_dict = {
        k: list(v.shape)
        for k, v in model.state_dict().items()
        if not isinstance(v, nn.parameter.UninitializedParameter)
    }
    metadata = {
        "num_params": sum(p.numel() for p in parameters),
        "state_dict": state_dict,
    }

    expected_path = models_dir / f"{model_name}_{task}.json"
    if force_regen or not expected_path.exists():
        snapshot_path = SNAPSHOTS_DIR / f"{model_name}_{task}.json"
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_text(json.dumps(metadata, indent=2) + "\n")
        pytest.fail(f"Regenerated {snapshot_path.as_posix()!r}")

    expected = json.loads(expected_path.read_text())

    assert metadata["num_params"] == expected["num_params"], (
        f"Parameter count changed for {model_name!r} ({task}): "
        f"expected {expected['num_params']}, got {metadata['num_params']}"
    )
    assert metadata["state_dict"] == expected["state_dict"], f"State-dict structure changed for {model_name!r} ({task})"


@pytest.mark.parametrize(
    "task,expected_models",
    [
        ("pretraining", PRETRAINING_MODELS),
        ("classification", CLASSIFICATION_MODELS),
        ("semantic-segmentation", SEMANTIC_SEGMENTATION_MODELS),
        ("part-segmentation", PART_SEGMENTATION_MODELS),
        ("instance-segmentation", INSTANCE_SEGMENTATION_MODELS),
        ("open-vocabulary-segmentation", OPEN_VOCABULARY_SEGMENTATION_MODELS),
        ("detection", DETECTION_MODELS),
        ("registration", REGISTRATION_MODELS),
    ],
)
def test_list_models(task: str, expected_models: List[str]) -> None:
    """Test that the list of models is correct."""
    models = list_models(task=task)  # type: ignore[arg-type]

    if set(models) != set(expected_models):
        missing_models = set(models) - set(expected_models)
        extra_models = set(expected_models) - set(models)
        err_msg = f"Expected {len(expected_models)} {task} models, got {len(models)}. "
        if missing_models:
            err_msg += f"\nMissing models: {', '.join(sorted(missing_models))}"
        if extra_models:
            err_msg += f"\nExtra models: {', '.join(sorted(extra_models))}"

        raise AssertionError(err_msg)


def test_non_commercial_models() -> None:
    non_commercial = []
    for name in list_models(pretrained=True):
        weights = model_info(name)["weights"]
        assert weights is not None
        if _is_non_commercial_license(weights.get("license")):
            non_commercial.append(name)

    assert sorted(non_commercial) == sorted(NON_COMMERCIAL_MODELS)


@pytest.mark.parametrize("model_name", NON_COMMERCIAL_MODELS)
def test_non_commercial_model_warns(model_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _skip_if_model_deps_missing(model_name)
    monkeypatch.setattr("torch_pointcloud.models._registry.resolve_weights", lambda name, url: url)
    monkeypatch.setattr("torch_pointcloud.models._registry.read_state_dict", lambda path: {})
    monkeypatch.setattr("torch_pointcloud.models._registry.load_state_dict", lambda *args, **kwargs: None)
    with pytest.warns(UserWarning, match=f"{model_name!r} are released under CC-BY-NC-4.0"):
        create_model(model_name, pretrained=True)


@pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)
@pytest.mark.parametrize("model_name", CLASSIFICATION_MODELS)
def test_classification_architecture(model_name: str, force_regen: bool, models_dir_factory: Any) -> None:
    """Test that the architecture of all registered segmentation models is correct.
    This test will only verify that the state-dict structure of the model matches the expected structure,
    but will not verify that the content of the weights are correct.

    This test is useful to catch accidental architecture changes in the models (e.g. renaming a parameter or module),
    and is faster than a full forward pass + weight loading.

    To regenerate the expected architecture as JSON files, run

    ```bash
    uv run pytest tests/models/test_registered_models.py -k test_classification_architecture --force-regen
    ```
    """
    models_dir = models_dir_factory("*.json")

    _skip_if_model_deps_missing(model_name)
    model = create_model(model_name, task="classification", in_channels=3, num_classes=10)
    _check_architecture_or_regen(
        model,
        model_name,
        task="classification",
        models_dir=models_dir,
        force_regen=force_regen,
    )


@pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)
@pytest.mark.parametrize("model_name", SEMANTIC_SEGMENTATION_MODELS)
def test_semantic_segmentation_architecture(model_name: str, force_regen: bool, models_dir_factory: Any) -> None:
    """Test that the architecture of all registered semantic segmentation models is correct.
    This test will only verify that the state-dict structure of the model matches the expected structure,
    but will not verify that the content of the weights are correct.

    This test is useful to catch accidental architecture changes in the models (e.g. renaming a parameter or module),
    and is faster than a full forward pass + weight loading.

    To regenerate the expected architecture as JSON files, run

    ```bash
    uv run --no-sync pytest tests/models/test_registered_models.py -k test_semantic_segmentation_architecture --force-regen
    ```
    """
    _skip_if_model_deps_missing(model_name)
    models_dir = models_dir_factory("*.json")

    model = create_model(
        model_name,
        task="semantic-segmentation",
        in_channels=3,
        num_classes=10,
        **_forward_kwargs(model_name),
    )
    _check_architecture_or_regen(
        model,
        model_name,
        task="semantic-segmentation",
        models_dir=models_dir,
        force_regen=force_regen,
    )


@pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)
@pytest.mark.parametrize("model_name", PART_SEGMENTATION_MODELS)
def test_part_segmentation_architecture(model_name: str, force_regen: bool, models_dir_factory: Any) -> None:
    """Test that the architecture of all registered part segmentation models is correct.
    This test will only verify that the state-dict structure of the model matches the expected structure,
    but will not verify that the content of the weights are correct.

    This test is useful to catch accidental architecture changes in the models (e.g. renaming a parameter or module),
    and is faster than a full forward pass + weight loading.

    To regenerate the expected architecture as JSON files, run

    ```bash
    uv run --no-sync pytest tests/models/test_registered_models.py -k test_part_segmentation_architecture --force-regen
    ```
    """
    _skip_if_model_deps_missing(model_name)
    models_dir = models_dir_factory("*.json")

    model = create_model(model_name, task="part-segmentation", in_channels=3, num_classes=10)
    _check_architecture_or_regen(
        model,
        model_name,
        task="part-segmentation",
        models_dir=models_dir,
        force_regen=force_regen,
    )


@pytest.mark.parametrize("model_name", INSTANCE_SEGMENTATION_MODELS)
def test_instance_segmentation_architecture(model_name: str, force_regen: bool, models_dir_factory: Any) -> None:
    """Test that the state-dict structure of all registered instance segmentation models is unchanged.

    To regenerate the expected architecture as JSON files, run

    ```bash
    uv run --no-sync pytest tests/models/test_registered_models.py -k test_instance_segmentation_architecture --force-regen
    ```
    """
    _skip_if_model_deps_missing(model_name)
    models_dir = models_dir_factory("*.json")

    model = create_model(model_name, task="instance-segmentation")
    assert isinstance(model.num_features, int)
    _check_architecture_or_regen(
        model,
        model_name,
        task="instance-segmentation",
        models_dir=models_dir,
        force_regen=force_regen,
    )


@pytest.mark.parametrize("model_name", OPEN_VOCABULARY_SEGMENTATION_MODELS)
def test_open_vocabulary_segmentation_architecture(model_name: str, force_regen: bool, models_dir_factory: Any) -> None:
    """Test that the architecture of all registered open-vocabulary segmentation models is correct.
    This test will only verify that the state-dict structure of the model matches the expected structure,
    but will not verify that the content of the weights are correct.

    To regenerate the expected architecture as JSON files, run

    ```bash
    uv run --no-sync pytest tests/models/test_registered_models.py -k test_open_vocabulary_segmentation_architecture --force-regen
    ```
    """
    _skip_if_model_deps_missing(model_name)
    models_dir = models_dir_factory("*.json")

    model = create_model(model_name, task="open-vocabulary-segmentation", in_channels=3)
    _check_architecture_or_regen(
        model,
        model_name,
        task="open-vocabulary-segmentation",
        models_dir=models_dir,
        force_regen=force_regen,
    )


@pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)
@pytest.mark.parametrize("model_name", DETECTION_MODELS)
def test_detection_architecture(model_name: str, force_regen: bool, models_dir_factory: Any) -> None:
    """Test that the architecture of all registered detection models is correct.
    This test will only verify that the state-dict structure of the model matches the expected structure,
    but will not verify that the content of the weights are correct.

    This test is useful to catch accidental architecture changes in the models (e.g. renaming a parameter or module),
    and is faster than a full forward pass + weight loading.

    To regenerate the expected architecture as JSON files, run

    ```bash
    uv run --no-sync pytest tests/models/test_registered_models.py -k test_detection_architecture --force-regen
    ```
    """
    _skip_if_model_deps_missing(model_name)
    models_dir = models_dir_factory("*.json")

    model = create_model(model_name, task="detection")
    assert isinstance(model.num_features, int)
    _check_architecture_or_regen(
        model,
        model_name,
        task="detection",
        models_dir=models_dir,
        force_regen=force_regen,
    )


@pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)
@pytest.mark.parametrize("model_name", REGISTRATION_MODELS)
def test_registration_architecture(model_name: str, force_regen: bool, models_dir_factory: Any) -> None:
    """Test that the architecture of all registered registration models is correct.
    This test will only verify that the state-dict structure of the model matches the expected structure,
    but will not verify that the content of the weights are correct.

    To regenerate the expected architecture as JSON files, run

    ```bash
    uv run --no-sync pytest tests/models/test_registered_models.py -k test_registration_architecture --force-regen
    ```
    """
    models_dir = models_dir_factory("*.json")

    model = create_model(model_name, task="registration")
    assert isinstance(model.num_features, int)
    _check_architecture_or_regen(
        model,
        model_name,
        task="registration",
        models_dir=models_dir,
        force_regen=force_regen,
    )


@pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)
@pytest.mark.parametrize("model_name", PRETRAINING_MODELS)
def test_pretraining_architecture(model_name: str, force_regen: bool, models_dir_factory: Any) -> None:
    """Test that the architecture of all registered pretraining models is correct.

    Pretraining models (SSL encoders and pretraining heads) carry no task wrapper and, when they ship without
    pretrained weights, have no pretrained-weight regression test, so this random-weight state-dict snapshot
    is their only guard against accidental architecture changes (renamed parameters, changed shapes) caused
    by refactors to shared layers, transforms or utilities.

    To regenerate the expected architecture as JSON files, run

    ```bash
    uv run --no-sync pytest tests/models/test_registered_models.py -k test_pretraining_architecture --force-regen
    ```
    """
    _skip_if_model_deps_missing(model_name)
    models_dir = models_dir_factory("*.json")

    model = create_model(model_name, task="pretraining")
    _check_architecture_or_regen(
        model,
        model_name,
        task="pretraining",
        models_dir=models_dir,
        force_regen=force_regen,
    )


def _make_voxel_inputs(lengths: torch.Tensor, grid_size: int = 16) -> Dict[str, torch.Tensor]:
    """Synthetic sparse-voxel inputs for spconv / superpoint models.

    `pos_grid` holds unique integer voxel coords per scene (no duplicates, so submanifold
    convs are well defined); each point is its own voxel (`inverse`, per scene, with its scene index
    `batch_inverse`) and superpoint, re-based per scene so ids are globally disjoint. Point-based models
    ignore these keys.
    """
    gen = torch.Generator().manual_seed(42)
    grid_parts: List[torch.Tensor] = []
    superpoint_parts: List[torch.Tensor] = []
    running = 0
    for length in lengths.tolist():
        flat = torch.randperm(grid_size**3, generator=gen)[:length]
        grid_parts.append(torch.stack([flat // grid_size**2, (flat // grid_size) % grid_size, flat % grid_size], 1))
        superpoint_parts.append(torch.arange(length) + running)
        running += length
    return {
        "pos_grid": torch.cat(grid_parts).long(),
        "superpoint": torch.cat(superpoint_parts).long(),
        "inverse": torch.cat([torch.arange(length) for length in lengths.tolist()]),
        "batch_inverse": torch.repeat_interleave(torch.arange(len(lengths)), lengths),
    }


@pytest.fixture
def data_factory() -> Callable[[int, int], Dict[str, Any]]:
    def create_data(
        in_channels: int,
        spatial_dim: int = 3,
        num_categories: int = 0,
        lengths: tuple = (512, 768),
    ) -> Dict[str, Any]:
        torch.manual_seed(42)
        lengths_tensor = torch.tensor(list(lengths))
        pos = torch.rand(int(lengths_tensor.sum()), spatial_dim) * 1.8 - 0.9  # inside the octree bounds
        x = torch.randn(int(lengths_tensor.sum()), in_channels) if in_channels > 0 else None
        batch = torch.repeat_interleave(torch.arange(len(lengths_tensor)), lengths_tensor)
        cls_onehot = torch.zeros(len(lengths_tensor), num_categories) if num_categories > 0 else None
        voxel = _make_voxel_inputs(lengths_tensor)

        octree = None
        if _OCNN_AVAILABLE:
            octree = build_octree(
                pos=pos,
                batch=batch,
                x=x,
                batch_size=len(lengths),
            )
            octree.construct_all_neigh()
            x = octree.features[octree.depth]

        return dict(
            x=x,
            pos=pos,
            octree=octree,
            depth=octree.depth if octree is not None else None,
            batch=batch,
            cls_onehot=cls_onehot,
            category=cls_onehot,
            **voxel,
        )

    return create_data


# The Point-MAE / Point-M2AE part-segmentation heads require a uniform number of points per sample
# (ragged packed batches raise ValueError), so they get a uniform synthetic cloud.
UNIFORM_POINT_MODELS = ("point-mae-base.shapenetpart.yatian-pang", "point-m2ae-base.shapenetpart.renrui-zhang")

# Strided 3x3x3 convolutions dilate a sparse synthetic cloud: these models' stages gain voxels while their grid gets
# coarser, so their order is checked on the grid extent.
GRID_EXTENT_MODELS = ("cylinder3d",)


def _forward_kwargs(model_name: str) -> Dict[str, Any]:
    # The registered Volt configurations use the flash attention kernel, which needs CUDA; SDPA runs the same weights
    # on any device.
    return {"use_flash_attn": False} if model_name.startswith("volt") else {}


@pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)
@pytest.mark.parametrize(
    "model_name,task",
    [
        *[(model, "classification") for model in CLASSIFICATION_MODELS],
        *[(model, "semantic-segmentation") for model in SEMANTIC_SEGMENTATION_MODELS],
        *[(model, "part-segmentation") for model in PART_SEGMENTATION_MODELS],
        *[(model, "open-vocabulary-segmentation") for model in OPEN_VOCABULARY_SEGMENTATION_MODELS],
    ],
)
def test_model_forward(model_name: str, task: str, data_factory: Callable) -> None:
    _skip_if_model_not_runnable(model_name)

    num_classes = 10
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = create_model(  # type: ignore[call-overload]
        model_name,
        task=task,
        in_channels=3,
        num_classes=num_classes,
        **_forward_kwargs(model_name),
    )
    data = data_factory(
        in_channels=model.in_channels,
        spatial_dim=getattr(model, "spatial_dim", 3),
        num_categories=getattr(model, "num_categories", 0),
        lengths=(512, 512) if model_name in UNIFORM_POINT_MODELS else (512, 768),
    )
    expected_rows = int(data["batch"].max().item()) + 1 if task == "classification" else data["pos"].shape[0]

    sig = inspect.signature(model.forward)
    kwargs = {a: data[a] for a in sig.parameters if a != "self" and a in data}
    kwargs = {k: v.to(device) if hasattr(v, "to") else v for k, v in kwargs.items()}
    model = model.to(device)

    with torch.no_grad():
        output = model(**kwargs)
    _check_forward_output(output, model_name=model_name, task=task, expected_shape=(expected_rows, num_classes))

    if device == "cuda":
        torch.cuda.empty_cache()


@pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)
@pytest.mark.parametrize(
    "model_name,task",
    [
        *[(model, "classification") for model in CLASSIFICATION_MODELS],
        *[(model, "semantic-segmentation") for model in SEMANTIC_SEGMENTATION_MODELS],
        *[(model, "part-segmentation") for model in PART_SEGMENTATION_MODELS],
        *[(model, "open-vocabulary-segmentation") for model in OPEN_VOCABULARY_SEGMENTATION_MODELS],
    ],
)
def test_model_headless_forward_returns_features(model_name: str, task: str, data_factory: Callable) -> None:
    """`num_classes=0` drops the head: `forward` returns `(rows, num_features)` features."""
    _skip_if_model_not_runnable(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = create_model(  # type: ignore[call-overload]
        model_name,
        task=task,
        in_channels=3,
        num_classes=0,
        **_forward_kwargs(model_name),
    )
    assert isinstance(model.head, nn.Identity), f"{model_name}: head is {type(model.head).__name__}, not Identity"
    assert isinstance(model.num_features, int), f"{model_name}: num_features is {type(model.num_features).__name__}"
    data = data_factory(
        in_channels=model.in_channels,
        spatial_dim=getattr(model, "spatial_dim", 3),
        num_categories=getattr(model, "num_categories", 0),
        lengths=(512, 512) if model_name in UNIFORM_POINT_MODELS else (512, 768),
    )
    expected_rows = int(data["batch"].max().item()) + 1 if task == "classification" else data["pos"].shape[0]

    sig = inspect.signature(model.forward)
    kwargs = {a: data[a] for a in sig.parameters if a != "self" and a in data}
    kwargs = {k: v.to(device) if hasattr(v, "to") else v for k, v in kwargs.items()}
    model = model.to(device)

    with torch.no_grad():
        output = model(**kwargs)
    _check_forward_output(output, model_name=model_name, task=task, expected_shape=(expected_rows, model.num_features))

    if device == "cuda":
        torch.cuda.empty_cache()


def _make_detection_inputs(model_name: str, in_channels: int, n_per_scene: int = 256) -> Dict[str, Any]:
    """Two tiny packed scenes: indoor-scale positions by default, KITTI-range positions for PointRCNN
    (whose `in_channels` counts the three coordinate channels, so features carry `in_channels - 3`)."""
    torch.manual_seed(42)
    n = 2 * n_per_scene
    batch = torch.arange(2).repeat_interleave(n_per_scene)
    if model_name.startswith("pointrcnn"):
        low = torch.tensor([0.0, -40.0, -3.0])
        high = torch.tensor([70.4, 40.0, 1.0])
        pos = torch.rand(n, 3) * (high - low) + low
        x = torch.rand(n, in_channels - 3)
        return {"x": x, "pos": pos, "batch": batch}

    pos = torch.rand(n, 3) * 4.0
    return {"x": torch.rand(n, in_channels) if in_channels > 0 else None, "pos": pos, "batch": batch}


@pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)
@pytest.mark.parametrize(
    "model_name,model_kwargs",
    [
        pytest.param(
            "votenet.scannet.fair",
            dict(sa_num_points=[128, 64, 32, 16], num_proposals=32),
            id="votenet.scannet.fair",
        ),
        pytest.param(
            "votenet.sunrgbd.fair",
            dict(sa_num_points=[128, 64, 32, 16], num_proposals=32),
            id="votenet.sunrgbd.fair",
        ),
        pytest.param("3detr.scannet.fair", dict(preencoder_num_points=128, num_queries=32), id="3detr.scannet.fair"),
        pytest.param(
            "3detr-m.scannet.fair",
            dict(preencoder_num_points=128, num_queries=32),
            id="3detr-m.scannet.fair",
        ),
        pytest.param("3detr.sunrgbd.fair", dict(preencoder_num_points=128, num_queries=32), id="3detr.sunrgbd.fair"),
        pytest.param(
            "pointrcnn.kitti.openpcdet",
            dict(sa_num_points=[128, 64, 32, 16], num_sampled_points=64, proposal_post_maxsize=16),
            id="pointrcnn.kitti.openpcdet",
        ),
    ],
)
def test_detection_model_forward(model_name: str, model_kwargs: Dict[str, Any]) -> None:
    """CPU forward + decode smoke for the point-based detectors.

    `model_kwargs` only shrinks sampling sizes (`sa_num_points`, `num_proposals`, `preencoder_num_points`, ...), which
    keeps the state-dict structure identical to the registered configuration while the forward stays fast
    on a few hundred CPU points. The grid-based detectors (pointpillars, second, voxelnext, voxel-mamba,
    lion, transfusion) take voxelized inputs (and most need spconv / mamba_ssm); their per-model test files cover them.
    """
    _skip_if_model_deps_missing(model_name)
    model = create_model(model_name, task="detection", **model_kwargs).eval()
    data = _make_detection_inputs(model_name, in_channels=model.in_channels)

    with torch.no_grad():
        output = model(data["x"], data["pos"], data["batch"])
        detections = model.decode(output)

    assert isinstance(output, dict) and output, f"{model_name}: expected a non-empty output dict"
    for key, value in output.items():
        assert isinstance(value, torch.Tensor), f"{model_name}: output[{key!r}] is not a Tensor"
        assert torch.isfinite(value).all().item(), f"{model_name}: output[{key!r}] contains NaN or Inf"

    num_boxes = detections["boxes"].shape[0]
    assert detections["boxes"].shape == (num_boxes, 7)
    assert detections["scores"].shape == (num_boxes,)
    assert detections["labels"].shape == (num_boxes,)
    assert detections["batch"].shape == (num_boxes,)
    if num_boxes:
        assert detections["labels"].min().item() >= 0
        assert detections["labels"].max().item() < model.num_classes
        assert detections["batch"].min().item() >= 0
        assert detections["batch"].max().item() <= 1


def _source_version() -> Version:
    """The `pyproject.toml` version, which a release bump edits before the package is reinstalled."""
    match = re.search(r'^version = "(?P<version>[^"]+)"$', PYPROJECT.read_text(), re.MULTILINE)
    assert match is not None, PYPROJECT
    return Version(match["version"])


def test_registered_former_names_are_listed() -> None:
    former_names = [
        (deprecation["name"], entry["name"], deprecation["removed_in"])
        for entries in _REGISTERED_MODELS.values()
        for entry in entries.values()
        for deprecation in entry["deprecated_names"]
    ]
    assert sorted(former_names) == sorted(FORMER_NAMES)


@pytest.mark.parametrize("former_name,name,removed_in", [pytest.param(*row, id=row[0]) for row in FORMER_NAMES])
def test_registered_former_names_resolve_until_their_removal(former_name: str, name: str, removed_in: str) -> None:
    """Fails on the version bump that drops a shim: delete its `deprecated_model` decorator and its row together."""
    assert _source_version() < Version(removed_in), f"{former_name!r} was removed in {removed_in}; drop its shim"
    with pytest.warns(FutureWarning, match=f"'{former_name}' was renamed to '{name}'"):
        assert model_info(former_name)["name"] == name
    assert former_name not in list_models()


def test_registered_weights_classes_match_num_classes() -> None:
    for entries in _REGISTERED_MODELS.values():
        for name, entry in entries.items():
            weights = entry["weights"]
            if weights is None or "classes" not in weights:
                continue

            num_classes = entry["hparams"].get("num_classes")
            if num_classes is not None:
                assert len(weights["classes"]) == num_classes, name


def test_registered_open_vocabulary_weights_pin_their_text_space() -> None:
    """Every open-vocabulary checkpoint names its text encoder, pinned to a commit, and its prompt template."""
    for name, entry in _REGISTERED_MODELS["open-vocabulary-segmentation"].items():
        weights = entry["weights"]
        if weights is None:
            continue

        assert "text_model" in weights, name
        assert re.fullmatch(r"[0-9a-f]{40}", weights.get("text_revision", "")), name
        assert "{}" in weights.get("prompt_template", ""), name


def test_registered_input_keys_fill_the_forward_arguments() -> None:
    """`input_keys` cover the required positional arguments of `forward`, and no more than its positional ones."""
    for entries in _REGISTERED_MODELS.values():
        for name, entry in entries.items():
            model_cls = inspect.signature(entry["fn"]).return_annotation
            params = [
                p
                for p in inspect.signature(model_cls.forward).parameters.values()
                if p.name != "self" and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            ]
            required = [p for p in params if p.default is inspect.Parameter.empty]
            assert len(required) <= len(entry["input_keys"]) <= len(params), (name, entry["input_keys"])


def test_registered_weights_urls_pin_a_hub_revision() -> None:
    """Weights load from `torch-pointcloud/<name>` or from the authors' Hub repository, pinned to a commit."""
    for entries in _REGISTERED_MODELS.values():
        for name, entry in entries.items():
            weights = entry["weights"]
            if weights is None:
                continue

            for url in ensure_tuple(weights["url"]):
                match = HF_URL_RE.fullmatch(url)
                assert match is not None and re.fullmatch(r"[0-9a-f]{40}", match["revision"]), (name, url)
                assert match["revision"] != "0" * 40, ("placeholder revision, upload and re-pin", name, url)
                if match["namespace"] == "torch-pointcloud":
                    assert (match["repo"], match["file"]) == (name, "model.safetensors"), (name, url)
            assert weights["license"] in {"MIT", "Apache-2.0", "BSD-3-Clause", "CC-BY-NC-4.0", "etalab-2.0"}, name
            assert weights["author"], name


def test_models_csv_is_synced_with_the_registry(tmp_path: Path) -> None:
    """`docs/data/models.csv` is what `docs/scripts/build_model_tables.py` renders from the registry today: rebuilding it
    on a copy (which keeps the measured columns) changes nothing."""
    committed = REPO_DIR / "docs" / "data" / "models.csv"
    rebuilt = shutil.copy(committed, tmp_path / "models.csv")
    subprocess.run(
        [sys.executable, (REPO_DIR / "docs" / "scripts" / "build_model_tables.py").as_posix(), "--csv", rebuilt],
        check=True,
        capture_output=True,
    )
    assert Path(rebuilt).read_text() == committed.read_text(), "run docs/scripts/build_model_tables.py"


def test_third_party_notices_count_every_registered_checkpoint() -> None:
    registered: Dict[str, int] = {}
    for name in list_models(pretrained=True):
        weights = model_info(name)["weights"]
        assert weights is not None, name
        registered[weights["author"]] = registered.get(weights["author"], 0) + 1

    notices = (REPO_DIR / "THIRD_PARTY_NOTICES.md").read_text()
    weights_section = notices.split("## Pretrained weights")[1].split("\n## ")[0]
    listed: Dict[str, int] = {}
    for author, count in re.findall(
        r"^\|[^|]*\| *`([^`]+)` *\|[^|]*\| *(\d+) *\|", weights_section, flags=re.MULTILINE
    ):
        listed[author] = listed.get(author, 0) + int(count)

    assert listed == registered


@pytest.mark.hub
def test_registered_weights_urls_exist_on_the_hub() -> None:
    """Every registered weight file is listed by the Hub API at its pinned revision, one request per repository and
    revision. The file itself is never requested: the Hub counts those requests as downloads."""
    files: Dict[str, List[str]] = {}
    for name in list_models(pretrained=True):
        weights = model_info(name)["weights"]
        assert weights is not None, name
        for url in ensure_tuple(weights["url"]):
            match = HF_URL_RE.fullmatch(url)
            assert match is not None, (name, url)
            path = f"{match['namespace']}/{match['repo']}/revision/{match['revision']}"
            if path not in files:
                try:
                    with urllib.request.urlopen(f"{HF_ENDPOINT}/api/models/{path}", timeout=30) as response:
                        files[path] = [sibling["rfilename"] for sibling in json.load(response)["siblings"]]
                except urllib.error.HTTPError as error:
                    pytest.fail(f"{name}: the Hub API answers {error.code} for {url}")
            assert match["file"] in files[path], (name, url, files[path])


def _check_intermediates(model: Any, model_name: str, kwargs: Dict[str, Any]) -> None:
    """`return_intermediates=True` only appends the finer encoder stages, fine to coarse."""
    with torch.no_grad():
        *outputs, intermediates = model.forward_features(**kwargs, return_intermediates=True)
        plain = model.forward_features(**kwargs)
    plain_outputs = list(plain) if isinstance(plain, tuple) else [plain]
    assert len(plain_outputs) == len(outputs), f"{model_name}: the flag must only append the intermediates"
    assert isinstance(intermediates, list) and intermediates, f"{model_name}: no intermediates returned"

    sizes = []
    for entry in intermediates:
        if not isinstance(entry, dict) or "x" not in entry:
            continue

        x = entry["x"]
        assert isinstance(x, torch.Tensor) and x.dim() == 2, f"{model_name}: intermediate `x` is not a 2D tensor"
        assert entry["batch"].dtype == torch.long, f"{model_name}: intermediate `batch` is {entry['batch'].dtype}"
        for key in ("batch", "pos", "pos_grid"):
            if key in entry:
                assert entry[key].shape[0] == x.shape[0], f"{model_name}: intermediate `{key}` rows != `x` rows"

        sizes.append(int(entry["pos_grid"].max()) if model_name.startswith(GRID_EXTENT_MODELS) else x.shape[0])

    assert sizes == sorted(sizes, reverse=True), f"{model_name}: intermediates are not fine-to-coarse: {sizes}"


@pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)
@pytest.mark.parametrize(
    "model_name,task",
    [
        *[(model, "classification") for model in CLASSIFICATION_MODELS],
        *[(model, "semantic-segmentation") for model in SEMANTIC_SEGMENTATION_MODELS],
        *[(model, "part-segmentation") for model in PART_SEGMENTATION_MODELS],
    ],
)
def test_model_forward_features_intermediates(model_name: str, task: str, data_factory: Callable) -> None:
    """`return_intermediates=True` appends the finer encoder stages, fine to coarse, as `FeaturesDict` entries."""
    _skip_if_model_not_runnable(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = create_model(  # type: ignore[call-overload]
        model_name,
        task=task,
        in_channels=3,
        num_classes=10,
        **_forward_kwargs(model_name),
    )
    sig = inspect.signature(model.forward_features)
    if "return_intermediates" not in sig.parameters:
        pytest.skip(f"{model_name}: `forward_features` has no intermediates")
    data = data_factory(
        in_channels=model.in_channels,
        spatial_dim=getattr(model, "spatial_dim", 3),
        num_categories=getattr(model, "num_categories", 0),
        lengths=(512, 512) if model_name in UNIFORM_POINT_MODELS else (512, 768),
    )
    kwargs = {a: data[a] for a in sig.parameters if a != "self" and a in data}
    kwargs = {k: v.to(device) if hasattr(v, "to") else v for k, v in kwargs.items()}
    model = model.to(device).eval()

    _check_intermediates(model, model_name, kwargs)

    if device == "cuda":
        torch.cuda.empty_cache()


@pytest.mark.skipif(
    not _PYG_LIB_AVAILABLE,
    reason="pyg-lib is not installed",
)
@pytest.mark.parametrize(
    "model_name,task",
    [
        *[(model, "classification") for model in CLASSIFICATION_MODELS],
        *[(model, "semantic-segmentation") for model in SEMANTIC_SEGMENTATION_MODELS],
        *[(model, "part-segmentation") for model in PART_SEGMENTATION_MODELS],
        *[(model, "open-vocabulary-segmentation") for model in OPEN_VOCABULARY_SEGMENTATION_MODELS],
    ],
)
def test_model_pre_logits_matches_headless_forward(
    model_name: str,
    task: str,
    data_factory: Callable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`forward_head(..., pre_logits=True)` returns the features `forward` returns after `reset_classifier(0)`."""
    _skip_if_model_not_runnable(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = create_model(  # type: ignore[call-overload]
        model_name,
        task=task,
        in_channels=3,
        num_classes=10,
        **_forward_kwargs(model_name),
    )
    data = data_factory(
        in_channels=model.in_channels,
        spatial_dim=getattr(model, "spatial_dim", 3),
        num_categories=getattr(model, "num_categories", 0),
        lengths=(512, 512) if model_name in UNIFORM_POINT_MODELS else (512, 768),
    )
    sig = inspect.signature(model.forward)
    kwargs = {a: data[a] for a in sig.parameters if a != "self" and a in data}
    kwargs = {k: v.to(device) if hasattr(v, "to") else v for k, v in kwargs.items()}
    model = model.to(device).eval()

    forward_head = model.forward_head
    with torch.no_grad():
        monkeypatch.setattr(
            model, "forward_head", lambda *args, **kw: forward_head(*args, **{**kw, "pre_logits": True})
        )
        pre_logits = model(**kwargs)
        monkeypatch.setattr(model, "forward_head", forward_head)
        model.reset_classifier(0)
        headless = model.to(device)(**kwargs)

    assert pre_logits.shape == headless.shape, f"{model_name}: {tuple(pre_logits.shape)} != {tuple(headless.shape)}"
    # CUDA scatter reductions are not deterministic: two forwards of one PVCNN differ by 2e-5.
    max_abs_diff = (pre_logits - headless).abs().max().item()
    max_abs_value = pre_logits.abs().max().item()
    assert torch.allclose(pre_logits, headless, atol=1e-4, equal_nan=True), (
        f"{model_name}: pre_logits != headless (max abs diff {max_abs_diff:.3e}, max abs value {max_abs_value:.3e})"
    )

    if device == "cuda":
        torch.cuda.empty_cache()


@pytest.mark.parametrize("model_name", OPEN_VOCABULARY_SEGMENTATION_MODELS)
def test_open_vocabulary_model_forward(model_name: str, data_factory: Callable) -> None:
    """`forward` returns one unit-length embedding per point in the text space, `(N, embed_dim)`."""
    _skip_if_model_not_runnable(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = create_model(model_name, task="open-vocabulary-segmentation", in_channels=3)
    data = data_factory(in_channels=model.in_channels)
    sig = inspect.signature(model.forward)
    kwargs = {a: data[a] for a in sig.parameters if a != "self" and a in data}
    kwargs = {k: v.to(device) if hasattr(v, "to") else v for k, v in kwargs.items()}
    model = model.to(device).eval()

    with torch.no_grad():
        embeddings = model(**kwargs)
    _check_output_tensor(
        embeddings,
        label=f"{model_name} (open-vocabulary-segmentation)",
        expected_shape=(data["pos"].shape[0], model.embed_dim),
        allow_nonfinite=False,
    )
    norms = embeddings.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), f"{model_name}: embeddings are not unit length"

    if device == "cuda":
        torch.cuda.empty_cache()


@pytest.mark.parametrize("model_name", OPEN_VOCABULARY_SEGMENTATION_MODELS)
def test_open_vocabulary_model_forward_features_intermediates(model_name: str, data_factory: Callable) -> None:
    """`return_intermediates=True` appends the finer encoder stages, fine to coarse, as `FeaturesDict` entries."""
    _skip_if_model_not_runnable(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = create_model(model_name, task="open-vocabulary-segmentation", in_channels=3)
    sig = inspect.signature(model.forward_features)
    if "return_intermediates" not in sig.parameters:
        pytest.skip(f"{model_name}: `forward_features` has no intermediates")
    data = data_factory(in_channels=model.in_channels)
    kwargs = {a: data[a] for a in sig.parameters if a != "self" and a in data}
    kwargs = {k: v.to(device) if hasattr(v, "to") else v for k, v in kwargs.items()}
    model = model.to(device).eval()

    _check_intermediates(model, model_name, kwargs)

    if device == "cuda":
        torch.cuda.empty_cache()


@pytest.mark.parametrize(
    "model_name",
    [
        pytest.param("sonata-base-lp.scannet20.fair", id="sonata"),
        pytest.param("concerto-large-lp.scannet20.pointcept", id="concerto"),
        pytest.param("utonia-base-lp.scannet20.pointcept", id="utonia"),
    ],
)
def test_registered_transform_runs_without_labels(model_name: str) -> None:
    transform = model_info(model_name)["transform"]
    assert transform is not None
    torch.manual_seed(0)
    data = {
        "pos": torch.rand(500, 3) * 2.0,
        "color": torch.randint(0, 256, (500, 3)).float(),
        "normal": nn.functional.normalize(torch.randn(500, 3), dim=1),
    }

    out = transform(data)

    assert "segment" not in out
    assert out["x"].shape == (out["pos_grid"].size(0), 9)


@pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
@pytest.mark.parametrize(
    "model_name",
    [
        pytest.param("centerpoint-pillar02.nuscenes.mmdet3d", id="centerpoint-pillar02"),
        pytest.param("pointpillars-multihead.nuscenes.openpcdet", id="pointpillars-multihead"),
        pytest.param("second-multihead.nuscenes.openpcdet", id="second-multihead"),
    ],
)
def test_registered_transform_fills_a_voxel_from_several_sweeps(model_name: str) -> None:
    """A voxel over its point cap keeps a random draw of its points: the first ones all belong to the keyframe."""
    transform = model_info(model_name, task="detection")["transform"]
    assert transform is not None
    torch.manual_seed(0)
    num_sweeps, points_per_sweep = 10, 40
    time_lag = 0.05 * torch.arange(num_sweeps).repeat_interleave(points_per_sweep).float()
    data = {
        "pos": 0.02 + 0.05 * torch.rand(num_sweeps * points_per_sweep, 3),
        "intensity": torch.rand(num_sweeps * points_per_sweep, 1),
        "timestamp": time_lag.unsqueeze(1),
        "segment": torch.arange(num_sweeps * points_per_sweep),
    }

    out = transform(data)

    assert out["voxel"].shape[0] == 1
    assert out["voxel"][0, :, 4].unique().numel() > 1
    assert torch.equal(out["pos"], data["pos"][out["segment"]])
    assert torch.equal(out["index"], out["segment"])


@pytest.mark.parametrize(
    "model_name",
    [
        pytest.param("pointmlp-base.modelnet40.xu-ma", id="pointmlp-base"),
        pytest.param("pointmlp-elite.modelnet40.xu-ma", id="pointmlp-elite"),
        pytest.param("pointnext-sm-c64.modelnet40.openpoints", id="pointnext-sm-c64"),
        pytest.param("pointnet2.modelnet40.openpoints", id="pointnet2"),
    ],
)
def test_registered_modelnet40_transform_keeps_the_first_points(model_name: str) -> None:
    transform = model_info(model_name, task="classification")["transform"]
    assert transform is not None
    pos = torch.rand(2048, 3)

    out = transform({"pos": pos, "normal": torch.rand(2048, 3)})

    assert torch.equal(out["pos"], pos[:1024])


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
@pytest.mark.parametrize(
    "model_name",
    [
        pytest.param("pointnet2-msg.modelnet40.xu-yan", id="pointnet2"),
        pytest.param("pointnext-sm-c64.modelnet40.openpoints", id="pointnext"),
        pytest.param("pointmlp-elite.modelnet40.xu-ma", id="pointmlp"),
        pytest.param("randlanet.semantickitti.tsung-han-wu", id="randlanet"),
    ],
)
def test_missing_features_are_reported(model_name: str) -> None:
    torch.manual_seed(0)
    pos = torch.rand(1024, 3)
    batch = torch.zeros(1024, dtype=torch.long)
    model = create_model(model_name).eval()
    with torch.no_grad(), pytest.warns(FutureWarning, match="Got `x=None` but the model expects in_channels=3"):
        model(None, pos, batch)

    model = create_model(model_name, in_channels=4).eval()
    with pytest.raises(ValueError, match="expects in_channels=4 features while `pos` has 3 channels"):
        model(None, pos, batch)


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
@pytest.mark.filterwarnings("error::FutureWarning")
@pytest.mark.parametrize(
    "model_name",
    [
        pytest.param("pointnet2-ssg.modelnet40.xu-yan", id="pointnet2"),
        pytest.param("pointnext-sm-c64.modelnet40.openpoints", id="pointnext"),
        pytest.param("pointmlp-elite.modelnet40.xu-ma", id="pointmlp"),
        pytest.param("randlanet.semantickitti.tsung-han-wu", id="randlanet"),
    ],
)
def test_model_without_input_channels_takes_no_features(model_name: str) -> None:
    torch.manual_seed(0)
    model = create_model(model_name, in_channels=0, num_classes=5).eval()
    with torch.no_grad():
        logits = model(None, torch.rand(1024, 3), torch.zeros(1024, dtype=torch.long))
    assert logits.shape[1] == 5


@pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")
@pytest.mark.parametrize(
    "model_name",
    [
        "pointmlp-base.modelnet40.xu-ma",
        "pointmlp-base.scanobjectnn-hardest.xu-ma",
        "pointmlp-elite.modelnet40.xu-ma",
        "pointmlp-elite.scanobjectnn-hardest.xu-ma",
        "pointnet2.modelnet40.openpoints",
        "pointnext-sm-c64.modelnet40.openpoints",
        "randlanet.semantickitti.tsung-han-wu",
    ],
)
def test_registered_transform_builds_the_features_from_the_coordinates(model_name: str) -> None:
    torch.manual_seed(0)
    transform = model_info(model_name)["transform"]
    assert transform is not None
    data = {
        "pos": torch.rand(2048, 3),
        "normal": torch.rand(2048, 3),
        "segment": torch.zeros(2048, dtype=torch.long),
    }
    output = transform(data)
    assert torch.equal(output["x"], output["pos"])
