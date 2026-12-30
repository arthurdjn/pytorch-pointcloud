"""Numerical non-regression tests for pretrained models, grouped by dataset.

Each test loads two real samples from [tests/data/datasets/](../data/datasets/),
applies the model's registered transforms, runs the forward, and compares the
output against a `.safetensors` snapshot under [tests/data/models/](../data/models/).

Tests are gated behind `--run-pretrained` (skipped in CI). Pass `--force-regen`
to overwrite snapshots.

Regenerate snapshots:

```bash
uv run --no-sync pytest tests/models/test_pretrained.py --run-pretrained --force-regen
```
"""

from pathlib import Path
from typing import Any, Callable, List, Tuple

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from torch_pointcloud.models import create_model, model_info
from torch_pointcloud.models.forainet import ForAINetInstanceSegmentation
from torch_pointcloud.models.parta2 import PartA2Detection
from torch_pointcloud.models.predator import PredatorRegistration
from torch_pointcloud.models.pv_rcnn import PVRCNNDetection
from torch_pointcloud.models.regtr import RegTRRegistration
from torch_pointcloud.models.second import SECONDIoUDetection
from torch_pointcloud.models.voxel_rcnn import VoxelRCNNDetection
from torch_pointcloud.ops.mask import instance_to_mask
from torch_pointcloud.ops.voxelization import dynamic_voxelize, hard_voxelize
from torch_pointcloud.utils.data import DataKeys, collate, select_inputs
from torch_pointcloud.utils.imports import (
    _DWCONV_AVAILABLE,
    _FLASH_ATTN_AVAILABLE,
    _MAMBA_SSM_AVAILABLE,
    _PYG_LIB_AVAILABLE,
    _SPCONV_AVAILABLE,
    _TORCHSPARSE_AVAILABLE,
)

ATOL = 5e-3
RTOL = 5e-2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SNAPSHOTS_DIR = DATA_DIR / "models"


PRETRAINED_MODELS: List[Tuple[str, str, str]] = [
    # ModelNet40 based models
    ("pointmlp-base.modelnet40.xu-ma", "classification", "modelnet_resampled"),
    ("pointmlp-elite.modelnet40.xu-ma", "classification", "modelnet_resampled"),
    ("point-mamba-base.modelnet40.dingkang-liang", "classification", "modelnet_resampled"),
    ("pointnext-sm-c64.modelnet40.openpoints", "classification", "modelnet_resampled"),
    ("pointconv-density-base.modelnet40.wenxuan-wu", "classification", "modelnet_resampled"),
    ("dgcnn.modelnet40-1024.an-tao", "classification", "modelnet_resampled"),
    ("dgcnn.modelnet40-2048.an-tao", "classification", "modelnet_resampled"),
    ("pct.modelnet40.strawberry-eat-mango", "classification", "modelnet_resampled"),
    ("curvenet.modelnet40.tiange-xiang", "classification", "modelnet_resampled"),
    ("pointnet2-ssg.modelnet40.xu-yan", "classification", "modelnet_resampled"),
    ("pointnet2-msg.modelnet40.xu-yan", "classification", "modelnet_resampled"),
    ("pointnet2.modelnet40.openpoints", "classification", "modelnet_resampled"),
    ("pointnet.modelnet40.jiawei-ren", "classification", "modelnet_resampled"),
    ("octformer-base.modelnet40.octree-nn", "classification", "modelnet40"),
    ("point-mae-base.modelnet40.yatian-pang", "classification", "modelnet_resampled"),
    ("point-mae-base.modelnet40-8k.yatian-pang", "classification", "modelnet_resampled"),
    ("point-bert-base.modelnet40.xumin-yu", "classification", "modelnet_resampled"),
    ("point-bert-base.modelnet40-4k.xumin-yu", "classification", "modelnet_resampled"),
    ("point-bert-base.modelnet40-8k.xumin-yu", "classification", "modelnet_resampled"),
    ("point-m2ae-base.modelnet40.renrui-zhang", "classification", "modelnet_resampled"),
    *[(f"pointgpt-{s}.modelnet40.guangyan-chen", "classification", "modelnet_resampled") for s in ("s", "b", "l")],
    *[(f"pointgpt-{s}.modelnet40-8k.guangyan-chen", "classification", "modelnet_resampled") for s in ("s", "b", "l")],
    ("recon.modelnet40.zekun-qi", "classification", "modelnet_resampled"),
    ("recon.modelnet40-8k.zekun-qi", "classification", "modelnet_resampled"),
    ("act.modelnet40.runpei-dong", "classification", "modelnet_resampled"),
    ("pcp-mae.modelnet40.xiangdong-zhang", "classification", "modelnet_resampled"),
    ("point2vec.modelnet40.karim-knaebel", "classification", "modelnet_resampled"),
    # S3DIS based models
    ("kpfcnn-base.s3dis-area5.hugues-thomas", "semantic-segmentation", "s3dis_hdf5"),
    ("kpfcnn-base-sm.s3dis-area5.hugues-thomas", "semantic-segmentation", "s3dis_hdf5"),
    ("kpfcnn-base-deform.s3dis-area5.hugues-thomas", "semantic-segmentation", "s3dis_hdf5"),
    ("kpfcnn-base-sm-deform.s3dis-area5.hugues-thomas", "semantic-segmentation", "s3dis_hdf5"),
    *[(f"pointnext-sm.s3dis-area{i}.openpoints", "semantic-segmentation", "s3dis_hdf5") for i in range(1, 7)],
    *[(f"pointnext-base.s3dis-area{i}.openpoints", "semantic-segmentation", "s3dis_hdf5") for i in range(1, 7)],
    *[(f"pointnext-lg.s3dis-area{i}.openpoints", "semantic-segmentation", "s3dis_hdf5") for i in range(1, 7)],
    *[(f"pointnext-xl.s3dis-area{i}.openpoints", "semantic-segmentation", "s3dis_hdf5") for i in range(1, 6)],
    *[(f"dgcnn.s3dis-area{i}.an-tao", "semantic-segmentation", "s3dis_hdf5") for i in range(1, 7)],
    ("pointnet2.s3dis-area5.xu-yan", "semantic-segmentation", "s3dis_hdf5"),
    ("pointnet.s3dis-area5.xu-yan", "semantic-segmentation", "s3dis_hdf5"),
    *[(f"pointnet2.s3dis-area{i}.openpoints", "semantic-segmentation", "s3dis") for i in range(1, 7)],
    ("pvcnn.s3dis-area5.mit-han-lab", "semantic-segmentation", "s3dis_hdf5"),
    ("pvcnn-c0p25.s3dis-area5.mit-han-lab", "semantic-segmentation", "s3dis_hdf5"),
    ("pvcnn-c0p125.s3dis-area5.mit-han-lab", "semantic-segmentation", "s3dis_hdf5"),
    ("pvcnn2.s3dis-area5.mit-han-lab", "semantic-segmentation", "s3dis_hdf5"),
    ("pvcnn2-c0p5.s3dis-area5.mit-han-lab", "semantic-segmentation", "s3dis_hdf5"),
    ("ptv3-base.s3dis-area5.pointcept", "semantic-segmentation", "s3dis"),
    ("ptv3-ppt.s3dis-area5.pointcept", "semantic-segmentation", "s3dis"),
    # ShapenetPart based models
    ("pointnext-sm.shapenetpart.openpoints", "part-segmentation", "shapenetpart"),
    ("pointnext-sm-c64.shapenetpart.openpoints", "part-segmentation", "shapenetpart"),
    ("pointnext-sm-c160.shapenetpart.openpoints", "part-segmentation", "shapenetpart"),
    ("dgcnn.shapenetpart.an-tao", "part-segmentation", "shapenetpart"),
    ("curvenet.shapenetpart.tiange-xiang", "part-segmentation", "shapenetpart"),
    ("point-mae-base.shapenetpart.yatian-pang", "part-segmentation", "shapenetpart"),
    ("pointgpt-s.shapenetpart.guangyan-chen", "part-segmentation", "shapenetpart"),
    ("pointgpt-b.shapenetpart.guangyan-chen", "part-segmentation", "shapenetpart"),
    ("pointgpt-l.shapenetpart.guangyan-chen", "part-segmentation", "shapenetpart"),
    ("point-m2ae-base.shapenetpart.renrui-zhang", "part-segmentation", "shapenetpart"),
    ("recon.shapenetpart.zekun-qi", "part-segmentation", "shapenetpart"),
    ("point2vec.shapenetpart.karim-knaebel", "part-segmentation", "shapenetpart"),
    ("pvcnn.shapenetpart.mit-han-lab", "part-segmentation", "shapenetpart"),
    ("pvcnn-c0p5.shapenetpart.mit-han-lab", "part-segmentation", "shapenetpart"),
    ("pvcnn-c0p25.shapenetpart.mit-han-lab", "part-segmentation", "shapenetpart"),
    ("pvcnn-dml.shapenetpart.mit-han-lab", "part-segmentation", "shapenetpart"),
    ("pvcnn-c0p25-dml.shapenetpart.mit-han-lab", "part-segmentation", "shapenetpart"),
    ("pointnet2-ssg.shapenetpart.mit-han-lab", "part-segmentation", "shapenetpart"),
    ("pointnet2-msg.shapenetpart.mit-han-lab", "part-segmentation", "shapenetpart"),
    # ScanObjectNN based models
    ("pointmlp-base.scanobjectnn-hardest.xu-ma", "classification", "scanobjectnn"),
    ("pointmlp-elite.scanobjectnn-hardest.xu-ma", "classification", "scanobjectnn"),
    ("point-mamba-base.scanobjectnn-objbg.dingkang-liang", "classification", "scanobjectnn"),
    ("point-mamba-base.scanobjectnn-objonly.dingkang-liang", "classification", "scanobjectnn"),
    ("point-mamba-base.scanobjectnn-hardest.dingkang-liang", "classification", "scanobjectnn"),
    ("pointnext-sm.scanobjectnn-hardest.openpoints", "classification", "scanobjectnn"),
    ("pointnet2.scanobjectnn-hardest.openpoints", "classification", "scanobjectnn"),
    ("pointnet.scanobjectnn-hardest.openpoints", "classification", "scanobjectnn"),
    ("point-mae-base.scanobjectnn-objbg.yatian-pang", "classification", "scanobjectnn"),
    ("point-mae-base.scanobjectnn-objonly.yatian-pang", "classification", "scanobjectnn"),
    ("point-mae-base.scanobjectnn-hardest.yatian-pang", "classification", "scanobjectnn"),
    ("point-bert-base.scanobjectnn-objonly.xumin-yu", "classification", "scanobjectnn"),
    ("point-bert-base.scanobjectnn-objbg.xumin-yu", "classification", "scanobjectnn"),
    ("point-bert-base.scanobjectnn-hardest.xumin-yu", "classification", "scanobjectnn"),
    ("point-m2ae-base.scanobjectnn-hardest.renrui-zhang", "classification", "scanobjectnn"),
    ("point-m2ae-base.scanobjectnn-objbg.renrui-zhang", "classification", "scanobjectnn"),
    ("recon.scanobjectnn-objbg.zekun-qi", "classification", "scanobjectnn"),
    ("recon.scanobjectnn-objonly.zekun-qi", "classification", "scanobjectnn"),
    ("recon.scanobjectnn-hardest.zekun-qi", "classification", "scanobjectnn"),
    ("act.scanobjectnn-objbg.runpei-dong", "classification", "scanobjectnn"),
    ("act.scanobjectnn-objonly.runpei-dong", "classification", "scanobjectnn"),
    ("act.scanobjectnn-hardest.runpei-dong", "classification", "scanobjectnn"),
    ("pcp-mae.scanobjectnn-objbg.xiangdong-zhang", "classification", "scanobjectnn"),
    ("pcp-mae.scanobjectnn-objonly.xiangdong-zhang", "classification", "scanobjectnn"),
    ("pcp-mae.scanobjectnn-hardest.xiangdong-zhang", "classification", "scanobjectnn"),
    ("point2vec.scanobjectnn-hardest.karim-knaebel", "classification", "scanobjectnn"),
    *[
        (f"pointgpt-{s}.scanobjectnn-{v}.guangyan-chen", "classification", "scanobjectnn")
        for s in ("s", "b", "l")
        for v in ("hardest", "objbg", "objonly")
    ],
    # ScanNet20 based models
    ("sonata-base-lp.scannet20.fair", "semantic-segmentation", "scannet20"),
    ("concerto-large-lp.scannet20.pointcept", "semantic-segmentation", "scannet20"),
    ("utonia-base-lp.scannet20.pointcept", "semantic-segmentation", "scannet20"),
    ("ptv3-base.scannet20.pointcept", "semantic-segmentation", "scannet20"),
    ("ptv3-base.scannet200.pointcept", "semantic-segmentation", "scannet20"),
    ("ptv3-ppt.scannet20.pointcept", "semantic-segmentation", "scannet20"),
    ("ptv3-ppt.scannet20.labelmaker", "semantic-segmentation", "scannet20"),
    ("ptv3-ppt.scannet200.labelmaker", "semantic-segmentation", "scannet20"),
    ("litept-small.scannet20.prs-eth", "semantic-segmentation", "scannet20"),
    ("litept-small.structured3d.prs-eth", "semantic-segmentation", "scannet20"),
    ("litept-base.structured3d.prs-eth", "semantic-segmentation", "scannet20"),
    ("litept-large.structured3d.prs-eth", "semantic-segmentation", "scannet20"),
    ("octformer-base.scannet20.octree-nn", "semantic-segmentation", "scannet20"),
    ("octformer-base.scannet200.octree-nn", "semantic-segmentation", "scannet20"),
    ("dgcnn.scannet20.an-tao", "semantic-segmentation", "scannet20_blocks"),
    ("spunet-v1m1.scannet20.pointcept", "semantic-segmentation", "scannet20"),
    ("openscene-openseg.scannet20.songyou-peng", "open-vocabulary-segmentation", "scannet20"),
    ("openscene-lseg.scannet20.songyou-peng", "open-vocabulary-segmentation", "scannet20"),
    ("regionplc-sparseunet16.scannet20.cvmi-lab", "open-vocabulary-segmentation", "scannet20"),
    ("regionplc-sparseunet32.scannet20.cvmi-lab", "open-vocabulary-segmentation", "scannet20"),
    ("regionplc-sparseunet16-openscene.scannet20.cvmi-lab", "open-vocabulary-segmentation", "scannet20"),
    ("regionplc-sparseunet32-openscene.scannet20.cvmi-lab", "open-vocabulary-segmentation", "scannet20"),
    # Self-supervised pretraining
    ("point-mae-base.pretrain.yatian-pang", "pretraining", "modelnet_resampled"),
    ("point-m2ae-base.pretrain.renrui-zhang", "pretraining", "modelnet_resampled"),
    ("point-bert-base.dvae.xumin-yu", "pretraining", "modelnet_resampled"),
    ("point-bert-base.pretrain.xumin-yu", "pretraining", "modelnet_resampled"),
    ("point-mamba-base.pretrain.dingkang-liang", "pretraining", "modelnet_resampled"),
    ("pointgpt-s.pretrain.guangyan-chen", "pretraining", "modelnet_resampled"),
    ("pointgpt-b.pretrain.guangyan-chen", "pretraining", "modelnet_resampled"),
    ("pointgpt-l.pretrain.guangyan-chen", "pretraining", "modelnet_resampled"),
    ("recon.pretrain.zekun-qi", "pretraining", "modelnet_resampled"),
    ("act.dvae.runpei-dong", "pretraining", "modelnet_resampled"),
    ("act.pretrain.runpei-dong", "pretraining", "modelnet_resampled"),
    ("pcp-mae.pretrain.xiangdong-zhang", "pretraining", "modelnet_resampled"),
    ("point2vec.pretrain.karim-knaebel", "pretraining", "modelnet_resampled"),
    ("pointgpt-b.labeled-hybrid.guangyan-chen", "classification", "modelnet_resampled"),
    ("pointgpt-l.labeled-hybrid.guangyan-chen", "classification", "modelnet_resampled"),
    ("sonata-small.pretrain.fair", "pretraining", "scannet20"),
    ("sonata-base.pretrain.fair", "pretraining", "scannet20"),
    ("concerto-tiny.pretrain.pointcept", "pretraining", "scannet20"),
    ("concerto-small.pretrain.pointcept", "pretraining", "scannet20"),
    ("concerto-base.pretrain.pointcept", "pretraining", "scannet20"),
    ("concerto-base-origin.pretrain.pointcept", "pretraining", "scannet20"),
    ("concerto-base-siglip.pretrain.pointcept", "pretraining", "scannet20"),
    ("concerto-large.pretrain.pointcept", "pretraining", "scannet20"),
    ("concerto-large-origin.pretrain.pointcept", "pretraining", "scannet20"),
    ("utonia-tiny.pretrain.pointcept", "pretraining", "scannet20"),
    ("utonia-small.pretrain.pointcept", "pretraining", "scannet20"),
    ("utonia-base.pretrain.pointcept", "pretraining", "scannet20"),
    # SemanticKITTI based models
    ("randlanet.semantickitti.tsung-han-wu", "semantic-segmentation", "semantickitti"),
    ("minkunet18-w16.semantickitti.mit-han-lab", "semantic-segmentation", "semantickitti"),
    ("minkunet18-w20.semantickitti.mit-han-lab", "semantic-segmentation", "semantickitti"),
    ("minkunet18-w32.semantickitti.mit-han-lab", "semantic-segmentation", "semantickitti"),
    ("minkunet18-w16.semantickitti.mmdet3d", "semantic-segmentation", "semantickitti"),
    ("minkunet18-w20.semantickitti.mmdet3d", "semantic-segmentation", "semantickitti"),
    ("minkunet18-w32.semantickitti.mmdet3d", "semantic-segmentation", "semantickitti"),
    ("minkunet34-w32-minkowski.semantickitti.mmdet3d", "semantic-segmentation", "semantickitti"),
    ("minkunet34-w32-spconv.semantickitti.mmdet3d", "semantic-segmentation", "semantickitti"),
    ("minkunet34-w32-spconv-amp.semantickitti.mmdet3d", "semantic-segmentation", "semantickitti"),
    ("minkunet34-w32-torchsparse.semantickitti.mmdet3d", "semantic-segmentation", "semantickitti"),
    ("minkunet34-w32-torchsparse-amp.semantickitti.mmdet3d", "semantic-segmentation", "semantickitti"),
    ("minkunet34v2-w32.semantickitti.mmdet3d", "semantic-segmentation", "semantickitti"),
    ("spvcnn-30gmacs.semantickitti.mit-han-lab", "semantic-segmentation", "semantickitti"),
    ("spvcnn-47gmacs.semantickitti.mit-han-lab", "semantic-segmentation", "semantickitti"),
    ("spvcnn-119gmacs.semantickitti.mit-han-lab", "semantic-segmentation", "semantickitti"),
    ("cylinder3d.semantickitti.mmdet3d", "semantic-segmentation", "semantickitti"),
    ("cylinder3d-laser-polar-mix.semantickitti.mmdet3d", "semantic-segmentation", "semantickitti"),
    ("cylinder3d.semantickitti.xinge-zhu", "semantic-segmentation", "semantickitti"),
    # DALES based models
    ("ptv3.dales.jayakumar-pujar", "semantic-segmentation", "dales"),
    # nuScenes-lidarseg based models
    ("ptv3-base.nuscenes.pointcept", "semantic-segmentation", "nuscenes_lidarseg"),
    ("cylinder3d-0p5x.nuscenes.yuenan-hou", "semantic-segmentation", "nuscenes_lidarseg"),
    ("litept-small.nuscenes.prs-eth", "semantic-segmentation", "nuscenes_lidarseg"),
    ("litept-large.nuscenes.prs-eth", "semantic-segmentation", "nuscenes_lidarseg"),
    # Objaverse-General based models
    ("find3d.objaverse.ziqi-ma", "open-vocabulary-segmentation", "objaverse_general"),
    # GridNet-HD based models
    ("ptv3.gridnet-hd.heig-vd-geo", "semantic-segmentation", "gridnethd"),
    # Volt (all four datasets)
    ("volt-s.scannet20.kadir-yilmaz", "semantic-segmentation", "scannet20"),
    ("volt-s.scannet200.kadir-yilmaz", "semantic-segmentation", "scannet20"),
    ("volt-s.nuscenes.kadir-yilmaz", "semantic-segmentation", "nuscenes_lidarseg"),
    ("volt-s.semantickitti.kadir-yilmaz", "semantic-segmentation", "semantickitti"),
    ("volt-s-joint.scannet20.kadir-yilmaz", "semantic-segmentation", "scannet20"),
    ("volt-s-joint.scannet200.kadir-yilmaz", "semantic-segmentation", "scannet20"),
    ("volt-b-joint.scannet20.kadir-yilmaz", "semantic-segmentation", "scannet20"),
    ("volt-b-joint.scannet200.kadir-yilmaz", "semantic-segmentation", "scannet20"),
]


def _skip_if_deps_missing(model_name: str) -> None:
    """Skip if a backend the model needs isn't installed / no CUDA."""
    if model_name.startswith("point-mamba") and not _MAMBA_SSM_AVAILABLE:
        pytest.skip("mamba_ssm is not installed")
    if model_name.startswith("octformer") and not _DWCONV_AVAILABLE:
        pytest.skip("dwconv is not installed")
    if (
        model_name.startswith(("sonata", "concerto", "utonia", "litept", "volt", "find3d"))
        and not _FLASH_ATTN_AVAILABLE
    ):
        pytest.skip("flash_attn is not installed")
    if model_name.startswith("spvcnn") and not _TORCHSPARSE_AVAILABLE:
        pytest.skip("torchsparse is not installed")
    if (
        model_name.startswith(("spunet", "minkunet", "cylinder3d", "openscene", "regionplc", "find3d"))
        and not _SPCONV_AVAILABLE
    ):
        pytest.skip("spconv is not installed")
    if model_name.startswith("pointgpt") and not _PYG_LIB_AVAILABLE:
        pytest.skip("pyg-lib is not installed")
    if (
        model_name.startswith(
            (
                "point-mamba",
                "spvcnn",
                "spunet",
                "minkunet",
                "volt",
                "cylinder3d",
                "openscene",
                "regionplc",
                "find3d",
            )
        )
        and not torch.cuda.is_available()
    ):
        pytest.skip(f"{model_name} requires CUDA, none available")


def _check_output(
    output: Tensor,
    model_name: str,
    force_regen: bool,
    models_dir: Path,
) -> None:
    """Compare `output` against the safetensors snapshot, regenerating on miss/force."""
    fname = f"{model_name}.safetensors"
    local = models_dir / fname
    actual = output.detach().cpu().contiguous().to(torch.float32)
    src = SNAPSHOTS_DIR / fname
    if force_regen or not src.exists():
        src.parent.mkdir(parents=True, exist_ok=True)
        save_file({"output": actual}, src.as_posix())
        pytest.fail(f"Regenerated {src.as_posix()!r}")

    expected = load_file(local.as_posix())["output"]
    assert tuple(actual.shape) == tuple(expected.shape), (
        f"{model_name}: output shape changed {tuple(expected.shape)} -> {tuple(actual.shape)}"
    )
    close = torch.isclose(actual, expected, atol=ATOL, rtol=RTOL)
    if not close.all():
        diff = (actual - expected).abs().max().item()
        rows_off = int((~close).reshape(len(close), -1).any(dim=1).sum())
        message = f"max abs diff {diff:.6g}, {rows_off}/{len(close)} rows off"
        if actual.dim() == 2:
            same_argmax = (actual.argmax(dim=1) == expected.argmax(dim=1)).float().mean().item()
            message += f", {same_argmax:.2%} equal argmax"
        raise AssertionError(f"{model_name}: output values changed ({message}, atol={ATOL}, rtol={RTOL})")


@pytest.fixture(autouse=True)
def _torchsparse_kmap_mode() -> None:
    """torch >= 2.10 rejects torchsparse's default `hashmap_on_the_fly` downsample kmap builder
    (its legacy `make_variable` call hits `set_stride` on a detached coords tensor). The `hashmap`
    builder takes a different C++ path and is unaffected."""
    if not _TORCHSPARSE_AVAILABLE:
        return

    import torchsparse.nn.functional as spF

    config = spF.conv_config.get_default_conv_config()
    config.kmap_mode = "hashmap"
    spF.conv_config.set_global_conv_config(config)


@pytest.mark.pretrained
@pytest.mark.parametrize("model_name,task,dataset_name", PRETRAINED_MODELS)
def test_pretrained_model(
    model_name: str,
    task: str,
    dataset_name: str,
    dataset_factory: Callable[..., Dataset],
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    _skip_if_deps_missing(model_name)
    models_dir = models_dir_factory("*.safetensors")

    # Load the pretrained model. The rounding of spconv depends on the models run before, and the half precision of flash
    # attention amplifies it past the tolerance on these checkpoints.
    kwargs = {"use_flash_attn": False} if model_name.endswith(".labelmaker") else {}
    model, info = create_model(model_name, task=task, pretrained=True, return_info=True, **kwargs)  # type: ignore[call-overload]

    # Seed after `create_model`, whose random init would otherwise shift the draws: some transforms sample points
    # and the pretraining models draw random masks.
    torch.manual_seed(0)

    # Load the dataset / dataloader
    dataset = dataset_factory(dataset_name, transform=info["transform"])
    dataloader = DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=collate)

    # Get first batch of data
    data = next(iter(dataloader))

    # Move data to selected device
    data = {k: v.to(DEVICE) if hasattr(v, "to") else v for k, v in data.items()}
    model = model.to(DEVICE)

    # Run inference (eval mode) on the registered input keys
    model.eval()
    with torch.no_grad():
        output = model(*select_inputs(data, info["input_keys"]))

    # Pretraining models return several tensors: snapshot them all.
    if isinstance(output, dict):
        output = list(output.values())
    if isinstance(output, (tuple, list)):
        output = torch.cat([tensor.flatten().float() for tensor in output])

    # Ensure output matches snapshot
    _check_output(output, model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize(
    "model_name",
    ["votenet.scannet.fair", "votenet.sunrgbd.fair", "votenet.scannet.mmdet3d", "votenet.sunrgbd.mmdet3d"],
)
def test_pretrained_votenet(
    model_name: str,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """VoteNet returns a dict of dense proposal tensors, so it needs its own snapshot test.

    There is no in-repo SUN RGB-D / ScanNet *detection* fixture, so a fixed synthetic cloud with
    deterministic FPS is used; this still pins the pretrained weights + decode against regressions.
    The snapshot is the concatenation of the proposal `center`, `objectness_scores` and `sem_cls_scores`.
    """
    if not _PYG_LIB_AVAILABLE:
        pytest.skip("pyg-lib is not installed")

    models_dir = models_dir_factory("*.safetensors")

    model, _ = create_model(model_name, task="detection", pretrained=True, return_info=True)
    model = model.to(DEVICE).eval()

    # Seed the synthetic input *after* `create_model`: building a pretrained model random-inits its
    # parameters (consuming RNG) before loading weights, so seeding earlier makes the input depend on it.
    torch.manual_seed(0)
    n_per_scene, batch_size = 3000, 2
    pos = (torch.rand(n_per_scene * batch_size, 3) * 4.0).to(DEVICE)
    x = torch.rand(n_per_scene * batch_size, model.in_channels).to(DEVICE)
    batch = torch.arange(batch_size).repeat_interleave(n_per_scene).to(DEVICE)

    with torch.no_grad():
        out = model(x, pos, batch)

    reduced = torch.cat(
        [out["center"].reshape(-1), out["objectness_scores"].reshape(-1), out["sem_cls_scores"].reshape(-1)]
    )
    _check_output(reduced, model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize(
    "model_name", ["3detr.scannet.fair", "3detr.sunrgbd.fair", "3detr-m.scannet.fair", "3detr-m.sunrgbd.fair"]
)
def test_pretrained_threedetr(
    model_name: str,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """3DETR returns a dict of per-query predictions, so it needs its own snapshot test.

    There is no in-repo ScanNet / SUN RGB-D *detection* fixture, so a fixed synthetic cloud with
    deterministic query FPS is used; this still pins the pretrained weights against regressions. The
    snapshot is the logits-level `sem_cls_logits` + `center_unnormalized` + `size_unnormalized` +
    `angle_logits`, not the decoded `angle_continuous`: the decode argmaxes the angle bins and wraps the
    result through a ±pi branch cut, which flips under fp32 noise; the raw logits are continuous and stable.
    """
    if not _PYG_LIB_AVAILABLE:
        pytest.skip("pyg-lib is not installed")

    models_dir = models_dir_factory("*.safetensors")

    model, _ = create_model(model_name, task="detection", pretrained=True, return_info=True)
    model = model.to(DEVICE).eval()

    # Seed the input *after* `create_model`: building a pretrained model random-inits its parameters
    # (consuming RNG) before loading weights, so seeding earlier would couple the input to that init.
    torch.manual_seed(0)
    n_per_scene, batch_size = 3000, 2
    pos = (torch.rand(n_per_scene * batch_size, 3) * 4.0).to(DEVICE)
    batch = torch.arange(batch_size).repeat_interleave(n_per_scene).to(DEVICE)

    with torch.no_grad():
        out = model(None, pos, batch)

    reduced = torch.cat(
        [
            out["sem_cls_logits"].reshape(-1),
            out["center_unnormalized"].reshape(-1),
            out["size_unnormalized"].reshape(-1),
            out["angle_logits"].reshape(-1),
        ]
    )
    _check_output(reduced, model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize(
    "model_name",
    [
        "groupfree3d-l6-o256.scannet.ze-liu",
        "groupfree3d-l12-o256.scannet.ze-liu",
        "groupfree3d-w2x-l12-o256.scannet.ze-liu",
        "groupfree3d-w2x-l12-o512.scannet.ze-liu",
        "groupfree3d-l6-o256.sunrgbd.ze-liu",
        "groupfree3d-l6-o256.scannet.mmdet3d",
        "groupfree3d-l12-o256.scannet.mmdet3d",
        "groupfree3d-w2x-l12-o256.scannet.mmdet3d",
        "groupfree3d-w2x-l12-o512.scannet.mmdet3d",
    ],
)
def test_pretrained_groupfree3d(
    model_name: str,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """Group-Free 3D returns a dict of per-stage candidate predictions, so it needs its own snapshot test.

    There is no in-repo ScanNet / SUN RGB-D *detection* fixture, so a fixed synthetic cloud with deterministic FPS is
    used. The snapshot is the last stage's `center`, `objectness_scores` and `sem_cls_scores`.
    """
    if not _PYG_LIB_AVAILABLE:
        pytest.skip("pyg-lib is not installed")

    models_dir = models_dir_factory("*.safetensors")

    model, _ = create_model(model_name, task="detection", pretrained=True, return_info=True)
    model = model.to(DEVICE).eval()

    # Seed the input *after* `create_model`: building a pretrained model random-inits its parameters
    # (consuming RNG) before loading weights, so seeding earlier would couple the input to that init.
    torch.manual_seed(0)
    n_per_scene, batch_size = 3000, 2
    pos = (torch.rand(n_per_scene * batch_size, 3) * 4.0).to(DEVICE)
    batch = torch.arange(batch_size).repeat_interleave(n_per_scene).to(DEVICE)

    with torch.no_grad():
        out = model(None, pos, batch)

    reduced = torch.cat(
        [out["center"][-1].reshape(-1), out["objectness_scores"][-1].reshape(-1), out["sem_cls_scores"][-1].reshape(-1)]
    )
    _check_output(reduced, model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize("model_name", ["pointrcnn.kitti.openpcdet", "pointrcnn-iou.kitti.openpcdet"])
def test_pretrained_pointrcnn(
    model_name: str,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """PointRCNN returns a dict of per-ROI stage-2 predictions, so it needs its own snapshot test.

    There is no in-repo KITTI *detection* fixture, so a fixed synthetic cloud inside the model's
    point-cloud range with deterministic FPS is used; this still pins the pretrained weights against
    regressions. The snapshot is the stage-2 confidence logit `rcnn_cls` + the refined box center/size
    `boxes[:, :6]`, not `boxes[:, 6]`: the stage-1 box coder reconstructs heading via `atan2`, whose ±pi
    branch cut flips a box near that heading under fp32 noise; the center/size residuals are stable.
    """
    if not _PYG_LIB_AVAILABLE:
        pytest.skip("pyg-lib is not installed")

    models_dir = models_dir_factory("*.safetensors")

    model, _ = create_model(model_name, task="detection", pretrained=True, return_info=True)
    model = model.to(DEVICE).eval()

    pc_range = (0.0, -40.0, -3.0, 70.4, 40.0, 1.0)
    # Seed the input *after* `create_model`: building a pretrained model random-inits its parameters
    # (consuming RNG) before loading weights, so seeding earlier would couple the input to that init.
    torch.manual_seed(0)
    n_per_scene, batch_size = 16384, 2
    pos = torch.rand(n_per_scene * batch_size, 3)
    for d in range(3):
        pos[:, d] = pos[:, d] * (pc_range[d + 3] - pc_range[d]) + pc_range[d]
    x = torch.rand(n_per_scene * batch_size, model.in_channels - 3)
    pos, x = pos.to(DEVICE), x.to(DEVICE)
    batch = torch.arange(batch_size).repeat_interleave(n_per_scene).to(DEVICE)

    with torch.no_grad():
        out = model(x, pos, batch)

    reduced = torch.cat([out["rcnn_cls"].reshape(-1), out["boxes"][:, :6].reshape(-1)])
    _check_output(reduced, model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize("model_name", ["openscene-openseg.nuscenes.songyou-peng"])
def test_pretrained_openscene_nuscenes(
    model_name: str,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """Two synthetic sweeps of 600 points go through the registered transform instead of the `nuscenes_lidarseg`
    fixture of `PRETRAINED_MODELS`, so the snapshot of 768-d embeddings stays under 4 MB."""
    _skip_if_deps_missing(model_name)
    models_dir = models_dir_factory("*.safetensors")

    model, info = create_model(model_name, task="open-vocabulary-segmentation", pretrained=True, return_info=True)
    model = model.to(DEVICE).eval()
    # Seed the input *after* `create_model`: building a pretrained model random-inits its parameters
    # (consuming RNG) before loading weights, so seeding earlier would couple the input to that init.
    torch.manual_seed(0)
    transform = info["transform"]
    assert transform is not None
    samples = [
        transform({DataKeys.POS: (torch.rand(600, 3) - 0.5) * torch.tensor([100.0, 100.0, 6.0])}) for _ in range(2)
    ]
    data = collate(samples)
    data = {k: v.to(DEVICE) if hasattr(v, "to") else v for k, v in data.items()}

    with torch.no_grad():
        output = model(*select_inputs(data, info["input_keys"]))

    _check_output(output, model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize(
    "model_name",
    [
        "openscene-openseg.scannet20.songyou-peng",
        "openscene-lseg.scannet20.songyou-peng",
        "openscene-openseg.nuscenes.songyou-peng",
        "regionplc-sparseunet16.scannet20.cvmi-lab",
        "regionplc-sparseunet32.scannet20.cvmi-lab",
        "regionplc-sparseunet16-openscene.scannet20.cvmi-lab",
        "regionplc-sparseunet32-openscene.scannet20.cvmi-lab",
        "find3d.objaverse.ziqi-ma",
    ],
)
def test_pretrained_open_vocabulary_text_model_matches_embed_dim(model_name: str) -> None:
    """The registered text encoder embeds prompts in the width of the point embeddings."""
    transformers = pytest.importorskip("transformers")
    info = model_info(model_name, task="open-vocabulary-segmentation")
    weights = info["weights"]
    assert weights is not None
    config = transformers.AutoConfig.from_pretrained(weights["text_model"], revision=weights["text_revision"])
    # CLIP projects its text tower to `projection_dim`; SigLIP embeds prompts at the width of its text tower.
    embed_dim = config.projection_dim if config.model_type == "clip" else config.text_config.hidden_size
    assert embed_dim == info["hparams"]["embed_dim"]


@pytest.mark.pretrained
@pytest.mark.parametrize("model_name", ["lion-mamba.nuscenes.zhe-liu"])
def test_pretrained_lion(
    model_name: str,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """LION returns a TransFusion-head dict, so it needs its own snapshot test.

    There is no in-repo nuScenes *detection* fixture, so a fixed synthetic cloud inside the model's
    point-cloud range is used (LION voxelizes internally); this still pins the pretrained weights against
    regressions. The snapshot is the order-invariant `dense_heatmap` (the pre-query BEV class heatmap), not
    the per-query outputs: those are gathered at the top-k heatmap positions, and a ~4e-4 heatmap
    perturbation flips an argsort tie, reordering the queries; the dense heatmap has no such tie sensitivity.
    """
    if not (_MAMBA_SSM_AVAILABLE and _SPCONV_AVAILABLE):
        pytest.skip("mamba-ssm / spconv is not installed")
    if not torch.cuda.is_available():
        pytest.skip("lion requires CUDA, none available")

    models_dir = models_dir_factory("*.safetensors")

    model, _ = create_model(model_name, task="detection", pretrained=True, return_info=True)
    model = model.to(DEVICE).eval()

    pc_range = (-54.0, -54.0, -5.0, 54.0, 54.0, 3.0)
    # Seed the input *after* `create_model`: building a pretrained model random-inits its parameters
    # (consuming RNG) before loading weights, so seeding earlier would couple the input to that init.
    torch.manual_seed(0)
    n_per_scene, batch_size = 8000, 2
    pos = torch.rand(n_per_scene * batch_size, 3)
    for d in range(3):
        pos[:, d] = pos[:, d] * (pc_range[d + 3] - pc_range[d]) + pc_range[d]
    x = torch.rand(n_per_scene * batch_size, model.in_channels - 3)
    pos, x = pos.to(DEVICE), x.to(DEVICE)
    batch = torch.arange(batch_size).repeat_interleave(n_per_scene).to(DEVICE)

    with torch.no_grad():
        out = model(x, pos, batch)

    _check_output(out["dense_heatmap"].reshape(-1), model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize("model_name", ["transfusion-lidar.nuscenes.openpcdet"])
def test_pretrained_transfusion(
    model_name: str,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TransFusion-L returns a TransFusion-head dict, so it needs its own snapshot test.

    A fixed synthetic cloud inside the model's range is hard-voxelized as the registered transform would. The snapshot
    is the order-invariant `dense_heatmap`: the per-query outputs follow the top-k order of the heatmap, which a float
    tie can reorder. TF32 is disabled: the sparse backbone's rounding differs across processes with it on.
    """
    if not _SPCONV_AVAILABLE:
        pytest.skip("spconv is not installed")
    if not torch.cuda.is_available():
        pytest.skip(f"{model_name} requires CUDA, none available")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    models_dir = models_dir_factory("*.safetensors")

    model, _ = create_model(model_name, task="detection", pretrained=True, return_info=True)
    model = model.to(DEVICE).eval()

    # Seed the input *after* `create_model`: building a pretrained model random-inits its parameters
    # (consuming RNG) before loading weights, so seeding earlier would couple the input to that init.
    torch.manual_seed(0)
    pc_range = (-54.0, -54.0, -5.0, 54.0, 54.0, 3.0)
    n = 8000
    pos = torch.rand(n, 3)
    for d in range(3):
        pos[:, d] = pos[:, d] * (pc_range[d + 3] - pc_range[d]) + pc_range[d]
    x = torch.rand(n, model.in_channels - 3)
    points = torch.cat([pos, x], dim=1).to(DEVICE)
    batch = torch.zeros(n, dtype=torch.long, device=DEVICE)

    voxels, voxel_indices, num_points = hard_voxelize(points, batch, (0.075, 0.075, 0.2), pc_range, 10, 160000)
    with torch.no_grad():
        out = model(voxels, voxel_indices[:, 1:], num_points, voxel_indices[:, 0])

    _check_output(out["dense_heatmap"].reshape(-1), model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize("model_name", ["voxel-mamba.waymo"])
def test_seeded_voxel_mamba(
    model_name: str,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """Voxel Mamba has no public weights, so a fixed-seed build pins the numerics instead.

    There is no in-repo Waymo fixture, so a fixed synthetic cloud inside the model's point-cloud
    range is used; the forward is deterministic run-to-run. The snapshot is the concatenation of the
    six flattened center-head maps.
    """
    if not (_MAMBA_SSM_AVAILABLE and _SPCONV_AVAILABLE):
        pytest.skip("mamba-ssm / spconv is not installed")
    if not torch.cuda.is_available():
        pytest.skip("voxel-mamba requires CUDA, none available")
    models_dir = models_dir_factory("*.safetensors")

    # Seed the build too: with no checkpoint to load, the seeded random init stands in for weights.
    torch.manual_seed(0)
    model = create_model(model_name, task="detection").to(DEVICE).eval()

    pc_range = (-74.88, -74.88, -2.0, 74.88, 74.88, 4.0)
    torch.manual_seed(0)
    n_per_scene = 6000
    pos = torch.rand(n_per_scene, 3)
    for d in range(3):
        pos[:, d] = pos[:, d] * (pc_range[d + 3] - pc_range[d]) + pc_range[d]
    x = torch.rand(n_per_scene, model.in_channels - 3)
    pos, x = pos.to(DEVICE), x.to(DEVICE)
    batch = torch.zeros(n_per_scene, dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        out = model(x, pos, batch)

    reduced = torch.cat([out[k][0].reshape(-1) for k in ("center", "center_z", "dim", "rot", "iou", "heatmap")])
    _check_output(reduced, model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize("model_name", ["voxelnext.nuscenes.openpcdet"])
def test_pretrained_voxelnext(
    model_name: str,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """VoxelNeXt returns per-voxel sparse predictions, so it needs its own snapshot test.

    There is no in-repo nuScenes *detection* fixture, so a fixed synthetic cloud inside the model's
    point-cloud range is hard-voxelized exactly as the registered transform would. spconv emits its
    sparse output rows in a nondeterministic ORDER (the per-voxel values are stable to ~3e-6 and the
    voxel set is bitwise run-stable), so every head tensor is sorted by its flattened BEV voxel index
    before snapshotting. The snapshot concatenates the sorted voxel indices with the per-group `hm`
    and box-attribute maps.
    """
    if not _SPCONV_AVAILABLE:
        pytest.skip("spconv is not installed")
    if not torch.cuda.is_available():
        pytest.skip("voxelnext requires CUDA, none available")
    models_dir = models_dir_factory("*.safetensors")

    model, _ = create_model(model_name, task="detection", pretrained=True, return_info=True)
    model = model.to(DEVICE).eval()

    pc_range = (-54.0, -54.0, -5.0, 54.0, 54.0, 3.0)
    # Seed the input *after* `create_model`: building a pretrained model random-inits its parameters
    # (consuming RNG) before loading weights, so seeding earlier would couple the input to that init.
    torch.manual_seed(0)
    n_per_scene, batch_size = 8000, 2
    pos = torch.rand(n_per_scene * batch_size, 3)
    for d in range(3):
        pos[:, d] = pos[:, d] * (pc_range[d + 3] - pc_range[d]) + pc_range[d]
    x = torch.rand(n_per_scene * batch_size, model.in_channels - 3)
    pos, x = pos.to(DEVICE), x.to(DEVICE)
    batch = torch.arange(batch_size).repeat_interleave(n_per_scene).to(DEVICE)

    points = torch.cat([pos, x], dim=1)
    voxels, voxel_indices, num_points = hard_voxelize(points, batch, (0.075, 0.075, 0.2), pc_range, 10, 160000)
    with torch.no_grad():
        out = model(voxels, voxel_indices[:, 1:], num_points, voxel_indices[:, 0])

    bev = out["voxel_indices"].long()
    size = int(bev.max().item()) + 1
    order = torch.argsort((bev[:, 0] * size + bev[:, 1]) * size + bev[:, 2])
    parts = [bev[order].reshape(-1).float()]
    for key in ("hm", "center", "center_z", "dim", "rot", "vel"):
        parts += [t[order].reshape(-1) for t in out[key]]
    _check_output(torch.cat(parts), model_name, force_regen, models_dir)


CENTERPOINT_MODELS: List[Tuple[str, Tuple[float, ...], Tuple[float, ...], int, int]] = [
    ("centerpoint-voxel01.nuscenes.mmdet3d", (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0), (0.1, 0.1, 0.2), 10, 120000),
    ("centerpoint-voxel0075.nuscenes.mmdet3d", (-54.0, -54.0, -5.0, 54.0, 54.0, 3.0), (0.075, 0.075, 0.2), 10, 120000),
    ("centerpoint-pillar02.nuscenes.mmdet3d", (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0), (0.2, 0.2, 8.0), 20, 40000),
]


@pytest.mark.pretrained
@pytest.mark.parametrize("model_name,pc_range,voxel_size,max_num_points,max_num_voxels", CENTERPOINT_MODELS)
def test_pretrained_centerpoint(
    model_name: str,
    pc_range: Tuple[float, ...],
    voxel_size: Tuple[float, ...],
    max_num_points: int,
    max_num_voxels: int,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CenterPoint returns dense per-group head maps, so it needs its own snapshot test.

    There is no in-repo nuScenes *detection* fixture, so a fixed synthetic cloud inside the model's point-cloud
    range is hard-voxelized exactly as the registered transform would. The snapshot concatenates the raw maps of
    every group (heatmap logits and the continuous regression maps, no decoded heading whose `atan2` would flip
    under float noise). TF32 is disabled: the sparse backbone's rounding differs across processes with it on.
    """
    if not _SPCONV_AVAILABLE:
        pytest.skip("spconv is not installed")
    if model_name.startswith("centerpoint-voxel") and not torch.cuda.is_available():
        pytest.skip(f"{model_name} requires CUDA, none available")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    models_dir = models_dir_factory("*.safetensors")

    model, _ = create_model(model_name, task="detection", pretrained=True, return_info=True)
    model = model.to(DEVICE).eval()

    # Seed the input *after* `create_model`: building a pretrained model random-inits its parameters
    # (consuming RNG) before loading weights, so seeding earlier would couple the input to that init.
    torch.manual_seed(0)
    n = 8000
    pos = torch.rand(n, 3)
    for d in range(3):
        pos[:, d] = pos[:, d] * (pc_range[d + 3] - pc_range[d]) + pc_range[d]
    x = torch.rand(n, model.in_channels - 3)
    pos, x = pos.to(DEVICE), x.to(DEVICE)
    batch = torch.zeros(n, dtype=torch.long, device=DEVICE)

    points = torch.cat([pos, x], dim=1)
    voxels, voxel_indices, num_points = hard_voxelize(
        points, batch, voxel_size, pc_range, max_num_points, max_num_voxels
    )
    with torch.no_grad():
        out = model(voxels, voxel_indices[:, 1:], num_points, voxel_indices[:, 0])

    parts = [t.reshape(-1) for key in ("heatmap", "center", "center_z", "dim", "rot", "vel") for t in out[key]]
    _check_output(torch.cat(parts), model_name, force_regen, models_dir)


# The last column subsamples the flattened head maps, which reach tens of MB for the nuScenes grids.
ANCHOR_DETECTION_MODELS: List[Tuple[str, Tuple[float, ...], Tuple[float, ...], int, int, int]] = [
    ("pointpillars.kitti.openpcdet", (0.0, -39.68, -3.0, 69.12, 39.68, 1.0), (0.16, 0.16, 4.0), 32, 40000, 1),
    ("second.kitti.openpcdet", (0.0, -39.68, -3.0, 69.12, 39.68, 1.0), (0.05, 0.05, 0.1), 5, 40000, 1),
    ("pointpillars-multihead.nuscenes.openpcdet", (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0), (0.2, 0.2, 8.0), 20, 30000, 1),
    ("second-multihead.nuscenes.openpcdet", (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0), (0.1, 0.1, 0.2), 10, 60000, 1),
    ("pointpillars.kitti.mmdet3d", (0.0, -39.68, -3.0, 69.12, 39.68, 1.0), (0.16, 0.16, 4.0), 32, 40000, 97),
    ("pointpillars.kitti-car.mmdet3d", (0.0, -39.68, -3.0, 69.12, 39.68, 1.0), (0.16, 0.16, 4.0), 32, 40000, 97),
    ("second.kitti.mmdet3d", (0.0, -40.0, -3.0, 70.4, 40.0, 1.0), (0.05, 0.05, 0.1), 5, 40000, 97),
    ("second.kitti-car.mmdet3d", (0.0, -40.0, -3.0, 70.4, 40.0, 1.0), (0.05, 0.05, 0.1), 5, 40000, 97),
    ("pointpillars.nuscenes.mmdet3d", (-50.0, -50.0, -5.0, 50.0, 50.0, 3.0), (0.25, 0.25, 8.0), 64, 40000, 97),
    ("pointpillars-fpn.nuscenes.mmdet3d", (-50.0, -50.0, -5.0, 50.0, 50.0, 3.0), (0.25, 0.25, 8.0), 64, 40000, 97),
]


@pytest.mark.pretrained
@pytest.mark.parametrize("model_name,pc_range,voxel_size,max_num_points,max_num_voxels,stride", ANCHOR_DETECTION_MODELS)
def test_pretrained_anchor_detection(
    model_name: str,
    pc_range: Tuple[float, ...],
    voxel_size: Tuple[float, ...],
    max_num_points: int,
    max_num_voxels: int,
    stride: int,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PointPillars / SECOND emit a dict of dense anchor predictions, so they need their own snapshot test.

    There is no in-repo KITTI / nuScenes *detection* fixture small enough for a forward, so a fixed
    synthetic cloud inside the model's point-cloud range is used; this still pins the pretrained weights
    against regressions. The synthetic points are hard-voxelized exactly as the registered `HardVoxelize`
    transform would, then fed to the model as voxel keys. TF32 is disabled so the spconv forward is
    deterministic to ~1e-5 across processes (TF32 rounding otherwise flips a borderline box's direction
    bin). The snapshot is the raw RPN `cls` + `box`, not the decoded `batch_box`: the decode reconstructs
    heading via `atan2`, whose ±pi branch cut flips a box near that heading by 2*pi under even fp32-level
    noise, which a value snapshot cannot track; the raw sincos box residuals are continuous and stable.
    """
    if not _SPCONV_AVAILABLE:
        pytest.skip("spconv is not installed")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    models_dir = models_dir_factory("*.safetensors")

    model, _ = create_model(model_name, task="detection", pretrained=True, return_info=True)
    model = model.to(DEVICE).eval()

    # Seed the input *after* `create_model`: building a pretrained model random-inits its parameters
    # (consuming RNG) before loading weights, so seeding earlier would couple the input to that init.
    torch.manual_seed(0)
    n_per_scene, batch_size = 8000, 2
    pos = torch.rand(n_per_scene * batch_size, 3)
    for d in range(3):
        pos[:, d] = pos[:, d] * (pc_range[d + 3] - pc_range[d]) + pc_range[d]
    x = torch.rand(n_per_scene * batch_size, model.in_channels - 3)
    pos, x = pos.to(DEVICE), x.to(DEVICE)
    batch = torch.arange(batch_size).repeat_interleave(n_per_scene).to(DEVICE)

    points = torch.cat([pos, x], dim=1)
    voxels, voxel_indices, num_points = hard_voxelize(
        points, batch, voxel_size, pc_range, max_num_points, max_num_voxels
    )
    with torch.no_grad():
        out = model(voxels, voxel_indices[:, 1:], num_points, voxel_indices[:, 0])

    parts: List[Tensor] = []
    for key in ("cls", "box"):
        value = out[key]
        tensors = value if isinstance(value, (list, tuple)) else [value]
        parts += [t.reshape(-1)[::stride] for t in tensors]
    _check_output(torch.cat(parts), model_name, force_regen, models_dir)


KITTI_RANGE = (0.0, -40.0, -3.0, 70.4, 40.0, 1.0)


# Fixed RoIs (four per scene) so the second stage is pinned without depending on the proposal NMS, whose near-ties
# flip under float noise on a random cloud.
KITTI_ROIS = [
    [10.0, 0.0, -1.0, 3.9, 1.6, 1.56, 0.0],
    [20.0, 5.0, -1.0, 3.9, 1.6, 1.56, 0.8],
    [30.0, -8.0, -0.8, 0.8, 0.6, 1.73, -0.4],
    [45.0, 12.0, -0.8, 1.76, 0.6, 1.73, 1.57],
]


def _kitti_two_stage_inputs(in_channels: int) -> Tuple[Tensor, ...]:
    """A fixed synthetic two-scene cloud inside the KITTI range, hard-voxelized as the registered transform does."""
    torch.manual_seed(0)
    n_per_scene, batch_size = 8000, 2
    pos = torch.rand(n_per_scene * batch_size, 3)
    for d in range(3):
        pos[:, d] = pos[:, d] * (KITTI_RANGE[d + 3] - KITTI_RANGE[d]) + KITTI_RANGE[d]
    x = torch.rand(n_per_scene * batch_size, in_channels - 3)
    pos, x = pos.to(DEVICE), x.to(DEVICE)
    batch = torch.arange(batch_size).repeat_interleave(n_per_scene).to(DEVICE)
    voxels, voxel_indices, num_points = hard_voxelize(
        torch.cat([pos, x], dim=1),
        batch,
        (0.05, 0.05, 0.1),
        KITTI_RANGE,
        5,
        40000,
    )
    rois = torch.tensor(KITTI_ROIS * batch_size, device=DEVICE)
    roi_batch = torch.arange(batch_size, device=DEVICE).repeat_interleave(len(KITTI_ROIS))
    return voxels, voxel_indices[:, 1:], num_points, voxel_indices[:, 0], x, pos, batch, rois, roi_batch


@pytest.mark.pretrained
def test_pretrained_dynamic_voxel_detection(
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SECOND on dynamic voxels: a strided sample of the anchor head maps, the input voxelized as `DynamicVoxelize`."""
    if not (_SPCONV_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("SECOND needs spconv and CUDA")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    models_dir = models_dir_factory("*.safetensors")
    model_name = "second-dynamic-voxel.kitti.mmdet3d"
    model = create_model(model_name, task="detection", pretrained=True).to(DEVICE).eval()

    torch.manual_seed(0)
    n_per_scene, batch_size = 8000, 2
    pos = torch.rand(n_per_scene * batch_size, 3)
    for d in range(3):
        pos[:, d] = pos[:, d] * (KITTI_RANGE[d + 3] - KITTI_RANGE[d]) + KITTI_RANGE[d]
    points = torch.cat([pos, torch.rand(n_per_scene * batch_size, model.in_channels - 3)], dim=1).to(DEVICE)
    batch = torch.arange(batch_size).repeat_interleave(n_per_scene).to(DEVICE)
    voxels, voxel_indices, _ = dynamic_voxelize(points, batch, (0.05, 0.05, 0.1), KITTI_RANGE)
    num_points = torch.ones(voxels.shape[0], dtype=torch.int32, device=DEVICE)
    with torch.no_grad():
        out = model(voxels.unsqueeze(1), voxel_indices[:, 1:], num_points, voxel_indices[:, 0])

    parts = [out["cls"].reshape(-1)[::97], out["box"].reshape(-1)[::97]]
    _check_output(torch.cat(parts), model_name, force_regen, models_dir)


@pytest.mark.pretrained
def test_pretrained_pv_rcnn(
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PV-RCNN: a strided sample of the anchor head maps and the second stage on fixed RoIs."""
    if not (_SPCONV_AVAILABLE and _PYG_LIB_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("PV-RCNN needs spconv, pyg-lib and CUDA")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    models_dir = models_dir_factory("*.safetensors")
    model_name = "pv-rcnn.kitti.mmdet3d"
    model = create_model(model_name, task="detection", pretrained=True).to(DEVICE).eval()
    assert isinstance(model, PVRCNNDetection)

    voxels, pos_voxel, num_points, batch_voxel, x, pos, batch, rois, roi_batch = _kitti_two_stage_inputs(
        model.in_channels
    )
    with torch.no_grad():
        features, bev, stages = model.encode(voxels, pos_voxel, num_points, batch_voxel)
        out = model.forward_head(features)
        rcnn_cls, rcnn_reg = model.refine(rois, roi_batch, x, pos, batch, stages, bev)

    parts = [out["cls"].reshape(-1)[::97], out["box"].reshape(-1)[::97], rcnn_cls.reshape(-1), rcnn_reg.reshape(-1)]
    _check_output(torch.cat(parts), model_name, force_regen, models_dir)


@pytest.mark.pretrained
def test_pretrained_voxel_rcnn(
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Voxel R-CNN: a strided sample of the anchor head maps and the second stage on fixed RoIs."""
    if not (_SPCONV_AVAILABLE and _PYG_LIB_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("Voxel R-CNN needs spconv, pyg-lib and CUDA")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    models_dir = models_dir_factory("*.safetensors")
    model_name = "voxel-rcnn.kitti-car.openpcdet"
    model = create_model(model_name, task="detection", pretrained=True).to(DEVICE).eval()
    assert isinstance(model, VoxelRCNNDetection)

    voxels, pos_voxel, num_points, batch_voxel, _, _, _, rois, roi_batch = _kitti_two_stage_inputs(model.in_channels)
    with torch.no_grad():
        features, stages = model.encode(voxels, pos_voxel, num_points, batch_voxel)
        out = model.forward_head(features)
        rcnn_cls, rcnn_reg = model.refine(rois, roi_batch, stages)

    parts = [out["cls"].reshape(-1)[::97], out["box"].reshape(-1)[::97], rcnn_cls.reshape(-1), rcnn_reg.reshape(-1)]
    _check_output(torch.cat(parts), model_name, force_regen, models_dir)


@pytest.mark.pretrained
def test_pretrained_geotransformer_3dmatch(
    dataset_factory: Callable[..., Dataset],
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """GeoTransformer returns a dict of matching tensors and `decode` a transform, so it needs its own snapshot test.

    The snapshot is the superpoint features of the reference cloud and the decoded transform of the first fixture
    pair; the superpoint correspondences themselves come from a top-k selection and are left out.
    """
    if not _PYG_LIB_AVAILABLE:
        pytest.skip("pyg-lib is not installed")

    models_dir = models_dir_factory("*.safetensors")
    model_name = "geotransformer.3dmatch.zheng-qin"
    model = create_model(model_name, task="registration", pretrained=True).to(DEVICE).eval()

    dataset = dataset_factory("threedmatch")
    data = collate([dataset[0]], cat_keys=["ref_pos"], stack_keys=["transform"])
    data = {k: v.to(DEVICE) if hasattr(v, "to") else v for k, v in data.items()}
    with torch.no_grad():
        out = model(None, data["pos"], data["batch"], None, data["ref_pos"], data["batch_ref_pos"])
        registration = model.decode(out)

    reduced = torch.cat([out["ref_feats_c"].reshape(-1), registration["transform"].reshape(-1)])
    _check_output(reduced, model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize(
    "model_name, scale, num_points",
    [
        pytest.param("predator.kitti.prs-eth", 60.0, 6000, id="predator-kitti"),
        pytest.param("predator.modelnet40.prs-eth", 1.0, 700, id="predator-modelnet40"),
        pytest.param("regtr.modelnet40.zi-jian-yew", 1.0, 700, id="regtr-modelnet40"),
    ],
)
def test_pretrained_registration_synthetic(
    model_name: str,
    scale: float,
    num_points: int,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """The KITTI and ModelNet checkpoints of Predator and RegTR on a seeded synthetic pair at their training scale."""
    if not _PYG_LIB_AVAILABLE:
        pytest.skip("pyg-lib is not installed")

    models_dir = models_dir_factory("*.safetensors")
    model = create_model(model_name, task="registration", pretrained=True).to(DEVICE).eval()
    torch.manual_seed(0)
    ref_pos = (torch.rand(num_points, 3) * torch.tensor([scale, scale, scale / 50])).to(DEVICE)
    pos = (ref_pos + torch.tensor([0.1, -0.2, 0.01], device=DEVICE) * scale)[: num_points - num_points // 10]
    zeros = torch.zeros(ref_pos.size(0), dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        out = model(None, pos, zeros[: pos.size(0)], None, ref_pos, zeros)
    _check_output(_registration_snapshot(model, out), model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize(
    "model_name",
    [
        pytest.param("predator.3dmatch.prs-eth", id="predator"),
        pytest.param("regtr.3dmatch.zi-jian-yew", id="regtr"),
    ],
)
def test_pretrained_registration_3dmatch(
    model_name: str,
    dataset_factory: Callable[..., Dataset],
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """Predator and RegTR on the first fixture pair: a strided sample of the point outputs of the reference cloud.

    Predator's `decode` draws its sample points and RANSAC hypotheses at random, so its snapshot stops at `forward`;
    RegTR's weighted Procrustes is deterministic and its transform is part of the snapshot.

    The fixture rooms lie on a 2.5 cm lattice, where many neighbors are equidistant and the last bit of a subsampled
    point, which CUDA does not reproduce from one run to the next, picks the neighborhoods. A seeded millimetre of
    noise on the pair breaks the ties.
    """
    if not _PYG_LIB_AVAILABLE:
        pytest.skip("pyg-lib is not installed")

    models_dir = models_dir_factory("*.safetensors")
    model = create_model(model_name, task="registration", pretrained=True).to(DEVICE).eval()
    dataset = dataset_factory("threedmatch")
    data = collate([dataset[0]], cat_keys=["ref_pos"], stack_keys=["transform"])
    generator = torch.Generator().manual_seed(0)
    pos = data["pos"] + 1e-3 * torch.randn(data["pos"].shape, generator=generator)
    ref_pos = data["ref_pos"] + 1e-3 * torch.randn(data["ref_pos"].shape, generator=generator)
    with torch.no_grad():
        out = model(
            None,
            pos.to(DEVICE),
            data["batch"].to(DEVICE),
            None,
            ref_pos.to(DEVICE),
            data["batch_ref_pos"].to(DEVICE),
        )
    _check_output(_registration_snapshot(model, out), model_name, force_regen, models_dir)


def _registration_snapshot(model: torch.nn.Module, out: Any) -> Tensor:
    if isinstance(model, PredatorRegistration):
        return torch.cat([out["ref_feats"][::17].reshape(-1), out["ref_overlap"][::17], out["ref_saliency"][::17]])
    assert isinstance(model, RegTRRegistration)
    transform = model.decode(out)["transform"]
    return torch.cat([out["ref_corr"].reshape(-1), out["ref_overlap"], transform.reshape(-1)])


@pytest.mark.pretrained
def test_pretrained_second_iou(
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SECOND-IoU: a strided sample of the anchor head maps and the IoU head on fixed RoIs."""
    if not (_SPCONV_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("SECOND-IoU needs spconv and CUDA")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    models_dir = models_dir_factory("*.safetensors")
    model_name = "second-iou.kitti.openpcdet"
    model = create_model(model_name, task="detection", pretrained=True).to(DEVICE).eval()
    assert isinstance(model, SECONDIoUDetection)

    voxels, pos_voxel, num_points, batch_voxel, _, _, _, rois, roi_batch = _kitti_two_stage_inputs(model.in_channels)
    with torch.no_grad():
        features = model.forward_features(voxels, pos_voxel, num_points, batch_voxel)
        out = model.forward_head(features)
        rcnn_cls = model.roi_head(rois, roi_batch, features)

    parts = [out["cls"].reshape(-1)[::97], out["box"].reshape(-1)[::97], rcnn_cls.reshape(-1)]
    _check_output(torch.cat(parts), model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize(
    "model_name",
    [
        pytest.param("part-a2.kitti.mmdet3d", id="part-a2.kitti.mmdet3d"),
        pytest.param("part-a2.kitti-car.mmdet3d", id="part-a2.kitti-car.mmdet3d"),
    ],
)
def test_pretrained_parta2(
    model_name: str,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Part-A2: a strided sample of the anchor head maps and the second stage on fixed RoIs."""
    if not (_SPCONV_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("Part-A2 needs spconv and CUDA")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    models_dir = models_dir_factory("*.safetensors")
    model = create_model(model_name, task="detection", pretrained=True).to(DEVICE).eval()
    assert isinstance(model, PartA2Detection)

    voxels, pos_voxel, num_points, batch_voxel, _, _, _, rois, roi_batch = _kitti_two_stage_inputs(model.in_channels)
    with torch.no_grad():
        features, stages = model.encode(voxels, pos_voxel, num_points, batch_voxel)
        voxel_features = model.decoder(stages)
        out = model.forward_head(features)
        rcnn_cls, rcnn_reg = model.refine(rois, roi_batch, voxel_features, pos_voxel, batch_voxel)

    parts = [out["cls"].reshape(-1)[::97], out["box"].reshape(-1)[::97], rcnn_cls.reshape(-1), rcnn_reg.reshape(-1)]
    _check_output(torch.cat(parts), model_name, force_regen, models_dir)


@pytest.mark.pretrained
def test_pretrained_spformer(
    dataset_factory: Callable[..., Dataset],
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """SPFormer reads per-point superpoints and the point-to-voxel `inverse` map, so the two scenes are collated with
    `cat_keys=[DataKeys.INVERSE]` for the point batch. The snapshot is the last layer's class logits, scores and mask
    logits.
    """
    if not _SPCONV_AVAILABLE:
        pytest.skip("spconv is not installed")

    models_dir = models_dir_factory("*.safetensors")
    model_name = "spformer.scannet.jiahao-sun"
    model, info = create_model(model_name, task="instance-segmentation", pretrained=True, return_info=True)
    model = model.to(DEVICE).eval()

    dataset = dataset_factory("scannet20_superpoint", transform=info["transform"])
    data = collate([dataset[0], dataset[1]], cat_keys=[DataKeys.INVERSE])
    data = {k: v.to(DEVICE) if hasattr(v, "to") else v for k, v in data.items()}
    with torch.no_grad():
        output = model(*select_inputs(data, info["input_keys"]))

    snapshot = torch.cat(
        [output["class_logits"].flatten(), output["scores"].flatten(), output["mask_logits"].flatten()]
    )
    _check_output(snapshot, model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize(
    "model_name, scale, num_points",
    [
        pytest.param("geotransformer.kitti.zheng-qin", 60.0, 6000, id="kitti"),
        pytest.param("geotransformer.modelnet40.zheng-qin", 1.0, 700, id="modelnet40"),
    ],
)
def test_pretrained_geotransformer_synthetic(
    model_name: str,
    scale: float,
    num_points: int,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """The KITTI and ModelNet checkpoints run on a seeded synthetic pair at the scale of their training data."""
    if not _PYG_LIB_AVAILABLE:
        pytest.skip("pyg-lib is not installed")

    models_dir = models_dir_factory("*.safetensors")
    model = create_model(model_name, task="registration", pretrained=True).to(DEVICE).eval()

    # Seed after `create_model`: building a pretrained model random-inits its parameters before loading weights. The
    # pair is a flat patch, like a LiDAR ground sweep or an object surface, so the superpoint count stays moderate.
    torch.manual_seed(0)
    ref_pos = torch.rand(num_points, 3) * torch.tensor([scale, scale, scale / 50])
    ref_pos = ref_pos.to(DEVICE)
    pos = (ref_pos + torch.tensor([0.1, -0.2, 0.01], device=DEVICE) * scale)[: num_points - num_points // 10]
    zeros = torch.zeros(ref_pos.size(0), dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        out = model(None, pos, zeros[: pos.size(0)], None, ref_pos, zeros)
        registration = model.decode(out)

    reduced = torch.cat([out["ref_feats_c"].reshape(-1), registration["transform"].reshape(-1)])
    _check_output(reduced, model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize(
    "model_name",
    [
        pytest.param("forainet.for-instance.prs-eth", id="forainet"),
        pytest.param("segment-any-tree.for-instance.nibio", id="segment-any-tree"),
    ],
)
def test_pretrained_forainet(
    model_name: str,
    dataset_factory: Callable[..., Dataset],
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """The registered transform keeps one random point per voxel, so the generator is seeded before the plot is read.
    The snapshot is every tenth voxel's semantic logits, offset and embedding, then the scores of the annotated trees.
    """
    if not _SPCONV_AVAILABLE:
        pytest.skip("spconv is not installed")

    models_dir = models_dir_factory("*.safetensors")
    model, info = create_model(model_name, task="instance-segmentation", pretrained=True, return_info=True)
    model = model.to(DEVICE).eval()
    assert isinstance(model, ForAINetInstanceSegmentation)

    torch.manual_seed(0)
    dataset = dataset_factory("forinstance", transform=info["transform"])
    data = collate([dataset[0]], batch_from=DataKeys.POS)
    data = {k: v.to(DEVICE) if hasattr(v, "to") else v for k, v in data.items()}
    mask_index, trees = instance_to_mask(data[DataKeys.INSTANCE])
    with torch.no_grad():
        output = model(*select_inputs(data, info["input_keys"]))
        scores = model.score(output["features"], output["pos_grid"], mask_index, len(trees))

    snapshot = torch.cat([output["semantic_logits"], output["offset"], output["embedding"]], dim=1)[::10]
    _check_output(torch.cat([snapshot.flatten(), scores.flatten()]), model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize(
    "model_name",
    [
        pytest.param("sgiformer-small.scannet.lei-yao", id="small-scannet"),
        pytest.param("sgiformer-large.scannet.lei-yao", id="large-scannet"),
        pytest.param("sgiformer-small.scannet200.lei-yao", id="small-scannet200"),
    ],
)
def test_pretrained_sgiformer(
    model_name: str,
    dataset_factory: Callable[..., Dataset],
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """SGIFormer reads per-point superpoints and the point-to-voxel `inverse` map like SPFormer; the ScanNet200
    checkpoint runs on the ScanNet scenes too, its labels are not read. The snapshot is the last layer's class and mask
    logits.
    """
    if not _SPCONV_AVAILABLE:
        pytest.skip("spconv is not installed")

    models_dir = models_dir_factory("*.safetensors")
    model, info = create_model(model_name, task="instance-segmentation", pretrained=True, return_info=True)
    model = model.to(DEVICE).eval()

    dataset = dataset_factory("scannet20_superpoint", transform=info["transform"])
    data = collate([dataset[0], dataset[1]], cat_keys=[DataKeys.INVERSE])
    data = {k: v.to(DEVICE) if hasattr(v, "to") else v for k, v in data.items()}
    with torch.no_grad():
        output = model(*select_inputs(data, info["input_keys"]))

    snapshot = torch.cat([output["class_logits"].flatten(), output["mask_logits"].flatten()])
    _check_output(snapshot, model_name, force_regen, models_dir)


@pytest.mark.pretrained
def test_pretrained_softgroup(
    dataset_factory: Callable[..., Dataset],
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
) -> None:
    """SoftGroup groups the points of the two scenes into proposals; the snapshot is the point semantic logits and
    offsets, then the class logits, mask IoUs and mask logits of the proposals. The scenes hold a few hundred points,
    so the grouping links points farther apart and keeps smaller regions than the checkpoint's.
    """
    if not _SPCONV_AVAILABLE or not _PYG_LIB_AVAILABLE:
        pytest.skip("spconv or pyg-lib is not installed")

    models_dir = models_dir_factory("*.safetensors")
    model_name = "softgroup.scannet.thang-vu"
    model, info = create_model(
        model_name,
        task="instance-segmentation",
        pretrained=True,
        return_info=True,
        cluster_radius=0.2,
        min_cluster_size=[1, 1, 4, 13, 3, 9, 4, 4, 7, 12, 2, 4, 5, 11, 4, 5, 3, 1, 4, 3],
    )
    model = model.to(DEVICE).eval()

    dataset = dataset_factory("scannet20", transform=info["transform"])
    data = collate([dataset[0], dataset[1]], cat_keys=[DataKeys.INVERSE])
    data = {k: v.to(DEVICE) if hasattr(v, "to") else v for k, v in data.items()}
    with torch.no_grad():
        output = model(*select_inputs(data, info["input_keys"]))

    assert output["proposal_batch"].numel() > 0
    snapshot = torch.cat(
        [
            output["semantic_logits"].flatten(),
            output["offsets"].flatten(),
            output["class_logits"].flatten(),
            output["iou_scores"].flatten(),
            output["mask_logits"].flatten(),
        ]
    )
    _check_output(snapshot, model_name, force_regen, models_dir)


@pytest.mark.pretrained
@pytest.mark.parametrize(
    "model_name",
    [
        pytest.param("fcaf3d.scannet.mmdet3d", id="fcaf3d.scannet.mmdet3d"),
        pytest.param("fcaf3d.sunrgbd.mmdet3d", id="fcaf3d.sunrgbd.mmdet3d"),
        pytest.param("fcaf3d.s3dis-area5.mmdet3d", id="fcaf3d.s3dis-area5.mmdet3d"),
        pytest.param("tr3d.scannet.mmdet3d", id="tr3d.scannet.mmdet3d"),
        pytest.param("tr3d.sunrgbd.mmdet3d", id="tr3d.sunrgbd.mmdet3d"),
        pytest.param("tr3d.s3dis-area5.mmdet3d", id="tr3d.s3dis-area5.mmdet3d"),
    ],
)
def test_pretrained_sparse_indoor_detection(
    model_name: str,
    force_regen: bool,
    models_dir_factory: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FCAF3D / TR3D: a strided sample of the per-location class logits and box regression on two synthetic rooms."""
    if not (_SPCONV_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("FCAF3D and TR3D need spconv and CUDA")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    models_dir = models_dir_factory("*.safetensors")
    model = create_model(model_name, task="detection", pretrained=True).to(DEVICE).eval()

    # Seed after `create_model`, whose random initialization consumes the generator.
    torch.manual_seed(0)
    n_per_scene, batch_size = 20000, 2
    pos = torch.rand(n_per_scene * batch_size, 3) * torch.tensor([4.0, 4.0, 2.5])
    pos[0::3, 2] = 0.0
    pos[1::3, 0] = 0.0
    x = torch.rand(n_per_scene * batch_size, model.in_channels)
    batch = torch.arange(batch_size).repeat_interleave(n_per_scene)
    with torch.no_grad():
        out = model(x.to(DEVICE), pos.to(DEVICE), batch.to(DEVICE))

    parts = [out["cls_logits"].reshape(-1)[::97], out["boxes"].reshape(-1)[::97]]
    _check_output(torch.cat(parts), model_name, force_regen, models_dir)
