#!/usr/bin/env bash
# Benchmark every pretrained checkpoint of the model zoo, one line per checkpoint, fastest first.
#
# Usage:
#     ROOT=/path/to/datasets bash examples/benchmark.sh

set -euo pipefail

ROOT="${ROOT:-data}"
RUN="uv run --no-sync python"

# Classification (ModelNet40, ScanObjectNN)
$RUN examples/pointnet/classification_modelnet40_benchmark.py --root "$ROOT" --model pointnet.modelnet40.jiawei-ren
$RUN examples/pointnet/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointnet.scanobjectnn-hardest.openpoints
$RUN examples/pointnet2/classification_modelnet40_benchmark.py --root "$ROOT" --model pointnet2-ssg.modelnet40.xu-yan
$RUN examples/pointnet2/classification_modelnet40_benchmark.py --root "$ROOT" --model pointnet2-msg.modelnet40.xu-yan
$RUN examples/pointnet2/classification_modelnet40_benchmark.py --root "$ROOT" --model pointnet2.modelnet40.openpoints
$RUN examples/pointnet2/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointnet2.scanobjectnn-hardest.openpoints
$RUN examples/pointnext/classification_modelnet40_benchmark.py --root "$ROOT" --model pointnext-sm-c64.modelnet40.openpoints
$RUN examples/pointnext/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointnext-sm.scanobjectnn-hardest.openpoints
$RUN examples/pointmlp/classification_modelnet40_benchmark.py --root "$ROOT" --model pointmlp-base.modelnet40.xu-ma
$RUN examples/pointmlp/classification_modelnet40_benchmark.py --root "$ROOT" --model pointmlp-elite.modelnet40.xu-ma
$RUN examples/pointmlp/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointmlp-base.scanobjectnn-hardest.xu-ma
$RUN examples/pointmlp/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointmlp-elite.scanobjectnn-hardest.xu-ma
$RUN examples/pointconv/classification_modelnet40_benchmark.py --root "$ROOT" --model pointconv-density-base.modelnet40.wenxuan-wu
$RUN examples/dgcnn/classification_modelnet40_benchmark.py --root "$ROOT" --model dgcnn.modelnet40-1024.an-tao
$RUN examples/dgcnn/classification_modelnet40_benchmark.py --root "$ROOT" --model dgcnn.modelnet40-2048.an-tao
$RUN examples/pct/classification_modelnet40_benchmark.py --root "$ROOT" --model pct.modelnet40.strawberry-eat-mango
$RUN examples/curvenet/classification_modelnet40_benchmark.py --root "$ROOT" --model curvenet.modelnet40.tiange-xiang
$RUN examples/point_mae/classification_modelnet40_benchmark.py --root "$ROOT" --model point-mae-base.modelnet40.yatian-pang
$RUN examples/point_mae/classification_modelnet40_benchmark.py --root "$ROOT" --model point-mae-base.modelnet40-8k.yatian-pang
$RUN examples/point_mae/classification_scanobjectnn_benchmark.py --root "$ROOT" --model point-mae-base.scanobjectnn-objbg.yatian-pang
$RUN examples/point_mae/classification_scanobjectnn_benchmark.py --root "$ROOT" --model point-mae-base.scanobjectnn-objonly.yatian-pang
$RUN examples/point_mae/classification_scanobjectnn_benchmark.py --root "$ROOT" --model point-mae-base.scanobjectnn-hardest.yatian-pang
$RUN examples/recon/classification_modelnet40_benchmark.py --root "$ROOT" --model recon.modelnet40.zekun-qi
$RUN examples/recon/classification_modelnet40_benchmark.py --root "$ROOT" --model recon.modelnet40-8k.zekun-qi
$RUN examples/act/classification_modelnet40_benchmark.py --root "$ROOT" --model act.modelnet40.runpei-dong
$RUN examples/pcp_mae/classification_modelnet40_benchmark.py --root "$ROOT" --model pcp-mae.modelnet40.xiangdong-zhang
$RUN examples/point2vec/classification_modelnet40_benchmark.py --root "$ROOT" --model point2vec.modelnet40.karim-knaebel
$RUN examples/recon/classification_scanobjectnn_benchmark.py --root "$ROOT" --model recon.scanobjectnn-objbg.zekun-qi
$RUN examples/recon/classification_scanobjectnn_benchmark.py --root "$ROOT" --model recon.scanobjectnn-objonly.zekun-qi
$RUN examples/recon/classification_scanobjectnn_benchmark.py --root "$ROOT" --model recon.scanobjectnn-hardest.zekun-qi
$RUN examples/act/classification_scanobjectnn_benchmark.py --root "$ROOT" --model act.scanobjectnn-objbg.runpei-dong
$RUN examples/act/classification_scanobjectnn_benchmark.py --root "$ROOT" --model act.scanobjectnn-objonly.runpei-dong
$RUN examples/act/classification_scanobjectnn_benchmark.py --root "$ROOT" --model act.scanobjectnn-hardest.runpei-dong
$RUN examples/pcp_mae/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pcp-mae.scanobjectnn-objbg.xiangdong-zhang
$RUN examples/pcp_mae/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pcp-mae.scanobjectnn-objonly.xiangdong-zhang
$RUN examples/pcp_mae/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pcp-mae.scanobjectnn-hardest.xiangdong-zhang
$RUN examples/point2vec/classification_scanobjectnn_benchmark.py --root "$ROOT" --model point2vec.scanobjectnn-hardest.karim-knaebel
$RUN examples/point_bert/classification_modelnet40_benchmark.py --root "$ROOT" --model point-bert-base.modelnet40.xumin-yu
$RUN examples/point_bert/classification_modelnet40_benchmark.py --root "$ROOT" --model point-bert-base.modelnet40-4k.xumin-yu
$RUN examples/point_bert/classification_modelnet40_benchmark.py --root "$ROOT" --model point-bert-base.modelnet40-8k.xumin-yu
$RUN examples/point_bert/classification_scanobjectnn_benchmark.py --root "$ROOT" --model point-bert-base.scanobjectnn-objbg.xumin-yu
$RUN examples/point_bert/classification_scanobjectnn_benchmark.py --root "$ROOT" --model point-bert-base.scanobjectnn-objonly.xumin-yu
$RUN examples/point_bert/classification_scanobjectnn_benchmark.py --root "$ROOT" --model point-bert-base.scanobjectnn-hardest.xumin-yu
$RUN examples/point_m2ae/classification_modelnet40_benchmark.py --root "$ROOT" --model point-m2ae-base.modelnet40.renrui-zhang
$RUN examples/point_m2ae/classification_scanobjectnn_benchmark.py --root "$ROOT" --model point-m2ae-base.scanobjectnn-objbg.renrui-zhang
$RUN examples/point_m2ae/classification_scanobjectnn_benchmark.py --root "$ROOT" --model point-m2ae-base.scanobjectnn-hardest.renrui-zhang
$RUN examples/point_mamba/classification_modelnet40_benchmark.py --root "$ROOT" --model point-mamba-base.modelnet40.dingkang-liang
$RUN examples/point_mamba/classification_scanobjectnn_benchmark.py --root "$ROOT" --model point-mamba-base.scanobjectnn-objbg.dingkang-liang
$RUN examples/point_mamba/classification_scanobjectnn_benchmark.py --root "$ROOT" --model point-mamba-base.scanobjectnn-objonly.dingkang-liang
$RUN examples/point_mamba/classification_scanobjectnn_benchmark.py --root "$ROOT" --model point-mamba-base.scanobjectnn-hardest.dingkang-liang
$RUN examples/pointgpt/classification_modelnet40_benchmark.py --root "$ROOT" --model pointgpt-s.modelnet40.guangyan-chen
$RUN examples/pointgpt/classification_modelnet40_benchmark.py --root "$ROOT" --model pointgpt-b.modelnet40.guangyan-chen
$RUN examples/pointgpt/classification_modelnet40_benchmark.py --root "$ROOT" --model pointgpt-l.modelnet40.guangyan-chen
$RUN examples/pointgpt/classification_modelnet40_benchmark.py --root "$ROOT" --model pointgpt-s.modelnet40-8k.guangyan-chen
$RUN examples/pointgpt/classification_modelnet40_benchmark.py --root "$ROOT" --model pointgpt-b.modelnet40-8k.guangyan-chen
$RUN examples/pointgpt/classification_modelnet40_benchmark.py --root "$ROOT" --model pointgpt-l.modelnet40-8k.guangyan-chen
$RUN examples/pointgpt/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointgpt-s.scanobjectnn-objbg.guangyan-chen
$RUN examples/pointgpt/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointgpt-b.scanobjectnn-objbg.guangyan-chen
$RUN examples/pointgpt/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointgpt-l.scanobjectnn-objbg.guangyan-chen
$RUN examples/pointgpt/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointgpt-s.scanobjectnn-objonly.guangyan-chen
$RUN examples/pointgpt/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointgpt-b.scanobjectnn-objonly.guangyan-chen
$RUN examples/pointgpt/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointgpt-l.scanobjectnn-objonly.guangyan-chen
$RUN examples/pointgpt/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointgpt-s.scanobjectnn-hardest.guangyan-chen
$RUN examples/pointgpt/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointgpt-b.scanobjectnn-hardest.guangyan-chen
$RUN examples/pointgpt/classification_scanobjectnn_benchmark.py --root "$ROOT" --model pointgpt-l.scanobjectnn-hardest.guangyan-chen
$RUN examples/octformer/classification_modelnet40_benchmark.py --root "$ROOT" --model octformer-base.modelnet40.octree-nn

# Part segmentation (ShapeNetPart)
$RUN examples/dgcnn/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model dgcnn.shapenetpart.an-tao
$RUN examples/curvenet/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model curvenet.shapenetpart.tiange-xiang
$RUN examples/pointnext/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model pointnext-sm.shapenetpart.openpoints
$RUN examples/pointnext/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model pointnext-sm-c64.shapenetpart.openpoints
$RUN examples/pointnext/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model pointnext-sm-c160.shapenetpart.openpoints
$RUN examples/point_mae/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model point-mae-base.shapenetpart.yatian-pang
$RUN examples/point_m2ae/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model point-m2ae-base.shapenetpart.renrui-zhang
$RUN examples/recon/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model recon.shapenetpart.zekun-qi
$RUN examples/point2vec/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model point2vec.shapenetpart.karim-knaebel
$RUN examples/pointgpt/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model pointgpt-s.shapenetpart.guangyan-chen
$RUN examples/pointgpt/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model pointgpt-b.shapenetpart.guangyan-chen
$RUN examples/pointgpt/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model pointgpt-l.shapenetpart.guangyan-chen
$RUN examples/pvcnn/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model pvcnn-c0p25.shapenetpart.mit-han-lab
$RUN examples/pvcnn/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model pvcnn-c0p25-dml.shapenetpart.mit-han-lab
$RUN examples/pvcnn/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model pvcnn-c0p5.shapenetpart.mit-han-lab
$RUN examples/pvcnn/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model pvcnn.shapenetpart.mit-han-lab
$RUN examples/pvcnn/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model pvcnn-dml.shapenetpart.mit-han-lab
$RUN examples/pointnet2/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model pointnet2-ssg.shapenetpart.mit-han-lab
$RUN examples/pointnet2/part_segmentation_shapenetpart_benchmark.py --root "$ROOT" --model pointnet2-msg.shapenetpart.mit-han-lab

# Indoor instance segmentation (ScanNet, ScanNet200)
$RUN examples/spformer/instance_segmentation_scannet_benchmark.py --root "$ROOT" --model spformer.scannet.jiahao-sun
$RUN examples/sgiformer/instance_segmentation_scannet_benchmark.py --root "$ROOT" --model sgiformer-small.scannet.lei-yao
$RUN examples/sgiformer/instance_segmentation_scannet_benchmark.py --root "$ROOT" --model sgiformer-large.scannet.lei-yao
$RUN examples/sgiformer/instance_segmentation_scannet_benchmark.py --root "$ROOT" --dataset scannet200 --model sgiformer-small.scannet200.lei-yao
$RUN examples/softgroup/instance_segmentation_scannet_benchmark.py --root "$ROOT" --model softgroup.scannet.thang-vu

# Forest instance segmentation (FOR-instance)
$RUN examples/forainet/instance_segmentation_forinstance_benchmark.py --root "$ROOT" --model segment-any-tree.for-instance.nibio
$RUN examples/forainet/instance_segmentation_forinstance_benchmark.py --root "$ROOT" --model forainet.for-instance.prs-eth

# Indoor detection (SUN RGB-D, ScanNet, S3DIS)
$RUN examples/votenet/detection_sunrgbd_benchmark.py --root "$ROOT" --model votenet.sunrgbd.fair
$RUN examples/votenet/detection_scannet_benchmark.py --root "$ROOT" --model votenet.scannet.fair
$RUN examples/votenet/detection_sunrgbd_benchmark.py --root "$ROOT" --model votenet.sunrgbd.mmdet3d
$RUN examples/votenet/detection_scannet_benchmark.py --root "$ROOT" --model votenet.scannet.mmdet3d
$RUN examples/threedetr/detection_sunrgbd_benchmark.py --root "$ROOT" --model 3detr.sunrgbd.fair
$RUN examples/threedetr/detection_sunrgbd_benchmark.py --root "$ROOT" --model 3detr-m.sunrgbd.fair
$RUN examples/threedetr/detection_scannet_benchmark.py --root "$ROOT" --model 3detr.scannet.fair
$RUN examples/threedetr/detection_scannet_benchmark.py --root "$ROOT" --model 3detr-m.scannet.fair
$RUN examples/fcaf3d/detection_benchmark.py --root "$ROOT" --dataset scannet --model fcaf3d.scannet.mmdet3d
$RUN examples/fcaf3d/detection_benchmark.py --root "$ROOT" --dataset sunrgbd --model fcaf3d.sunrgbd.mmdet3d
$RUN examples/fcaf3d/detection_benchmark.py --root "$ROOT" --dataset s3dis --model fcaf3d.s3dis-area5.mmdet3d
$RUN examples/tr3d/detection_benchmark.py --root "$ROOT" --dataset scannet --model tr3d.scannet.mmdet3d
$RUN examples/tr3d/detection_benchmark.py --root "$ROOT" --dataset sunrgbd --model tr3d.sunrgbd.mmdet3d
$RUN examples/tr3d/detection_benchmark.py --root "$ROOT" --dataset s3dis --model tr3d.s3dis-area5.mmdet3d
$RUN examples/groupfree3d/detection_sunrgbd_benchmark.py --root "$ROOT" --model groupfree3d-l6-o256.sunrgbd.ze-liu
$RUN examples/groupfree3d/detection_scannet_benchmark.py --root "$ROOT" --model groupfree3d-l6-o256.scannet.ze-liu
$RUN examples/groupfree3d/detection_scannet_benchmark.py --root "$ROOT" --model groupfree3d-l12-o256.scannet.ze-liu
$RUN examples/groupfree3d/detection_scannet_benchmark.py --root "$ROOT" --model groupfree3d-w2x-l12-o256.scannet.ze-liu
$RUN examples/groupfree3d/detection_scannet_benchmark.py --root "$ROOT" --model groupfree3d-w2x-l12-o512.scannet.ze-liu
$RUN examples/groupfree3d/detection_scannet_benchmark.py --root "$ROOT" --model groupfree3d-l6-o256.scannet.mmdet3d
$RUN examples/groupfree3d/detection_scannet_benchmark.py --root "$ROOT" --model groupfree3d-l12-o256.scannet.mmdet3d
$RUN examples/groupfree3d/detection_scannet_benchmark.py --root "$ROOT" --model groupfree3d-w2x-l12-o256.scannet.mmdet3d
$RUN examples/groupfree3d/detection_scannet_benchmark.py --root "$ROOT" --model groupfree3d-w2x-l12-o512.scannet.mmdet3d

# Outdoor detection (KITTI, nuScenes)
$RUN examples/anchor_detectors/detection_kitti_openpcdet_benchmark.py --root "$ROOT" --model pointpillars.kitti.openpcdet
$RUN examples/anchor_detectors/detection_kitti_mmdet3d_benchmark.py --root "$ROOT" --model pointpillars.kitti.mmdet3d
$RUN examples/anchor_detectors/detection_kitti_mmdet3d_benchmark.py --root "$ROOT" --model pointpillars.kitti-car.mmdet3d
$RUN examples/anchor_detectors/detection_nuscenes_openpcdet_benchmark.py --root "$ROOT" --model pointpillars-multihead.nuscenes.openpcdet
$RUN examples/anchor_detectors/detection_nuscenes_mmdet3d_benchmark.py --root "$ROOT" --model pointpillars.nuscenes.mmdet3d
$RUN examples/anchor_detectors/detection_nuscenes_mmdet3d_benchmark.py --root "$ROOT" --model pointpillars-fpn.nuscenes.mmdet3d
$RUN examples/anchor_detectors/detection_kitti_openpcdet_benchmark.py --root "$ROOT" --model second.kitti.openpcdet
$RUN examples/anchor_detectors/detection_kitti_mmdet3d_benchmark.py --root "$ROOT" --model second.kitti.mmdet3d
$RUN examples/anchor_detectors/detection_kitti_mmdet3d_benchmark.py --root "$ROOT" --model second.kitti-car.mmdet3d
$RUN examples/anchor_detectors/detection_kitti_mmdet3d_benchmark.py --root "$ROOT" --model second-dynamic-voxel.kitti.mmdet3d
$RUN examples/anchor_detectors/detection_kitti_openpcdet_benchmark.py --root "$ROOT" --model second-iou.kitti.openpcdet
$RUN examples/anchor_detectors/detection_nuscenes_openpcdet_benchmark.py --root "$ROOT" --model second-multihead.nuscenes.openpcdet
$RUN examples/pointrcnn/detection_kitti_benchmark.py --root "$ROOT" --model pointrcnn.kitti.openpcdet
$RUN examples/pointrcnn/detection_kitti_benchmark.py --root "$ROOT" --model pointrcnn-iou.kitti.openpcdet
$RUN examples/parta2/detection_kitti_benchmark.py --root "$ROOT" --model part-a2.kitti.mmdet3d
$RUN examples/parta2/detection_kitti_benchmark.py --root "$ROOT" --model part-a2.kitti-car.mmdet3d
$RUN examples/pv_rcnn/detection_kitti_benchmark.py --root "$ROOT" --model pv-rcnn.kitti.mmdet3d
$RUN examples/voxel_rcnn/detection_kitti_benchmark.py --root "$ROOT" --model voxel-rcnn.kitti-car.openpcdet
$RUN examples/voxelnext/detection_nuscenes_benchmark.py --root "$ROOT" --model voxelnext.nuscenes.openpcdet
$RUN examples/centerpoint/detection_nuscenes_benchmark.py --root "$ROOT" --model centerpoint-voxel01.nuscenes.mmdet3d
$RUN examples/centerpoint/detection_nuscenes_benchmark.py --root "$ROOT" --model centerpoint-voxel0075.nuscenes.mmdet3d
$RUN examples/centerpoint/detection_nuscenes_benchmark.py --root "$ROOT" --model centerpoint-pillar02.nuscenes.mmdet3d
$RUN examples/transfusion/detection_nuscenes_benchmark.py --root "$ROOT" --model transfusion-lidar.nuscenes.openpcdet
$RUN examples/lion/detection_nuscenes_benchmark.py --root "$ROOT" --model lion-mamba.nuscenes.zhe-liu

# Segmentation (S3DIS, ScanNet, SemanticKITTI, nuScenes, Toronto-3D, Paris-Lille-3D, FRACTAL)
$RUN examples/dgcnn/segmentation_scannet_benchmark.py --root "$ROOT" --model dgcnn.scannet20.an-tao
$RUN examples/dgcnn/segmentation_s3dis_benchmark.py --root "$ROOT" --model dgcnn.s3dis-area1.an-tao
$RUN examples/dgcnn/segmentation_s3dis_benchmark.py --root "$ROOT" --model dgcnn.s3dis-area2.an-tao
$RUN examples/dgcnn/segmentation_s3dis_benchmark.py --root "$ROOT" --model dgcnn.s3dis-area3.an-tao
$RUN examples/dgcnn/segmentation_s3dis_benchmark.py --root "$ROOT" --model dgcnn.s3dis-area4.an-tao
$RUN examples/dgcnn/segmentation_s3dis_benchmark.py --root "$ROOT" --model dgcnn.s3dis-area5.an-tao
$RUN examples/dgcnn/segmentation_s3dis_benchmark.py --root "$ROOT" --model dgcnn.s3dis-area6.an-tao
$RUN examples/pvcnn/segmentation_s3dis_benchmark.py --root "$ROOT" --model pvcnn.s3dis-area5.mit-han-lab --areas Area_5
$RUN examples/pvcnn/segmentation_s3dis_benchmark.py --root "$ROOT" --model pvcnn-c0p25.s3dis-area5.mit-han-lab --areas Area_5
$RUN examples/pvcnn/segmentation_s3dis_benchmark.py --root "$ROOT" --model pvcnn-c0p125.s3dis-area5.mit-han-lab --areas Area_5
$RUN examples/pvcnn/segmentation_s3dis_benchmark.py --root "$ROOT" --model pvcnn2.s3dis-area5.mit-han-lab --areas Area_5 --num-points 8192
$RUN examples/pvcnn/segmentation_s3dis_benchmark.py --root "$ROOT" --model pvcnn2-c0p5.s3dis-area5.mit-han-lab --areas Area_5 --num-points 8192
$RUN examples/kpconv/segmentation_s3dis_benchmark.py --root "$ROOT" --model kpfcnn-base.s3dis-area5.hugues-thomas
$RUN examples/kpconv/segmentation_s3dis_benchmark.py --root "$ROOT" --model kpfcnn-base-sm.s3dis-area5.hugues-thomas
$RUN examples/kpconv/segmentation_s3dis_benchmark.py --root "$ROOT" --model kpfcnn-base-deform.s3dis-area5.hugues-thomas
$RUN examples/kpconv/segmentation_s3dis_benchmark.py --root "$ROOT" --model kpfcnn-base-sm-deform.s3dis-area5.hugues-thomas
$RUN examples/kpconv/segmentation_s3dis_benchmark.py --root "$ROOT" --model kpfcnn.s3dis-area3.open3d
$RUN examples/kpconv/segmentation_toronto3d_benchmark.py --root "$ROOT" --model kpfcnn.toronto3d.open3d
$RUN examples/kpconv/segmentation_parislille3d_benchmark.py --root "$ROOT" --model kpfcnn-deform.parislille3d.open3d
$RUN examples/kpconv/segmentation_semantickitti_benchmark.py --root "$ROOT" --model kpfcnn.semantickitti.open3d --limit 200
$RUN examples/pointnet/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnet.s3dis-area5.xu-yan --areas Area_5
$RUN examples/pointnet2/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnet2.s3dis-area5.xu-yan --areas Area_5
$RUN examples/pointnet2/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnet2.s3dis-area1.openpoints --areas Area_1 --sw-batch-size 4
$RUN examples/pointnet2/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnet2.s3dis-area2.openpoints --areas Area_2 --sw-batch-size 1
$RUN examples/pointnet2/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnet2.s3dis-area3.openpoints --areas Area_3 --sw-batch-size 4
$RUN examples/pointnet2/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnet2.s3dis-area4.openpoints --areas Area_4 --sw-batch-size 4
$RUN examples/pointnet2/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnet2.s3dis-area5.openpoints --areas Area_5 --sw-batch-size 4
$RUN examples/pointnet2/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnet2.s3dis-area6.openpoints --areas Area_6 --sw-batch-size 4
$RUN examples/randlanet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model randlanet.semantickitti.tsung-han-wu
$RUN examples/randlanet/segmentation_fractal_benchmark.py --root "$ROOT" --model randlanet.fractal.ignf
$RUN examples/randlanet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model randlanet.semantickitti.open3d
$RUN examples/randlanet/segmentation_s3dis_benchmark.py --root "$ROOT" --model randlanet.s3dis-area3.open3d
$RUN examples/randlanet/segmentation_toronto3d_benchmark.py --root "$ROOT" --model randlanet.toronto3d.open3d
$RUN examples/randlanet/segmentation_parislille3d_benchmark.py --root "$ROOT" --model randlanet.parislille3d.open3d
$RUN examples/randlanet/segmentation_semantic3d_benchmark.py --root "$ROOT" --model randlanet.semantic3d.open3d
$RUN examples/point_transformer/segmentation_s3dis_benchmark.py --root "$ROOT" --model point-transformer.s3dis-area5.open3d
$RUN examples/spformer_unet/segmentation_scannet_benchmark.py --root "$ROOT" --model spformer-unet.scannet20.open3d
$RUN examples/minkunet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model minkunet18-w16.semantickitti.mmdet3d
$RUN examples/minkunet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model minkunet18-w20.semantickitti.mmdet3d
$RUN examples/minkunet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model minkunet18-w32.semantickitti.mmdet3d
$RUN examples/minkunet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model minkunet34-w32-torchsparse.semantickitti.mmdet3d
$RUN examples/minkunet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model minkunet34-w32-torchsparse-amp.semantickitti.mmdet3d
$RUN examples/minkunet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model minkunet34-w32-spconv.semantickitti.mmdet3d
$RUN examples/minkunet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model minkunet34-w32-spconv-amp.semantickitti.mmdet3d
$RUN examples/minkunet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model minkunet34-w32-minkowski.semantickitti.mmdet3d
$RUN examples/minkunet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model minkunet34v2-w32.semantickitti.mmdet3d
$RUN examples/minkunet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model minkunet18-w16.semantickitti.mit-han-lab
$RUN examples/minkunet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model minkunet18-w20.semantickitti.mit-han-lab
$RUN examples/minkunet/segmentation_semantickitti_benchmark.py --root "$ROOT" --model minkunet18-w32.semantickitti.mit-han-lab
$RUN examples/spvcnn/segmentation_semantickitti_benchmark.py --root "$ROOT" --model spvcnn-119gmacs.semantickitti.mit-han-lab
$RUN examples/spvcnn/segmentation_semantickitti_benchmark.py --root "$ROOT" --model spvcnn-47gmacs.semantickitti.mit-han-lab
$RUN examples/spvcnn/segmentation_semantickitti_benchmark.py --root "$ROOT" --model spvcnn-30gmacs.semantickitti.mit-han-lab
$RUN examples/cylinder3d/segmentation_semantickitti_benchmark.py --root "$ROOT" --model cylinder3d.semantickitti.mmdet3d
$RUN examples/cylinder3d/segmentation_semantickitti_benchmark.py --root "$ROOT" --model cylinder3d-laser-polar-mix.semantickitti.mmdet3d
$RUN examples/cylinder3d/segmentation_semantickitti_benchmark.py --root "$ROOT" --model cylinder3d.semantickitti.xinge-zhu
$RUN examples/octformer/segmentation_scannet_benchmark.py --root "$ROOT" --model octformer-base.scannet20.octree-nn
$RUN examples/octformer/segmentation_scannet200_benchmark.py --root "$ROOT" --model octformer-base.scannet200.octree-nn
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-sm.s3dis-area1.openpoints --areas Area_1 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-sm.s3dis-area2.openpoints --areas Area_2 --sw-batch-size 1
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-sm.s3dis-area3.openpoints --areas Area_3 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-sm.s3dis-area4.openpoints --areas Area_4 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-sm.s3dis-area5.openpoints --areas Area_5 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-sm.s3dis-area6.openpoints --areas Area_6 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-base.s3dis-area1.openpoints --areas Area_1 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-base.s3dis-area2.openpoints --areas Area_2 --sw-batch-size 1
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-base.s3dis-area3.openpoints --areas Area_3 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-base.s3dis-area4.openpoints --areas Area_4 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-base.s3dis-area5.openpoints --areas Area_5 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-base.s3dis-area6.openpoints --areas Area_6 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-lg.s3dis-area1.openpoints --areas Area_1 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-lg.s3dis-area2.openpoints --areas Area_2 --sw-batch-size 1
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-lg.s3dis-area3.openpoints --areas Area_3 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-lg.s3dis-area4.openpoints --areas Area_4 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-lg.s3dis-area5.openpoints --areas Area_5 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-lg.s3dis-area6.openpoints --areas Area_6 --sw-batch-size 8
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-xl.s3dis-area1.openpoints --areas Area_1 --sw-batch-size 2
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-xl.s3dis-area2.openpoints --areas Area_2 --sw-batch-size 1
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-xl.s3dis-area3.openpoints --areas Area_3 --sw-batch-size 2
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-xl.s3dis-area4.openpoints --areas Area_4 --sw-batch-size 2
$RUN examples/pointnext/segmentation_s3dis_benchmark.py --root "$ROOT" --model pointnext-xl.s3dis-area5.openpoints --areas Area_5 --sw-batch-size 2
$RUN examples/volt/segmentation_nuscenes_benchmark.py --root "$ROOT" --model volt-s.nuscenes.kadir-yilmaz --simple
$RUN examples/volt/segmentation_semantickitti_benchmark.py --root "$ROOT" --model volt-s.semantickitti.kadir-yilmaz --simple

# Segmentation with TTA (ScanNet, S3DIS)
$RUN examples/spunet/segmentation_scannet_benchmark.py --root "$ROOT" --model spunet-v1m1.scannet20.pointcept --sw-batch-size 8
$RUN examples/point_transformer_v3/segmentation_scannet_benchmark.py --root "$ROOT" --model ptv3-base.scannet20.pointcept --sw-batch-size 8
$RUN examples/point_transformer_v3/segmentation_scannet_benchmark.py --root "$ROOT" --model ptv3-ppt.scannet20.pointcept --sw-batch-size 4
$RUN examples/point_transformer_v3/segmentation_scannet_benchmark.py --root "$ROOT" --model ptv3-ppt.scannet20.labelmaker --sw-batch-size 4
$RUN examples/point_transformer_v3/segmentation_scannet200_benchmark.py --root "$ROOT" --model ptv3-base.scannet200.pointcept --sw-batch-size 8
$RUN examples/point_transformer_v3/segmentation_scannet200_benchmark.py --root "$ROOT" --model ptv3-ppt.scannet200.labelmaker --sw-batch-size 4
$RUN examples/point_transformer_v3/segmentation_s3dis_benchmark.py --root "$ROOT" --model ptv3-base.s3dis-area5.pointcept --sw-batch-size 1
$RUN examples/point_transformer_v3/segmentation_s3dis_benchmark.py --root "$ROOT" --model ptv3-ppt.s3dis-area5.pointcept --sw-batch-size 1
$RUN examples/point_transformer_v3/segmentation_nuscenes_benchmark.py --root "$ROOT" --model ptv3-base.nuscenes.pointcept --sw-batch-size 8
$RUN examples/cylinder3d/segmentation_nuscenes_benchmark.py --root "$ROOT" --model cylinder3d-0p5x.nuscenes.yuenan-hou
$RUN examples/litept/segmentation_scannet_benchmark.py --root "$ROOT" --model litept-small.scannet20.prs-eth --sw-batch-size 8
$RUN examples/litept/segmentation_nuscenes_benchmark.py --root "$ROOT" --model litept-small.nuscenes.prs-eth --sw-batch-size 8
$RUN examples/litept/segmentation_nuscenes_benchmark.py --root "$ROOT" --model litept-large.nuscenes.prs-eth --simple
$RUN examples/sonata/segmentation_scannet_benchmark.py --root "$ROOT" --model sonata-base-lp.scannet20.fair --sw-batch-size 4
$RUN examples/point_transformer_v3/segmentation_dales_benchmark.py --root "$ROOT" --model ptv3.dales.jayakumar-pujar --sw-batch-size 2
$RUN examples/point_transformer_v3/segmentation_gridnethd_benchmark.py --root "$ROOT" --model ptv3.gridnet-hd.heig-vd-geo --sw-batch-size 1
$RUN examples/concerto/segmentation_scannet_benchmark.py --root "$ROOT" --model concerto-large-lp.scannet20.pointcept --sw-batch-size 2
$RUN examples/utonia/segmentation_scannet_benchmark.py --root "$ROOT" --model utonia-base-lp.scannet20.pointcept --sw-batch-size 2
$RUN examples/volt/segmentation_scannet_benchmark.py --root "$ROOT" --model volt-s.scannet20.kadir-yilmaz --sw-batch-size 4
$RUN examples/volt/segmentation_scannet_benchmark.py --root "$ROOT" --model volt-s.scannet200.kadir-yilmaz --sw-batch-size 4
$RUN examples/volt/segmentation_scannet_benchmark.py --root "$ROOT" --model volt-s-joint.scannet20.kadir-yilmaz --sw-batch-size 4
$RUN examples/volt/segmentation_scannet_benchmark.py --root "$ROOT" --model volt-s-joint.scannet200.kadir-yilmaz --sw-batch-size 4
$RUN examples/volt/segmentation_scannet_benchmark.py --root "$ROOT" --model volt-b-joint.scannet20.kadir-yilmaz --sw-batch-size 2
$RUN examples/volt/segmentation_scannet_benchmark.py --root "$ROOT" --model volt-b-joint.scannet200.kadir-yilmaz --sw-batch-size 2

# Open-vocabulary segmentation (ScanNet, nuScenes, zero-shot)
$RUN examples/openscene/open_vocabulary_segmentation_scannet_benchmark.py --root "$ROOT" --model openscene-openseg.scannet20.songyou-peng
$RUN examples/openscene/open_vocabulary_segmentation_scannet_benchmark.py --root "$ROOT" --model openscene-lseg.scannet20.songyou-peng
$RUN examples/openscene/open_vocabulary_segmentation_nuscenes_benchmark.py --root "$ROOT" --model openscene-openseg.nuscenes.songyou-peng
$RUN examples/regionplc/open_vocabulary_segmentation_scannet_benchmark.py --root "$ROOT" --model regionplc-sparseunet16.scannet20.cvmi-lab
$RUN examples/regionplc/open_vocabulary_segmentation_scannet_benchmark.py --root "$ROOT" --model regionplc-sparseunet32.scannet20.cvmi-lab
$RUN examples/regionplc/open_vocabulary_segmentation_scannet_benchmark.py --root "$ROOT" --model regionplc-sparseunet16-openscene.scannet20.cvmi-lab
$RUN examples/regionplc/open_vocabulary_segmentation_scannet_benchmark.py --root "$ROOT" --model regionplc-sparseunet32-openscene.scannet20.cvmi-lab
$RUN examples/find3d/open_vocabulary_segmentation_objaverse_benchmark.py --root "$ROOT" --model find3d.objaverse.ziqi-ma
$RUN examples/find3d/open_vocabulary_segmentation_objaverse_benchmark.py --root "$ROOT" --model find3d.objaverse.ziqi-ma --subset shapenetpart

# Registration (3DMatch, 3DLoMatch)
$RUN examples/geotransformer/registration_3dmatch_benchmark.py --root "$ROOT" --model geotransformer.3dmatch.zheng-qin --benchmark 3DMatch
$RUN examples/geotransformer/registration_3dmatch_benchmark.py --root "$ROOT" --model geotransformer.3dmatch.zheng-qin --benchmark 3DLoMatch
$RUN examples/predator/registration_3dmatch_benchmark.py --root "$ROOT" --model predator.3dmatch.prs-eth --benchmark 3DMatch
$RUN examples/predator/registration_3dmatch_benchmark.py --root "$ROOT" --model predator.3dmatch.prs-eth --benchmark 3DLoMatch
$RUN examples/regtr/registration_3dmatch_benchmark.py --root "$ROOT" --model regtr.3dmatch.zi-jian-yew --benchmark 3DMatch
$RUN examples/regtr/registration_3dmatch_benchmark.py --root "$ROOT" --model regtr.3dmatch.zi-jian-yew --benchmark 3DLoMatch

# Registration (KITTI odometry)
$RUN examples/geotransformer/registration_kitti_benchmark.py --root "$ROOT" --model geotransformer.kitti.zheng-qin
$RUN examples/predator/registration_kitti_benchmark.py --root "$ROOT" --model predator.kitti.prs-eth

# Registration (ModelNet40 pairs)
$RUN examples/geotransformer/registration_modelnet40_benchmark.py --root "$ROOT" --model geotransformer.modelnet40.zheng-qin
$RUN examples/predator/registration_modelnet40_benchmark.py --root "$ROOT" --model predator.modelnet40.prs-eth --benchmark ModelNet
$RUN examples/predator/registration_modelnet40_benchmark.py --root "$ROOT" --model predator.modelnet40.prs-eth --benchmark ModelLoNet
$RUN examples/regtr/registration_modelnet40_benchmark.py --root "$ROOT" --model regtr.modelnet40.zi-jian-yew --benchmark ModelNet
$RUN examples/regtr/registration_modelnet40_benchmark.py --root "$ROOT" --model regtr.modelnet40.zi-jian-yew --benchmark ModelLoNet
