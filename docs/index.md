---
title: PyTorch PointCloud
---

<section class="tp-hero" markdown>
  <h1 class="tp-visually-hidden">PyTorch PointCloud</h1>
  <a class="tp-hero__banner" href="https://github.com/arthurdjn/pytorch-pointcloud"><img src="assets/pytorch-pointcloud.png" alt="PyTorch PointCloud" width="1080" height="223"></a>
  <p class="tp-hero__lead" markdown="span">
    <strong>Deep learning on point clouds, with PyTorch.</strong>
    Models, pretrained weights, datasets, transforms and inferers, in the style of
    :github: [timm](https://github.com/huggingface/pytorch-image-models) and
    :pyg: [PyG](https://pytorch-geometric.readthedocs.io/).
  </p>
  <p class="tp-hero__actions">
    <a class="tp-button tp-button--primary" href="get-started/">Get started</a>
    <a class="tp-button" href="models/overview/">Browse the models</a>
    <code class="tp-hero__install">pip install torch-pointcloud</code>
  </p>
</section>

<div class="tp-panels">

<figure class="tp-panel">
<img class="tp-panel__image tp-panel__image--light" src="assets/brand/figures/classification-light.webp" alt="Classification" width="1200" height="1200">
<img class="tp-panel__image tp-panel__image--dark" src="assets/brand/figures/classification-dark.webp" alt="Classification" width="1200" height="1200">
<figcaption><strong>Classification</strong><code>pointnet2-ssg.modelnet40.xu-yan</code></figcaption>
</figure>

<figure class="tp-panel">
<img class="tp-panel__image tp-panel__image--light" src="assets/brand/figures/part-segmentation-light.webp" alt="Part segmentation" width="1200" height="1200">
<img class="tp-panel__image tp-panel__image--dark" src="assets/brand/figures/part-segmentation-dark.webp" alt="Part segmentation" width="1200" height="1200">
<figcaption><strong>Part segmentation</strong><code>pointnext-sm.shapenetpart.openpoints</code></figcaption>
</figure>

<figure class="tp-panel">
<img class="tp-panel__image tp-panel__image--light" src="assets/brand/figures/indoor-light.webp" alt="Indoor segmentation + detection" width="1200" height="1200">
<img class="tp-panel__image tp-panel__image--dark" src="assets/brand/figures/indoor-dark.webp" alt="Indoor segmentation + detection" width="1200" height="1200">
<figcaption><strong>Indoor segmentation + detection</strong><code>ptv3-base.scannet20.pointcept</code><code>3detr-m.scannet.fair</code></figcaption>
</figure>

<figure class="tp-panel">
<img class="tp-panel__image tp-panel__image--light" src="assets/brand/figures/similarity-light.webp" alt="Feature similarity" width="1200" height="1200">
<img class="tp-panel__image tp-panel__image--dark" src="assets/brand/figures/similarity-dark.webp" alt="Feature similarity" width="1200" height="1200">
<figcaption><strong>Feature similarity</strong><code>sonata-base.pretrain.fair</code></figcaption>
</figure>

<figure class="tp-panel">
<img class="tp-panel__image tp-panel__image--light" src="assets/brand/figures/lidar-light.webp" alt="LiDAR segmentation + detection" width="1200" height="1200">
<img class="tp-panel__image tp-panel__image--dark" src="assets/brand/figures/lidar-dark.webp" alt="LiDAR segmentation + detection" width="1200" height="1200">
<figcaption><strong>LiDAR segmentation + detection</strong><code>spvcnn-119gmacs.semantickitti.mit-han-lab</code><code>voxelnext.nuscenes.openpcdet</code></figcaption>
</figure>

<figure class="tp-panel">
<img class="tp-panel__image tp-panel__image--light" src="assets/brand/figures/survey-light.webp" alt="Large-scale features, 30M points" width="1200" height="1200">
<img class="tp-panel__image tp-panel__image--dark" src="assets/brand/figures/survey-dark.webp" alt="Large-scale features, 30M points" width="1200" height="1200">
<figcaption><strong>Large-scale features, 30M points</strong><code>sonata-base.pretrain.fair</code></figcaption>
</figure>

</div>

<div class="tp-section" markdown>

## In a few lines

Every checkpoint is one `create_model` call away, and ships its transform and metrics:

```{.python notest}
import torch_pointcloud as tp

model, info = tp.create_model(
    "ptv3-base.scannet20.pointcept",
    task="semantic-segmentation",
    pretrained=True,
    return_info=True,
)
info["transform"]  # the benchmark protocol of that checkpoint on its dataset, or None (see its example)
info["weights"]["metrics"]  # {"mIoU": 77.42, "OA": 92.00}

tp.list_models(task="detection", pretrained=True)  # all detection checkpoints
```

To run the transform on your own data, wrap it in
`tp.transforms.Compose([info["transform"]], allow_missing_keys=True)`, which skips the optional keys your cloud lacks;
drop the steps that need a key it lacks (labels, faces, masks).

## Why torch-pointcloud?

`torch-pointcloud` is a library of pretrained models that makes common layers and backbones easy to reuse. It does
not replace research-first codebases such as :github: [Pointcept](https://github.com/Pointcept/Pointcept), :github: [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) and
:github: [MMDetection3D](https://github.com/open-mmlab/mmdetection3d); it complements them with a common interface that makes benchmarking and
interoperability across architectures easier.

## What's inside

<div class="grid cards" markdown>

-   :material-rocket-launch: __[Get Started](get-started.md)__

    Install, run a first model, and learn the data format.

-   :material-cube-outline: __[Models](models/overview.md)__

    PointNet, PointNet++, RandLA-Net, KPConv, PointNeXt, OctFormer, Point Transformer, SPVCNN, and more.

-   :material-database: __[Datasets](datasets/overview.md)__

    ModelNet, ScanNet, S3DIS, ShapeNetPart, ScanObjectNN, SemanticKITTI, Semantic3D, and more.

-   :material-tune: __[Transforms](transforms/overview.md)__

    Composable, non-mutating dict transforms inspired by :monai: [MONAI](https://docs.monai.io/).

-   :material-layers-triple: __[Inferers](inferers/overview.md)__

    Sliding windows, voxel partitions, potential spheres and test-time augmentation for scenes of any size.

-   :material-school: __[Tutorials](examples/index.md)__

    Ready-to-use notebooks, from a first classification to survey-scale inference.

-   :material-book-open-page-variant: __[API Reference](api/index.md)__

    Auto-generated reference for every public class and function.

-   :material-information-outline: __[About](about.md)__

    Why the library exists, how to cite it, and the changelog.

</div>

## License

Apache 2.0, see [`LICENSE`](https://github.com/arthurdjn/pytorch-pointcloud/blob/main/LICENSE). Pretrained weights keep the
license of their source, see [`THIRD_PARTY_NOTICES.md`](https://github.com/arthurdjn/pytorch-pointcloud/blob/main/THIRD_PARTY_NOTICES.md).

</div>
