# Changelog

All notable changes to this project are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

- Added the `open-vocabulary-segmentation` task, its `OpenVocabularySegmentationModel` base class (prompts by default, fixed classes with `num_classes`) and the `text_model`, `text_revision` and `prompt_template` fields of `WeightsDict`.
- Added `OpenSceneOpenVocabularySegmentation` (Apache-2.0) with the `openscene-openseg.scannet20.songyou-peng`, `openscene-lseg.scannet20.songyou-peng` and `openscene-openseg.nuscenes.songyou-peng` pretrained weights, and their ScanNet and nuScenes benchmarks.
- Added the `down_channels` option of `SparseUNetEncoder`.
- Fixed wrong neighbors and crashes of `ops.cluster` with torch-geometric 2.8 for positions or a `batch` that are columns of a table (PV-RCNN, Voxel R-CNN), an int32 `batch`, empty clouds, and last samples without a query or a source.
- Changed the searches of `ops.cluster` to raise a `ValueError` for a `batch` that does not hold one index per point.
- Fixed `ops.cluster.radius(sort=True)` and `region_grow` on the CPU: they drop the points at exactly the radius, as on CUDA, no longer build the distance matrix, and need `pyg-lib` like the other searches.
- Added `Find3DOpenVocabularySegmentation` (MIT) with the `find3d.objaverse.ziqi-ma` pretrained weights, and its Objaverse part segmentation benchmark.
- Added `RegionPLCOpenVocabularySegmentation` (Apache-2.0) with four annotation-free ScanNet checkpoints, `regionplc-sparseunet{16,32}[-openscene].scannet20.cvmi-lab`, and their benchmark.
- Added the `ObjaverseGeneral` dataset and `utils.io.load_pcd`.
- Added `TorchSparseConvConfig`, settings for a `torchsparse` convolution that can be copied and pickled with the model.
- Fixed SPVCNN on large LiDAR batches, negative coordinates and clouds of a few voxels, where it lost voxels or crashed; the `kmap_mode` of `torchsparse` no longer has to be set.
- Fixed `TorchSparseResidualBlock(drop_path=...)` dropping the skip connection instead of the residual branch.
- Changed the strided `TorchSparseConvBlock` and `TorchSparseResidualBlock` to center their kernel and return one voxel per occupied cell of the coarser grid; `TorchSparseResidualBlock(stride=2)` no longer fails.
- Renamed the segmentation inferers to `*SegmentationInferer` (`SlidingWindowInferer` to `SlidingWindowSegmentationInferer`, ...) and their functions to `*_segmentation_inference`; the former names still work with a `FutureWarning` and will be removed in a future release.
- Added `TTADetectionInferer` and `utils.data.decollate`; `LitDetectionModel` runs its `inferer` on test batches.
- Fixed the gradients of `SerializedAttention` and `PackedAttention` with flash attention and no loss scale: they attend in bfloat16 for bfloat16 features, and for float32 features when gradients are recorded.
- Fixed `SerializedAttention`, `SerializedAttentionRoPE` and `SerializedAttentionRPE` without flash attention counting some points several times in a cloud smaller than the patch.
- Fixed `ops.serialization.serialize` and `serialize_pos` mixing the samples of an `int32` batch index.
- Changed `PointTransformerV3Encoder` and `PointTransformerV3Decoder` to raise a `ValueError` for an unknown `pooling` or `stem_type`.
- Added the `instance-segmentation` task with SPFormer (`spformer.scannet.jiahao-sun`), its loss and its ScanNet benchmark and train scripts.
- Added `ops.superpoint`, the dice and mask score losses, `mask_matching_cost`, the `MaskedQueryDecoderLayer` layer and the `RandomLinearJitter` transform.
- Added `ops.math.stable_scatter`, a `scatter` that reduces half-precision values in float32; the pooling and voxelization of large groups use it and are no longer wrong under autocast.
- Fixed `KNNWindowSegmentationInferer` never finishing or missing the nearest points at large coordinates and failing on float64 positions, and `gaussian_kernel_density` far from the origin or under autocast; the RandLA-Net scores are measured again.
- Fixed SpUNet, SphereFormer, OpenScene, Part-A2, FCAF3D, TR3D, LION, Voxel Mamba, DGCNN, `PointRCNNLoss` and `VoxelNeXtHeadLoss` failing under autocast, and `TransFusionHead`, `TTASegmentationInferer` and `PotentialSphereSegmentationInferer` rounding in half precision.
- Fixed the gradients of `safe_divide` at a zero denominator, `sigmoid_focal_loss` at a zero logit and `TR3DDetection` in half precision, the voxel key overflow of `DynamicMeanVFE`, and `build_octree` on a CUDA input.
- Changed `instance_matches` to take a model's `decode` output (sparse masks, optional `ignore_mask`) and a `batch` to score a packed batch, and to count the points without an instance as void; the dense-mask call, by position, is deprecated and will be removed in a future release.
- Added a `sigma` option to `RandomColorShift` for normal per-channel offsets.
- Fixed `LitDetectionModel` multiplying the scores of the anchor heads twice: their `decode` returns the per-class scores as `class_scores` instead of `class_probs`, which holds the class probabilities to multiply with the objectness in every detector.
- Fixed the detection losses: a box label outside the classes raises a `ValueError`, `CenterHeadLoss`, `VoxelNeXtHeadLoss` and `TransFusionHeadLoss` give no target to a box centered outside the range, a NaN or missing velocity adds nothing, and `dir_limit_offset` of `AnchorHeadLoss`, which has no effect, is deprecated.
- Fixed the start values of LION's state-space layers: the decay rates and step sizes of Mamba, with no weight decay on the rates in the training example.
- Changed `LIONDetection` and `VoxelMambaDetection` to decode any number of classes: the exponent of the IoU rescoring is an `iou_rectifier` argument of the model, and `decode(iou_rectifier=None)` uses it (pass `0` for the scores without rescoring). `voxel-mamba.waymo` holds the exponents of the three Waymo classes, so pass yours to decode other classes. The registered LION and TransFusion build with fewer than ten classes: `TransFusionHead` ignores the `local_max_classes` it does not have. Voxel Mamba rejects a grid larger than its Hilbert curves, and `MultiGroupAnchorHead` class groups out of order.
- Changed the `select_inputs` error for a missing `batch_<key>` input to name the `cat_keys` to collate with.
- Fixed the docs on the detector inputs, the models that need `spconv` or a CUDA device, the ignore index of the checkpoints and the keys and terms of use of the datasets.
- Fixed the registered transforms of `centerpoint-pillar02.nuscenes.mmdet3d`, `pointpillars-multihead.nuscenes.openpcdet` and `second-multihead.nuscenes.openpcdet`: they shuffle the points before voxelizing instead of feeding the sweeps in time order (NDS 58.85 to 59.82, 57.07 to 58.26 and 61.90 to 62.32).
- Fixed the reference scores of `centerpoint-voxel0075.nuscenes.mmdet3d` (56.54 mAP) and `centerpoint-pillar02.nuscenes.mmdet3d` (48.70 mAP) in the model tables.
- Added ForAINet with the `forainet.for-instance.prs-eth` and `segment-any-tree.for-instance.nibio` checkpoints, the `FORinstance` dataset and their benchmark.
- Added `CylinderInstanceSegmentationInferer`, `ops.cluster.region_grow`, `ops.cluster.mean_shift` and `ops.mask`.
- Added the instance precision, recall, F1 and coverage metrics.
- Added SGIFormer (`SGIFormerInstanceSegmentation`) with the authors' ScanNet and ScanNet200 checkpoints `sgiformer-small.scannet.lei-yao`, `sgiformer-large.scannet.lei-yao` and `sgiformer-small.scannet200.lei-yao`, loaded from their Hugging Face repository, and its ScanNet / ScanNet200 benchmark script.
- Added SoftGroup (`SoftGroupInstanceSegmentation`) with the authors' ScanNet checkpoint `softgroup.scannet.thang-vu` and its ScanNet benchmark script.
- Added `ops.mask.matrix_nms` and the `Rotate` transform, and a stemless `SPFormerUNetEncoder(stem_kernel_size=None)`.
- Moved `PositionEmbeddingFourier` from `models.threedetr` to `layers`; the former class still works with a `FutureWarning` and will be removed in a future release.
- Fixed the registered Point Transformer V3, Sonata, Concerto, Utonia and LitePT models failing without `ocnn` installed.
- Fixed `pointmlp-base.modelnet40.xu-ma` and `pointmlp-elite.modelnet40.xu-ma` running the per-sample standard deviation: they use one over the whole batch, as trained (OA 93.88 to 94.17 and 92.79 to 93.31). The PointMLP ModelNet40 training script keeps the per-sample one.
- Fixed the PointMLP ScanObjectNN training script using one standard deviation over the whole batch: it uses one per shape, as the authors' later code does.
- Fixed the PointNet++ ModelNet40 benchmark scoring `pointnet2.modelnet40.openpoints` on the resampled shapes instead of the HDF5 ones it was trained on (OA 91.90 to 92.87).
- Fixed the registered transforms of the PointMLP ModelNet40 checkpoints, `pointnext-sm-c64.modelnet40.openpoints` and `pointnet2.modelnet40.openpoints` to the protocol of their scores: the first 1024 points, not rescaled. Shuffle a cloud stored in scan order first.
- Changed the z-order curves of `ops.serialization` to accept a depth up to 21, as the Hilbert curves do.
- Added the PTv3 PPT and LabelMaker checkpoints for ScanNet, ScanNet200 and S3DIS.
- Added `--simple`, a single-pass mode, to the PTv3 ScanNet, ScanNet200 and S3DIS benchmarks.
- Changed the install commands of the docs to take `pyg-lib` from the PyG index only (`--no-index`).
- Changed the `lightning` extra to require `lightning>=2.6.6,<3.0`.
- Added the `registration` task, its data keys and the registration metrics.
- Added GeoTransformer with the authors' 3DMatch, KITTI and ModelNet40 weights, its loss, and its benchmark and training scripts; the ModelNet40 scores of the registration models are measured on random pairs.
- Added the `ThreeDMatch` and `KITTIOdometry` datasets.
- Fixed `OctreeConvBlock`, `OctreeDeconvBlock` and OctFormer turning off the `triton` kernel of every `ocnn` convolution built after them; `OctreeConvBlock(method="triton")` now runs that kernel, which does not accept CPU tensors, instead of `block_gemm`.
- Changed the SPVCNN helpers of `models.spvcnn` to the `PointTensor` of `torchsparse` instead of a class of their own, which had a `stride` argument and the methods of `SparseTensor`.
- Removed the unused `down_scales` attribute of `LIONBlock` and `num_stage` attribute of `VoxelMambaBackbone`.
- Added `ops.registration`, `ops.cluster.radius_knn`, `ops.cluster.grid_cluster`, `rotation_matrix_to_quaternion`, `load_pickle`, the packed `GroupNorm`, `LogOptimalTransport`, `WeightedCircleLoss`, `assignment_negative_log_likelihood` and the `RandomPairRotate` transform.
- Added broadcasting of batched transforms over batched point sets to `transform_points`.
- Added `RandomJitter(distribution="uniform")`, which draws the noise uniformly in `[-sigma, sigma]`.
- Added `normalize_by_positive_neighbors` to `KPConv`, `KPConvBlock` and `KPResidualBlock`, and `max_num_neighbors` to `KPResidualBlock`.
- Added a `prefix` argument to `extract_zip`, limiting the extracted members.
- Changed `KPConvBlock` and `KPResidualBlock` to pass the batch index to the normalizations that take one.
- Renamed the `points` argument of `transform_points`, `minimal_enclosing_ball` and `rescale` to `pos`; the former keyword still works with a `FutureWarning` and will be removed in a future release.
- Added Predator (`PredatorRegistration`) with the authors' 3DMatch, KITTI and ModelNet40 weights, and RegTR (`RegTRRegistration`) with their 3DMatch and ModelNet40 weights, and their benchmark scripts.
- Added `ops.registration.ransac_registration`.
- Added the `RandomPlaneCrop` transform, `dst_transform_key` to `RandomRotate` and `RandomTranslate`, and `classes` to `ModelNet40Hdf5`.
- Added the `TransformerCrossEncoderLayer` layer.
- Fixed `create_norm("instance_norm")` losing its statistics over many points in half precision.
- Fixed `ops.serialization.serialize` returning wrong codes for a `depth` too small for `pos_grid`: it raises a `ValueError`.
- Fixed `Voxelize`, `voxelize` and `ops.voxelization.sparse_voxelize(origin="min")` giving distinct voxels the same coordinates on CUDA, and putting points on a cell edge in another voxel than on CPU.
- Fixed the voxels of `Voxelize` and `voxelize` on integer positions with a fractional `size`, and with `origin="grid"` on positions whose minimum lies on a cell boundary.
- Fixed the type hints of `sparse_voxelize(return_inverse=True)` called without `reduce`.
- Fixed `rescale(method="bbox")` on batched positions of shape `(..., N, C)`.
- Added a note to the installation page: the CPU-only `spconv` wheel needs `torch.set_num_threads(1)`.

## 0.0.23 (2026-12-22)

- Fixed a fresh install failing at import with torch 2.16, which `torch-geometric` 2.8.1 does not support: the requirement is `torch<2.16`.
- Fixed `create_model` skipping the checkpoint keys whose shape differs from the model without a message: it warns with each key and both shapes when no hparam was overridden. The same keys load; an override (`in_channels=C`, `num_classes=K`) is expected to change shapes and stays quiet, except for a key stored in another layout (as many elements, another shape).
- Fixed `Compose(allow_missing_keys=...)` changing the transforms it is given: it runs copies of them, and `model_info` and `create_model(return_info=True)` return a copy of the registered transform.
- Fixed `allow_missing_keys=True` still raising on an absent optional key: the feature and attribute keys of `PasteBoxes`, the `ignore_fields` keys of `RelabelBoxes` and the `feature_key` of `HardVoxelize` and `DynamicVoxelize`.
- Added `BuildOctree(allow_missing_keys=...)`.
- Changed `RandomRotate(vector_keys=...)`, `EstimateNormals(batch_key=...)` and the `box_key` of `RandomRotate`, `RandomScale`, `RandomFlip` and `RandomTranslate` to raise a `KeyError` on an absent key unless `allow_missing_keys=True`.
- Changed the README and the docs to describe a registered transform as the benchmark protocol of its checkpoint.
- Fixed the PointNet, PointNet++, PVCNN, KPConv and RandLA-Net training scripts validating on new random points, blocks and spheres at every epoch.
- Fixed `download_url` keeping a download cut before its announced `Content-Length` as a complete file: it raises `ContentTooShortError` and writes nothing.
- Fixed `create_model(pretrained=True)` failing on an unreadable cached weight file without naming it: the error names the file to delete.
- Fixed `KPConv` and `create_kernel_points` failing when the cache directory is read-only: they warn and optimize the kernel points again.
- Changed `KITTI` to take a required `split` in place of `train`: `"train"` or `"val"` loads the frames of `ImageSets/<split>.txt` and raises when the file is missing, and `"test"` reads the `testing` directory. The `split_file` argument is removed.
- Fixed the KITTI benchmark and training scripts falling back to every frame of `training` when an `ImageSets` split file is missing: they raise.
- Fixed `ScanNet200` serving wrong labels from a cache in which a scene failed to process, and every dataset serving the previous cache after an interrupted or failed `force_process=True`: the cache stamp is marked incomplete while the cache is built and after a partial build, and an incomplete cache is rebuilt instead of served.
- Fixed `ScanNet(download=True)` on a partial raw tree: it resumes an interrupted download, adds the scans of another split and fetches missing split lists, and a complete split still makes no request.
- Changed the ScanNet errors to name the missing raw path or split list and to point at `download=True` when scans are missing, and documented the `raw/` layout in the ScanNet docstrings.
- Changed `ModelNet10`, `ModelNet40`, `ModelNetNormalResampled` and `NuScenes` to raise on an unknown class name, and `NuScenes` on `max_sweeps` below 1.
- Added `datasets.utils.is_cache_incomplete` and `write_cache_meta(complete=...)`.
- Added `utils.conversion.ensure_options`, which checks that every value of a sequence is one of the given options.
- Changed the deprecation warnings and their docstrings to say that a deprecated name or argument will be removed in a future release, without naming that release.
- Changed the docs build to fail on a macro error or an undefined variable, and the API navigation check to also flag pages without a module.
- Fixed example scripts feeding inputs their benchmark protocol does not: the KPConv S3DIS height above the room floor, the PointMLP ScanObjectNN validation batches (shuffled once), the OctFormer ModelNet40 normalization and ScanNet learning-rate groups, the PVCNN++ S3DIS points per block and the Utonia ScanNet coordinate scale.
- Fixed the stored test outputs of the MinkUNet SemanticKITTI and DGCNN S3DIS checkpoints, which no longer matched their registered transforms on the GPU.

## 0.0.22 (2026-11-18)

- Fixed the Hub Sync check failing with `429 Too Many Requests`: a request over the Hub API quota waits for the quota window and is sent again.
- Changed the registered metrics to the values measured on a rerun of the benchmarks.
- Changed the training scripts to keep `best.pt` on the validation score.
- Added the top-level `model_info`.
- Fixed the inputs of registered checkpoints: `pointnet2-msg.modelnet40.xu-yan` reads its normals and the DGCNN S3DIS and ScanNet entries read `norm_pos`.
- Changed `PointMLPDecoder` and `PointNet2Segmentation(fp_k=None)` to interpolate from `spatial_dim` neighbors on every level, and the ModelNet40 1k transforms of Point-MAE, ReCon, ACT and PCP-MAE to rescale before sampling.
- Added the `mask` output of `PointBERTPretraining`.
- Fixed the PointNeXt S3DIS heads to follow `S3DIS_CLASSES` (no `Relabel`).
- Changed the weightless `pointnext-{sm,base,lg,xl}` segmentation configs to the released architectures, and `PointMambaClassification(dropout=...)` to a token dropout after every block (default 0.0).
- Fixed the nuScenes evaluation (lidar and radar point filter, ranges from the ego origin, speed threshold 0.2). nuScenes caches must be rebuilt with `force_process=True`.
- Fixed the 3DETR rotated GIoU heading, VoteNet `reset_classifier`, `boxes_iou3d` on small boxes and the tie order of `nms3d`.
- Added `nms3d(cap_per_label=...)`.
- Changed `FCAF3DDetection` to take its stem norm options only from `stem_norm_kwargs`.
- Fixed `RenameItems` swaps, transforms on integer inputs, seeded transforms on CUDA inputs, and the RandLA-Net and MinkUNet SemanticKITTI transforms (authors' label map and voxel rounding).
- Added `SlidingWindowInferer(shift_last_block=...)`, `Quantize(rounding=...)` and `utils.random.generator_device`.
- Changed `Translate` to follow the dtype of `offset`: a floating point offset promotes integer data.
- Fixed concurrent dataset downloads and cache writes, data loader workers sharing seeds, and `model_info` aliasing the registry.
- Added `DataKeys.NUM_RADAR_POINTS` and `DataKeys.EGO_POS`.
- Fixed grid pooling on int32 grids, batch-dependent `VoxelGridPool` cells, serialized pooling merging samples, `majority_label` on small label types, the speed of `fps(num_nodes=...)`, and KPConv and Point Transformer V2 on unsorted batches.
- Added `ops.cluster.radius_graph`, `ops.serialization.serialization_depth` and `utils.conversion.check_non_negative_grid`.
- Fixed the test of the registered weight URLs, whose requests the Hub counted as downloads: it reads the Hub API, needs `--run-hub` and runs in one CI job.
- Added Group-Free 3D (`GroupFree3DDetection`, `GroupFree3DLoss`) with the authors' ScanNet and SUN RGB-D checkpoints and the MMDetection3D ScanNet ones, and its benchmark and training scripts.
- Added `InstanceToBox(dst_box_index_key=...)`, which writes each point's box row to `DataKeys.BOX_INDEX`.

## 0.0.21 (2026-11-11)

- Changed the CI so a commit on `main` keeps its Tests, Code Quality and Hub Sync runs when a newer commit lands, and an in-progress Docs deploy is no longer cancelled; pull requests still cancel their superseded runs.
- Added Voxel R-CNN (`VoxelRCNNDetection`) with the KITTI checkpoint `voxel-rcnn.kitti-car.openpcdet`, and its benchmark and training scripts.
- Added the `PointNet2DecomposedQuerySetAbstraction` layer, `RoIHeadLoss`, `roi_box_loss`, `roi_head_loss`, `ops.roi.encode_roi_residuals`, `ops.roi.roi_frame_boxes`, `ops.roi.roi_grid_points`, `ops.roi.sample_rois` and `VoxelBackbone8x(return_intermediates=True)`.
- Moved `roi_aware_pool3d` and `decode_roi_residuals` from `ops.box3d`, and `roi_grid_points` from `models.pv_rcnn`, to `ops.roi`; the former locations still work, with a `FutureWarning`.
- Added `datasets.kitti.kitti_difficulty`.
- Added MinkUNet (`MinkUNetSegmentation`) with the SemanticKITTI checkpoints of MMDetection3D and SPVNAS, and its benchmark and training scripts.
- Added `ops.voxelization.lookup_coordinates`, `ops.voxelization.trilinear_sparse_devoxelize`, the `SparseBasicStage` layer, and `return_intermediates` to `SparseUNetDecoder`.
- Added Cylinder3D (`Cylinder3DSegmentation`) with SemanticKITTI and nuScenes checkpoints and their scripts.
- Added `DynamicMaxVFE`, `majority_label`, `cartesian_to_cylindrical` and `RandomTranslate(distribution="normal")`.
- Added FCAF3D (`FCAF3DDetection`) and TR3D (`TR3DDetection`) with their ScanNet, SUN RGB-D and S3DIS Area 5 checkpoints, `FCAF3DLoss`, `TR3DLoss` and `box_iou_loss`, the per-class `class_scores` detection output that `LitDetectionModel` suppresses class by class, and their benchmark and training scripts.
- Added `StridedSparseConv3d`, strided `SparseBasicBlock`s, transposed `SparseConvBlock`s, `voxelize_to_spconv_tensor`, `sparse_voxelize(origin="grid", reduce="first")` and the S3DIS detection classes.
- Added PCT (`PCTClassification`) and CurveNet (`CurveNetClassification`, `CurveNetPartSegmentation`) with their ModelNet40 and ShapeNetPart checkpoints, and their benchmark and training scripts.
- Added `ops.cluster.knn_table`, `ops.math.hard_softmax`, the `AttentionGate` and `RadiusMaxPool` layers and the PCT and CurveNet blocks.

## 0.0.20 (2026-11-10)

- Added the PointNet checkpoints `pointnet.modelnet40.jiawei-ren`, `pointnet.scanobjectnn-hardest.openpoints` and `pointnet.s3dis-area5.xu-yan`, and their benchmark and training scripts.
- Added `act_first`, `act_last` and `input_transform_uses_features` to the PointNet models, and `in_channels` to `TNet`.
- Changed the key of the last PointNet encoder norm from `encoder.mlp2.norms.1` to `encoder.out_norm`; the former key still loads, with a `FutureWarning`.
- Added LitePT (`LitePTSegmentation`) with six ScanNet, nuScenes and Structured3D checkpoints (`litept-*.prs-eth`), its ScanNet training script and its ScanNet and nuScenes benchmark scripts.
- Added `NUSCENES_LIDARSEG_LEARNING_MAP`.
- Added `layers.spconv_blocks.SubMConv3d`, a `spconv.SubMConv3d` that casts its features to the weight dtype; it fixes Point Transformer V3 inference under `torch.autocast` failing in the sparse convolutions.
- Added `segmentation_transforms` and `nuscenes_segmentation_transforms` to `models.point_transformer_v3`, the inference pipelines of its indoor and nuScenes checkpoints.
- Moved `serialize` from `models.point_transformer_v3` to `ops.serialization`; the former location still works with a `FutureWarning` and will be removed in a future release.
- Fixed `PointTransformerV3Decoder` failing to build when `decoder_depths` is not symmetric.
- Added ReCon (`ReConClassification`, `ReConPartSegmentation`), PCP-MAE (`PCPMAEClassification`), point2vec (`Point2VecClassification`, `Point2VecPartSegmentation`) and the ACT checkpoints, with their benchmark and training scripts.
- Added the pretraining models `ReConPretraining`, `PCPMAEPretraining`, `Point2VecPretraining`, `ACTDiscreteVAE` and `ACTPretraining`.
- Added the `CrossAttention` layer, `ops.masking.random_mask` and the `bias` option of `PointPatchEmbed`.
- Moved `PositionEmbeddingSine` from `models.pointgpt` to `layers`; it takes `embed_dim` first, and `scale` multiplies the coordinates directly (default 1). The former class still works with a `FutureWarning` and will be removed in a future release.
- `read_state_dict` reads Lightning checkpoints whose module is the network itself, and `load_state_dict` raises on a checkpoint that shares no key with the model.
- Fixed the headless PointNeXt models (`num_classes=0`) applying dropout to their features when `head_channels` is set.
- Changed `DGCNNSegmentation.forward_head` and `DGCNNPartSegmentation.forward_head` to `forward_head(x, pre_logits=False)`: the unused `batch` argument is gone.
- Fixed `DGCNNSegmentation` applying the head `dropout` inside its input T-Net.
- Fixed the Point Transformer models ignoring `act` and `norm` in their embedding MLP.
- Removed the unused `upsample` argument of `PointTransformerDecoder`.
- Fixed the registered transforms of `sonata-base-lp.scannet20.fair`, `concerto-large-lp.scannet20.pointcept` and `utonia-base-lp.scannet20.pointcept` raising `KeyError` on a cloud without labels.
- Fixed the Point-M2AE encoders masking a stage with the center distances of the previous one when both have the same number of centers; `local_att_mask` takes `(pos, radius)` and returns the mask.
- Fixed `box3d_overlap` returning an IoU above 1 for a box with an empty footprint inside another box, which `box_average_precision` counted as a match.
- Fixed `CenterHead.decode` returning an unsorted `batch` with several class groups and scenes: the detections come scene by scene.
- `AnchorHeadLoss` raises a `ValueError` on the output of a head built with `code_size=9`, which it does not supervise.
- `generate_anchors` raises a `ValueError` instead of a `ZeroDivisionError` for a one-cell feature map axis with `align_center=False`.
- Fixed `VoxelGridPool(origin="min")` building wrong cells for an unsorted `batch`.
- `ops.cluster.fps` and `knn_interpolate` raise a `ValueError` for an unsorted batch, which returned wrong results.
- Fixed `gaussian_kernel_density` returning a 0-dim tensor for one point; an unsorted `batch` raises a `ValueError`.
- Fixed `ops.hilbert.encode` returning a 0-dim tensor for one point and `serialize` failing on an empty cloud.
- `create_norm("layer_norm", ..., dim=2)` and `dim=3` raise a `ValueError`: the `nn.LayerNorm` they returned failed on channel-first inputs.
- Fixed `PackedTransformerBlock` mixing the samples of a batch with `norm="LayerNorm"` and the other spellings of `"layer_norm"`.
- Fixed `PointConvSetAbstraction` and `PointConvDensitySetAbstraction` failing on `x=None` with `downsample`.
- `chamfer_distance` raises a `ValueError` when `pred_batch` and `target_batch` do not cover the same sets.
- `PDNorm` raises a `ValueError` for a `norm` instance with `decouple=True`, which shared one norm between the conditions.
- Fixed `safe_divide` returning float32 for float16 inputs.
- Added the changelog convention and the `state_dict` migration step to `CONTRIBUTING.md`.
- Changed `PointM2AEPretraining` to draw its mask with `ops.masking.random_mask`: a given seed masks different tokens than in 0.0.19.
- Fixed `Voxelize`, `voxelize` and `SphereCrop` computing on float32 copies of float64 positions.
- Fixed `rotate_vectors` failing on zero rows, which broke `RandomRotate` on an empty cloud and `PolarMix` when the second scan has no point of `instance_classes`.
- Fixed `ScanNet`, `ScanNet20` and `ScanNet200` returning `segment` and `instance` as int32; they are int64 now.
- `KITTI(fov=True)` raises a `FileNotFoundError` for a frame without its `image_2` image; the frame was cached uncropped.
- `relabel` raises a `ValueError` when `default` or a target label does not fit the dtype of the labels; the value wrapped silently.
- Fixed `flip_boxes(boxes, axis=2)` failing on boxes with a velocity.
- Fixed `Voxelize` returning float positions for an empty cloud with `pos_reduce="grid"`, and failing when `keys` lists `pos_key`.
- Fixed `SetValue` converting a tensor value to a list or rejecting it; only a list or tuple as long as `keys` is spread over the keys.
- Fixed `MetricCallback` failing at the second epoch with `BoxMeanAveragePrecision`, `BoxAveragePrecision` and `InstanceAveragePrecision`.
- `confusion_matrix` raises on predictions or targets outside `[0, num_classes)` instead of counting them in another cell.
- Fixed `accuracy` and `intersection_over_union` returning NaN instead of `zero_division` with `average="macro"` when every class is ignored.
- Fixed `part_mean_intersection_over_union` failing on float64 IoUs with `average="macro"` and `"none"`.
- `part_intersection_over_union` raises on part labels outside `part_ids`, and `InstancePartMeanIntersectionOverUnion` no longer scores a shape id missing from `batch`.
- Fixed `load_safetensors` failing on a file written without metadata.
- `KNNWindowInferer` rejects an `overlap` of `1e-3` or less, which left points unpredicted.
- Fixed `SlidingWindowInferer` giving an empty `cloud_keys` row to clouds with non-contiguous batch ids.
- `SlidingWindowInferer` no longer passes the `block_bbox_key` entry to the predictor; it was sliced like a per-point tensor in blocks with as many points as the box has values.
- Added Volt (`VoltSegmentation`) with the authors' ScanNet, ScanNet200, nuScenes and SemanticKITTI checkpoints, and their benchmark scripts.
- Added the `PackedAttention`, `PackedTransformerBlock`, `AxialRoPE` and voxel patch layers, `ops.voxelization.voxel_patch_partition` and the `ClampNorm` transform.
- Added `inferers.scale_flip_tta_transforms`, the scaled and mirrored test-time views of the outdoor and S3DIS benchmarks.
- Added `datasets.structured3d.STRUCTURED3D_CLASSES`, the 25 class names of Structured3D.
- `convert_to_spconv_tensor` raises a `ValueError` when `spatial_shape` cannot be inferred from zero points.

## 0.0.19 (2026-11-08)

- Added the Hub sync tests (`pytest tests/models/test_hub_sync.py --run-hub`, nightly in CI): the card metrics, `config.json` and pinned weights of every published repository follow the registry.
- Added a test that `docs/data/models.csv` is what `build_model_tables.py` renders from the registry.
- Added nuScenes-lidarseg labels to `NuScenes` (`return_segment`) and the `ptv3-base.nuscenes.pointcept` checkpoint.
- Fixed `NuScenes` dropping the ego points of the keyframe; only prior sweeps drop them now.
- Updated the nuScenes metrics of `second-multihead`, `pointpillars-multihead`, `voxelnext` and `lion-mamba`, re-measured with the keyframe ego points.
- Added `format_version`, `cache_meta`, `cache_meta_paths` and `process` to `PointCloudDataset`: every processed cache is stamped with `meta.json` and a stale stamp raises.
- Dataset `process` methods share one signature; the per-dataset work moved to `write_processed_files`.
- Added the Point Transformer V3 GridNet-HD checkpoint `ptv3.gridnet-hd.heig-vd-geo` (MIT) and its benchmark on the GridNet-HD validation zones.
- Added the `GridNetHD` dataset, downloaded from the Hub.
- `SlidingWindowInferer` assigns points to blocks and blends their predictions with a fraction of the host memory it used.
- Fixed `SlidingWindowInferer` failing on float64 positions with `mode="gaussian"`.
- Fixed the registered transforms of the PTv3 ScanNet and nuScenes checkpoints failing on clouds without labels.
- Removed the former model names `sonata-lp.scannet20.fair`, `utonia.pretrain.pointcept`, `utonia-lp.scannet20.pointcept`, `pvcnn2.s3dis-area5` and `point-transformer.s3dis-area5`, deprecated in 0.0.17.
- Added `transforms.functional.voxelize`, the functional form of `Voxelize`.
- Added `Voxelize(origin="min")`, which starts the voxel grid at the minimum of the points instead of a multiple of `size`.
- Added CenterPoint (`CenterPointDetection`, `CenterPointPillarsDetection`) with the nuScenes checkpoints `centerpoint-voxel01.nuscenes.mmdet3d`, `centerpoint-voxel0075.nuscenes.mmdet3d` and `centerpoint-pillar02.nuscenes.mmdet3d`, and their benchmark and training scripts.
- Moved `CenterHead`, `SeparateHead` and `CenterHeadOutput` from `models.voxel_mamba` to `layers.center_head`; `CenterHead` takes `class_groups` and optional velocity and IoU branches.
- `CenterHeadLoss` takes `class_groups` instead of the class count; the class count still works with a `FutureWarning` and will be removed in a future release.
- Voxel Mamba's head outputs are one-element lists, its head parameters are `head.heads.0.*` instead of `head.prediction_head.*`, and its head starts from the `CenterHead` initialization.
- Fixed the IoU term of `CenterHeadLoss` sending gradients into the box maps.
- Added `center_regression_loss`, the box-code term of `CenterHeadLoss` and `VoxelNeXtHeadLoss`.
- Added `ops.heatmap.draw_sparse_heatmap_targets`, the sparse target assignment of `VoxelNeXtHeadLoss`.
- Added `ops.heatmap.decode_center_codes`, the box decode of the center heads, and `iou_prediction_loss`, the IoU term of `CenterHeadLoss`.
- Added the Myria3D FRACTAL checkpoint `randlanet.fractal.ignf` (Etalab-2.0), loaded from IGN's Hugging Face repository, and its benchmark on the FRACTAL test set.
- Added the `FRACTAL` dataset, read in place from its zip archives with the optional `laspy` package.
- Added the `LabelMask`, `MaskedFill`, `NormalizedDifference`, `Add`, `Log` and `Standardize` transforms, and the `nir` data key.
- Added the `lse_channels`, `lse_input`, `pool` and `stem_plain_last` options of RandLA-Net, and renamed `random_max_pool` to `random_pool`; the former name still works, with a `FutureWarning`.
- `read_state_dict` reads the objects of a checkpoint other than tensors (training hyperparameters, optimizer configurations) as inert placeholders, so Lightning checkpoints that pickle them load with `weights_only=True`.
- Added Part-A2 (`PartA2Detection`) with the KITTI checkpoints `part-a2.kitti.mmdet3d` and `part-a2.kitti-car.mmdet3d`, and their benchmark script.
- Added PV-RCNN (`PVRCNNDetection`) with the KITTI checkpoint `pv-rcnn.kitti.mmdet3d`, and its benchmark script.
- Added `ops.box3d.roi_aware_pool3d`, `ops.box3d.decode_roi_residuals` and the `PointNet2QuerySetAbstraction` layer.
- Added `PointGPTPartSegmentation` with the ShapeNetPart checkpoints `pointgpt-s.shapenetpart.guangyan-chen`, `pointgpt-b.shapenetpart.guangyan-chen` and `pointgpt-l.shapenetpart.guangyan-chen`, their benchmark and training scripts, and the `PartSegmentationDecoder` layer.
- Added the PointGPT post-pre-training checkpoints `pointgpt-b.labeled-hybrid.guangyan-chen` and `pointgpt-l.labeled-hybrid.guangyan-chen`.
- Fixed the dataset of `pointgpt-b.pretrain.guangyan-chen` and `pointgpt-l.pretrain.guangyan-chen`: UnlabeledHybrid, not ShapeNet55.
- `PointGPTExtractor.forward` takes `fetch_idx`, and its `attn_mask` defaults to `None`.
- Updated the ShapeNetPart metrics of `point-mae-base.shapenetpart.yatian-pang` and `point-m2ae-base.shapenetpart.renrui-zhang`, re-measured with the argmax over the parts of each shape's category.
- Added nine MMDetection3D checkpoints for PointPillars, SECOND and VoteNet, and the SECOND-IoU, PointRCNN-IoU and 3DETR-m SUN RGB-D checkpoints.
- Added `SECONDIoUDetection`, `PointPillarsFPNDetection`, `MultiLevelAnchorHead`, `BEVPyramidBackbone`, `dynamic_voxelize` and `DynamicVoxelize`; `AnchorHead` and `AnchorHeadLoss` take `anchor_range` and `align_center`.
- Added `ops.box3d.angle_to_direction_bin` and `direction_bin_to_angle`, the direction-bin heading of the anchor heads and their loss.
- Omitting `dir_offset` from `AnchorHead`, `AnchorHeadLoss` or the PointPillars, SECOND, Part-A2 and PV-RCNN detectors is deprecated and will be an error in a future release.
- `HardVoxelize` raises when its `feature_key` is missing, `Cat` when an input lacks the concatenation dimension, and detectors when `num_classes` is 0.
- Added TransFusion-L (`TransFusionDetection`) with the nuScenes checkpoint `transfusion-lidar.nuscenes.openpcdet`, and its benchmark and training scripts.
- Moved `TransFusionHead`, `TransFusionDecoderLayer` and `TransFusionHeadOutput` from `models.lion` to `layers.transfusion_head`, and renamed `SeparateHeadTransfusion` to `TransFusionPredictionHead`.
- `TransFusionHead` takes its grid by keyword without `grid_size`, and a required `height_code`; `hidden_channel`, `ffn_channel`, `activation` and `bn_momentum` became `embed_dim`, `mlp_dim`, `act` and `norm_kwargs`.
- `TransFusionHead` reads the $(y, x)$ BEV layout of any size and adds `use_iou` and whole-map attention (the default); `iou_rectifier` moved to `decode`, which keeps every query, and `nms_radius` and `post_center_range` were removed.
- `LIONDetection.decode` takes a per-class `iou_rectifier` and no longer drops boxes beyond the 61.2 m range.
- `TransFusionHeadLoss` takes the `height_code` of its head; omitting it keeps the box-top code with a `FutureWarning` and will be an error in a future release, and `num_proposals` is deprecated. Its IoU term applies only to a head with an `iou` branch.
- Added `ops.heatmap.decode_query_codes`, the box decode of the query heads.
- Fixed LION training against a transposed heatmap target, and its attention window wrapping across BEV rows.
- The LION scripts run the reference per-class NMS on the rotated BEV IoU; `lion-mamba.nuscenes.zhe-liu` scores 68.84 mAP / 72.35 NDS on nuScenes val.
- Added `PVCNNPartSegmentation` and `PointNet2PartSegmentation` with the PVCNN and PointNet++ ShapeNetPart checkpoints, and their benchmark and training scripts.
- Added `metrics.part_predictions`, the `"max"` aggregation of `TTAInferer`, and the `block_size=None` (each cloud as one block) and `cloud_keys` options of `SlidingWindowInferer`.
- `SlidingWindowInferer(aggregate="max")` returns the per-class maximum of the block probabilities instead of the most confident block's distribution.
- Added the `voxel_act`, `voxel_act_kwargs` and `voxel_norm_kwargs` options of `PVConv` and the PVCNN models, and `PVCNNSegmentation(head_dropout=...)` takes one value per hidden head layer.
- Fixed the hparams of the `pvcnn*.s3dis-area5.mit-han-lab` checkpoints, which did not rebuild the registered model.
- `part_intersection_over_union` raises on a one-hot `category` instead of scoring the wrong parts.

## 0.0.18 (2026-10-20)

- Fixed `randlanet.{semantickitti,semantic3d,parislille3d}.open3d` to use the activation and input transforms their weights were trained with.
- Added the `deprecated_model` decorator, stacked above `register_model`, which keeps a renamed model reachable under its former name with a `FutureWarning` naming the release that drops it; it replaces `register_model(deprecated_names=...)`, and `model_info` lists the former names under `deprecated_names`.
- The former name `point-transformer.s3dis-area5` loads again, with a `FutureWarning`.
- Fixed the intermittent `IndexError` in `construct_neigh_by_parent` when DataLoader workers collate ocnn octrees: the batch octree no longer shares ocnn's lookup-table cache.

## 0.0.17 (2026-10-18)

- Added the Point Transformer V3 DALES checkpoint `ptv3.dales.jayakumar-pujar` (MIT) and its benchmark on the DALES test tiles.
- Added the `DALES` dataset, read with the optional `laspy` package, and the `return_number` and `number_of_returns` data keys.
- Added the `MaxAbsScale` transform.
- `create_model(pretrained=True)` downloads with the Hugging Face token of the environment (`utils.hub.load_hub_token`), so weights hosted in a gated repository load; `read_state_dict` unwraps a `model_state_dict` key.
- `download_url` takes request `headers`, not forwarded on redirects, and removes its partial file when the download fails.
- `PointTransformerV3DecoderBlock(cpe_from_skip=)` picks what the block xCPE convolves after upsampling; `PointTransformerV3Decoder(pooling="grid")` uses the summed features, as the reference grid unpooling does.
- `PointTransformerV3Classification.forward` and `PointTransformerV3Segmentation.forward` take `pos` as their fourth argument, like the encoder, and `condition` by keyword only.
- Fixed the stem and pooling BatchNorm `eps` of the Point Transformer V3 segmentation checkpoints (`1e-3`).
- Added the Open3D-ML model zoo (MIT): `randlanet.{semantickitti,s3dis-area3,toronto3d,semantic3d,parislille3d}.open3d`, `kpfcnn.{s3dis-area3,semantickitti,toronto3d}.open3d`, `kpfcnn-deform.parislille3d.open3d`, `point-transformer.s3dis-area5.open3d` and `spformer-unet.scannet20.open3d`, with their inference transforms and the benchmark scripts of their validation protocols under `examples/randlanet`, `examples/kpconv`, `examples/point_transformer` and `examples/spformer_unet`.
- Renamed `point-transformer.s3dis-area5` to `point-transformer.s3dis-area5.open3d`, which now ships pretrained weights.
- `Semantic3D(download=True, accept_terms=True)` fetches the requested scenes and their labels from the benchmark's ETH mirror (7z archives, read with the optional `py7zr` package).
- Added `datasets.semantickitti.SEMANTIC_KITTI_LEARNING_MAP`, the official 19-class learning map of the single-scan benchmark.
- Fixed `PointTransformerSegmentation` to match the reference network: the attention MLP of `PointTransformerBlock` starts with normalization and activation, the query / key / value projections carry a bias (`PointTransformerConv(bias=True)`), the decoder opens with a `PointTransformerGlobalTransition` that mixes a global mean feature into the coarsest stage followed by one transformer block, and the head is `Linear -> norm -> act -> Linear` (architecture snapshots regenerated).
- Added the `sonata-small`, `utonia-small`, `utonia-tiny`, `concerto-base-origin`, `concerto-large-origin` and `concerto-base-siglip` pretrained encoders.
- Renamed `utonia.pretrain.pointcept`, `utonia-lp.scannet20.pointcept` and `sonata-lp.scannet20.fair` to `utonia-base.pretrain.pointcept`, `utonia-base-lp.scannet20.pointcept` and `sonata-base-lp.scannet20.fair`; the former names still load, with a `FutureWarning`.
- Added `register_model(deprecated_names=...)`, which keeps renamed models reachable under their former names.
- Added `WeightsDict(pretrained_filter_fn=...)`, which maps a checkpoint onto the model keys at load, and `WeightsDict(url=...)` accepts several files, warning when a later file overrides keys.
- The Sonata, Concerto and Utonia weights download from the authors' Hugging Face repositories.
- Added the `pvcnn-c0p25`, `pvcnn-c0p125`, `pvcnn2` and `pvcnn2-c0p5` S3DIS Area 5 pretrained weights.
- Renamed `pvcnn2.s3dis-area5` to `pvcnn2.s3dis-area5.mit-han-lab`; the former name still loads, with a `FutureWarning`.
- Fixed `PVCNN2Segmentation` to match PVCNN++: set abstraction groups unscaled relative positions before the features, the decoder skips take each set-abstraction output before its point-voxel convs, and the decoder takes at most one block per set-abstraction level.
- Added `--num-points` to the PVCNN S3DIS benchmark.

## 0.0.16 (2026-10-14)

- Added scores charts and tables to the documentation for better comparison of the models.

## 0.0.15 (2026-10-13)

- Fixed the module paths in `THIRD_PARTY_NOTICES.md`, the FAQ entry on `num_classes=` overrides, the tutorials index, and the model zoo notebooks that did not run top to bottom.
- Removed the `plyfile` dependency (GPL-3.0): `utils.io.load_ply` and `save_ply` read and write PLY files with NumPy, and the ScanNet, Paris-Lille-3D and Toronto-3D loaders use them.
- Fixed the `SyntaxWarning` that a docstring of `ops.box3d` raised on first import under Python 3.12+.

## 0.0.14 (2026-10-12)

- Added the Data Format, FAQ and About pages to the documentation.
- Every package `__init__` defines `__all__`, `transforms` imports its classes explicitly and `implicit_reexport` is off, so the documented names type-check under `mypy --strict`.
- `torch_pointcloud.ops` imports its modules: `tp.ops.box3d`, `tp.ops.cluster`, `tp.ops.voxelization`, ... are reachable after `import torch_pointcloud`.
- Removed the `TORCH_POINTCLOUD_MODELS_DIR` variable: the pretrained weights always live under `<cache>/models`, and `TORCH_POINTCLOUD_CACHE_DIR` moves the cache.
- `create_model` raises an `ImportError` naming the model and the installation page when an optional dependency is missing; `optional_import` tells a package that is not installed from one that does not meet its version requirement, and the flash attention errors point at `use_flash_attn=False`.
- `DynamicMeanVFE.forward` takes `(x, pos, batch)` like every other packed layer; swap the first two arguments of existing `vfe(pos, x, batch)` calls.
- `create_pool(None)`, `create_adaptive_pool(None)` and `create_dropout(None)` return `None` like `create_norm` / `create_act` instead of raising (overloaded, so a non-`None` argument still types as `nn.Module`). `create_act("swish")` resolves to `nn.SiLU` instead of PyG's `swish` function.
- `AnchorHeadLoss` accepts 9-column boxes and ignores their velocity columns; no call changes.
- `TransFusionHeadLoss` supervises the velocity codes from 9-column boxes once `code_weights` enables them; its docstring no longer states that the velocity targets are always zero.
- Renamed `optim.param_groups` to `generate_param_groups` and removed the MONAI-signature function of that name (its overlapping groups are rejected by `torch.optim`): `generate_param_groups(model, overrides=[dict(keyword=..., lr=...)])`, and the same kwargs as `LitModel(param_groups=...)`.
- Fixed the DGCNN segmentation lines of `examples/benchmark.sh`, which passed `--dataset` and `--area` to scripts that take `--model`; a test now checks every line of the file against the argparse interface of the script it calls.
- `create_model(..., pretrained=True)` no longer warns about overrides: `num_classes=K` loads the registered checkpoint and then rebuilds the head for `K` classes (`0` drops it), and the keys whose shape changed under another override (e.g. the stem after `in_channels=`) keep their initialization.
- `create_model(..., pretrained=True)` warns when the registered weights are released under a non-commercial license.
- Added `tests/test_docs_examples.py`, which runs every ```python fence of the docstrings and the docs pages as pasted with `--run-docs` (`make doctest-docs`); a block that cannot run is tagged `{.python notest}`. Fixed the examples that did not run (missing imports, placeholder names, stale calls, the argument order of the `SlidingWindowInferer` predictor) and removed the `pytest-markdown-docs` dependency.

## 0.0.13 (2026-10-11)

- Updated some model references in docstrings to include full paper titles.
- Added the detection training scripts of SECOND, PointPillars, PointRCNN, VoxelNeXt, LION, VoteNet and 3DETR.
- Added the finetuning scripts of Point-MAE, Point-BERT, Point-M2AE, PointMamba and PointGPT.
- Added the semantic segmentation training scripts of DGCNN, KP-FCNN, OctFormer, Point Transformer V3, PointNet++, PointNeXt, PVCNN, RandLA-Net, SphereFormer, SpUNet and SPVCNN, and the linear probing of Sonata, Concerto and Utonia.
- Added the classification and part segmentation training scripts of DGCNN, OctFormer, PointConv, PointMLP, PointNet++ and PointNeXt.
- Moved the example scripts to one directory per model, named `<task>_<dataset>_<kind>.py`, and removed the generic classification and segmentation scripts.
- Added `transforms.functional.cut_boxes` and `transforms.PasteBoxes`, the copy-paste augmentation of box-annotated scenes.
- Added `RandomScale(axes=...)` and per-channel `Clamp` bounds.
- The box augmentations carry the velocity columns of 9-column boxes.
- `AnchorHead`, `AnchorGroupHead`, `PointRCNNRefinementHead`, `VoxelNeXtSeparateHead` and `TransFusionHead` initialize their heads as the reference detectors do.
- `assign_anchor_targets` and `MultiGroupAnchorHeadLoss` carry the velocity columns of 9-column boxes.
- Renamed `layers.separate_branch` to `prediction_branch`.
- Added `models.model_info`, the registry entry of a model without building it.
- Added `torch_pointcloud.optim`: `generate_param_groups` (moved from `utils.optim`), `CosineWarmupLR`, `PolyLR`, `bn_momentum`, `set_bn_momentum` and `BNMomentumScheduler`.
- Added `RandomRotate(center=..., vector_keys=...)`, `RandomColorAutoContrast(blend=None)`, multi-pass `RandomElasticDistortion`, `SphereCrop(max_ratio=..., dst_center_key=...)` and `RandomSample(allow_fewer=True)`.
- Added `transforms.RandomApply`, `RandomBlockCrop` and `Translate`, `S3DIS(num_nodes=None)`, `PointCloudDataLoader(mix=..., mix_prob=...)` and `datasets.RepeatSampler`.
- The masked point modeling pretraining models return `(pred, target, pred_batch, target_batch)`, packed for `chamfer_distance`.

## 0.0.12 (2026-10-07)

- Reorganized `losses` into tiers: each tensor function sits next to its module and is re-exported by `losses.functional`; added the module forms `SigmoidFocalLoss`, `GaussianFocalLoss`, `ChamferDistance` and `CornerLoss`; the private copies inside the detection losses are gone.
- Renamed the detection losses after their head (`AnchorHeadLoss`, `MultiGroupAnchorHeadLoss`, `CenterHeadLoss`, `VoxelNeXtHeadLoss`, `TransFusionHeadLoss`) and their reported terms to `<term>_loss`.
- `VoteNetLoss` assigns its targets from the packed ground truth; the `GenerateVoteLabels` and `EncodeVoteNetTargets` transforms are removed.
- Added `tnet_orthogonality_regularizer` / `TNetOrthogonalityRegularizer`, PointNet's feature-transform regularization; `TNet` and `DynamicTNet` keep their last transform in `running_transform`.
- Moved `generate_anchors`, `assign_anchor_targets` and `AnchorTargets` to `ops.anchors`; added `ops.box3d.points_in_boxes` and `boxes_iou_nearest_bev`.
- Added `poly1_focal_loss` / `Poly1FocalLoss`.
- Sped up the detection and segmentation losses 2x to 15x with identical values: vectorized heatmap and anchor targets, batched Hungarian matching, class-batched Lovász sort, an axis-aligned prefilter of the rotated IoU, and `chamfer_distance` on the nearest-neighbor kernels of kaolin (optional) or `torch_geometric` so whole clouds fit.
- The detection losses take the collated dict as `data`: `forward(output, data)`.
- Removed the scalar `loss_weight` of the single-term loss modules; `SumLoss` takes `weights` instead.
- Fixed `TransFusionHeadLoss` backpropagating through its IoU-rescore target.
- Fixed `assign_anchor_targets` matching by the rotated BEV IoU; the anchor recipes match by the nearest-axis-aligned one (`boxes_iou_nearest_bev`) unless `match_height` is set.
- Removed ML monitoring dependencies (`mlflow`, `tensorboard`, `aim`) from the `dev` dependencies.

## 0.0.11 (2026-10-06)

- Removed `FPS_RANDOM_START` (`TORCH_POINTCLOUD_FPS_RANDOM_START`), which is no longer needed as all models turn this off at eval time directly.
- Removed `ops.cluster.decimate` (no longer used) and `decimate_indices`: RandLA-Net decimates with `torch_geometric`'s `decimation_indices`, drawn in eval from a random state forked and seeded by the input size, so a forward stays reproducible without a dedicated generator (value snapshot regenerated).
- Added `losses.kpconv_deform_regularizer` and its module form `KPConvDeformRegularizer`, the fitting and repulsive regularizer of deformable `KPConv` layers, computed from the statistics they keep (`running_min_d2` is now the closest input point per kernel point, $(N, K)$, and the deformed kernel is stored per point); `examples/kpconv_segmentation.py` trains with it and the KPConv-PyTorch recipe (SGD 0.98, offsets at a tenth of the learning rate, per-epoch decay, clipped gradients, `--deformable`).

## 0.0.10 (2026-09-27)

- Moved each family's convolution and blocks from `models` to `layers` (`kpconv_blocks`, `randlanet_blocks`, `point_transformer_conv`, `grouped_vector_attention`, `torchsparse_blocks`, `voxel_grid_pool`), and merged `pointconv` and `pointconv_sa` into `pointconv_blocks`. `DilatedResidualBlock` is `RandLANetResidualBlock`, `KPFCNNGridPool` is `VoxelGridPool`.
- Rebuilt `KPConv`, `GroupedVectorAttention` and `AttentivePooling` on `MessagePassing`, taking `(x, pos, edge_index)` with `edge_index` as `[source, target]`; `KPConv` pools the neighbors per kernel point before the matrix products (up to 2x faster, 8x less memory).
- Fixed `KPConv(bias=True)`, which registered a bias without adding it to the output.
- Consolidated the duplicated blocks into `layers`: `PillarFeatureLayer`, `VoxelGridPool`, `SparseBasicBlock`, `TransformerEncoderLayer` and `TransformerDecoderLayer`.
- Updated `XConv` to take `edge_index` as `[source, target]`, and DGCNN to build its feature graph with `knn_graph(loop=True)`.
- Renamed state-dict keys of `second-multihead.nuscenes.openpcdet`, `voxelnext.nuscenes.openpcdet` and `lion-mamba.nuscenes.zhe-liu` (`bn` -> `norm`, LION decoder under `layer`).
- Fixed the PointNeXt classifiers' global set abstraction: a shared MLP over `cat([pos, x])` as in the reference, instead of a whole-cloud radius search with zeroed coordinates (`global_sa.*` keys; ModelNet40 93.80 -> 93.96 OA).
- Updated `farthest_point_sample` and `FarthestPointSample` to leave a cloud untouched when it has at most `num_samples` points (or `ratio >= 1`) instead of reordering it by farthest-point rank; 27 value snapshots regenerated.
- Added `ops.cluster.dense_neighbors` and `gather_neighbors`, padding a `[source, target]` edge list into a `(N_t, k)` neighbor table over the packed batch; `KPConv` pools on that table with one `bmm` when the neighborhoods fill at least `dense_fill_threshold` of it (KP-FCNN inference 231 -> 141 ms, training step 905 -> 443 ms).
- Fixed `radius(..., sort=True)` materializing the full distance matrix on CUDA, where the kernel already returns the smallest source indices (3DETR inference 244 -> 46 ms, 5.3 -> 0.6 GB).
- Removed `KNN_DENSE_BUDGET` and the dense `cdist` path of `knn` / `knn_graph`, which wrap the `torch_geometric` kernel; `group` orders every neighborhood closest first (six pretraining value snapshots regenerated: one patch had two near-equidistant neighbors in the other order).
- Removed `KPConv.dense_fill_threshold`: the padded neighbor table is the only aggregation path.
- Added `PatchLayout` / `patch_layout`: the PTv3 encoder and decoder build the padding and patch offsets once per stage and pass them to the serialized-attention blocks, which also accept them through `patch_layout=`; `divisible_pad` and `split_batch` are vectorized. PTv3 inference 95.7 -> 83.6 ms, training step 390 -> 374 ms, identical outputs.
- Fixed `farthest_point_sample` / `FarthestPointSample` returning fewer than `num_samples` rows for a smaller cloud: it now keeps the cloud in place and completes it by cycling through its points, as `fps` repeats indices, so the sample size stays fixed (a 1-point object no longer breaks `group`-based tokenizers). 27 value snapshots of 1024-point fixtures regenerated; ShapeNetPart mIoU unchanged (86.90 / 84.51 for `pointnext-sm`).

## 0.0.9 (2026-09-26)

- Moved the tensor operations of `torch_pointcloud.utils` (`box3d`, `cluster`, `density`, `geometry`, `heatmap`, `hilbert`, `octree`, `serialization`, `voxelization`) to a new `torch_pointcloud.ops` package, and dissolved `utils.ops`: `safe_divide` is in `ops.math`, `decimate` and `decimate_indices` in `ops.cluster`, `first_permutation` in `ops.voxelization` and `offset_index` in `utils.data`; `softmax` is replaced by `torch_geometric.utils.softmax`, and `pad_tail` is removed.
- Fixed docstrings typos, and added notice about AI tool usage in CONTRIBUTING.
- Updated docs, typos and social card on URL redirects.

## 0.0.8 (2026-09-25)

- Added a checkpoint table to every model page of the docs, generated from the registry, and a comparison with the research codebases to the README.
- Removed `SoftmaxPool` and `LogSoftmaxPool`, and the `"softmax"` / `"log_softmax"` names of `create_pool`: both always raised.
- Keyed the weights cache by the pinned revision (`<checkpoint>/<revision>/<file>`), so a checkpoint pinned to new weights downloads them instead of loading the stale file. Weights cached by 0.0.7 and earlier download once more.
- Replaced the `torch-cluster`, `torch-scatter` and `torch-sparse` imports with their `torch_geometric` equivalents, and required `torch-geometric>=2.8`, so `pyg-lib` is the only PyG kernel package to install.

## 0.0.7 (2026-09-24)

- Renamed `CenterLoss` and `SparseCenterLoss` to `CenterPointLoss` and `SparseCenterPointLoss`, in `losses.centerpoint`.
- Renamed the loss weights to `<term>_weight` (the 3DETR `loss_*_weight`, TransFusion `hm_weight` / `bbox_weight` to `heatmap_weight` / `loc_weight`, VoteNet `loss_scale` to `loss_weight`) and the TransFusion `hungarian_*_cost` to `matcher_*_cost`, and made every loss argument after `num_classes` keyword-only.
- Renamed `average_precision3d` to `box_average_precision`, and the Lightning metrics `AveragePrecision3D`, `MeanAveragePrecision3D` and `InstancePartMeanIoU` to `BoxAveragePrecision`, `BoxMeanAveragePrecision` and `InstancePartMeanIntersectionOverUnion`.
- Updated `nuscenes_detection_metrics` to take `(preds, target)` like `box_matches`, and `confusion_matrix(ignore_index)` to accept several indices.
- Added `kitti_average_precision`, the KITTI 3D detection protocol used by the PointPillars and SECOND benchmarks.
- Renamed the `3detr_*` and `ptv3_*` examples after their model modules (`threedetr_*`, `point_transformer_v3_*`).
- Added the class names to the OctFormer and PTv3 ScanNet checkpoints, and `SCANNET200_CLASSES`.
- Made the dataset arguments after `root` keyword-only everywhere (ModelNet, ScanNet, ScanObjectNN and `NuScenes(split)` were positional).
- Updated `ParisLille3D`, `Toronto3D` and `ShapeNetPart` to default to the train split like the other datasets, and typed every `split` as a `Literal`.
- Renamed `RepeatDataset(loop)` to `k`.
- Updated `SlidingWindowInferer(softmax)` to default to `False` like the other inferers.
- Renamed `VoxelPartitionInferer(sub_batch_size)` to `sw_batch_size`, and added `progress` to `VoxelPartitionInferer` and `TTAInferer`.
- Made `import torch_pointcloud` lazy: subpackages load on first access, so importing `transforms` or `datasets` no longer loads the models and spconv.
- Renamed `BaseBEVBackbone`, `BaseBEVResBackbone`, `BasicBlock2d`, `AnchorHeadSingle`, `AnchorHeadMulti`, `MultiGroupSingleHead`, `PFNLayer` and `RPE` to `BEVBackbone`, `BEVResidualBackbone`, `ResidualBlock2d`, `AnchorHead`, `MultiGroupAnchorHead`, `AnchorGroupHead`, `PillarFeatureLayer` and `OctreeRelativePositionEncoding`.
- Moved `utils.ops.voxel_grid_fnv` to `utils.voxelization`, `utils.ops.knn_interpolate` to `utils.cluster`, and `layers.ensure_msg_list` / `ensure_msg_list_size` to `utils.conversion`, and renamed `utils.neighbors` to `utils.density`.
- Added `input_keys` to the registry, the batch keys each model's `forward` takes, read by `LitModel` by default, and `utils.data.select_inputs`.
- Made `task` optional in `create_model` when the name is registered under a single task.
- Added `ModelInfoDict`, the type of `create_model(..., return_info=True)` info, with the resolved `task` and `input_keys`, and typed the registered `transform` as a `Transform`.
- Moved the `return_intermediates` argument of `PointTransformerV3Encoder.forward` after `pos` and `condition`.
- Replaced `RandomDropout(p_drop)` with `drop_ratio_range`, the range the dropped fraction is drawn from on each call, and renamed `functional.random_dropout_mask(p_drop)` to `drop_ratio`.
- Renamed `Voxelize(method="pyg")` to `method="grid"` and `Voxelize(random_sample)` to `random_first`.
- Moved `EncodeVoteNetTargets` and `GenerateVoteLabels` to `torch_pointcloud.models.votenet`, and `angle_to_class`, `class_to_angle` and `class_to_size` to `torch_pointcloud.utils.box3d`.
- Moved `functional.split_batch` to `torch_pointcloud.layers.serialized_attention`, and renamed `functional.random_color_drop` to `color_drop`.
- Removed `Abs(inplace)`, since transforms never mutate their input.
- Removed the type aliases (`ReduceOp`, `RescaleMethod`, `ShiftMethod`, `VoxelMethod`, `VoxelReduce`, `VoxelPosReduce`) from the `torch_pointcloud.transforms` exports.
- Renamed `SubtractKey` and `DivideKey` to `SubtractItems` and `DivideItems`, and `RandomShift` to `RandomTranslate` (`shift_range` to `translation_range`, `functional.shift_boxes` to `translate_boxes`).
- Removed `AlignAxis`, the same as `Shift(method="min", axes=[k])`.
- Renamed the output-key arguments to `dst_*`: `names` of `CopyItems` / `RenameItems` and `normal_key` of `EstimateNormals` to `dst_keys`, and the output keys of `RandomSampleFaceVertices`, `BuildOctree`, `HardVoxelize`, `GenerateVoteLabels`, `EncodeVoteNetTargets` and `RelabelBoxes`.
- Renamed `HardVoxelize(feat_key)` to `feature_key`, like `BuildOctree`.
- Moved every function of `torch_pointcloud.transforms.functional` next to its transform in the themed modules; `functional` imports them all.
- Renamed `functional.abs` to `absolute`.
- Split `torch_pointcloud.transforms.transforms` into `base`, `sampling`, `masking`, `geometry`, `scaling`, `utils`, `voxelization`, `octree`, `augmentation`, `box` and `mixing`; `torch_pointcloud.transforms` exports the same names.
- Removed `DataKeys.SEMANTIC`, `REFLECTANCE` and `ROOM_MAX`: `ParisLille3D` emits `intensity` and the S3DIS blocks `scene_max`, like the other datasets.
- Renamed `DataKeys.POINTS` to `OCTREE_POINTS`.
- Renamed `num_group`, `num_heading_bin` (and `num_angle_bin`), `num_size_cluster` and `num_proposal` to their plurals in the models, losses, box transforms and `utils.cluster.group`.
- Renamed `sa_npoints`, `roi_sa_npoints` and `preenc_npoints` to `sa_num_points`, `roi_sa_num_points` and `preencoder_num_points`.
- Renamed the PointNet `mlp1_dims` / `mlp2_dims` to `mlp1_channels` / `mlp2_channels`, and the Point Transformer `encoder_num_groups` / `decoder_num_groups` to `encoder_attention_groups` / `decoder_attention_groups`.
- Renamed the Voxel Mamba `d_model` to `embed_dim`, the OctFormer `num_blocks` to `encoder_depths` (and segmentation `channels` to `encoder_channels`), and the SPFormer U-Net `layers` to `depths`.
- Renamed the SphereFormer `base_channels`, `layers` and `block_reps` to `stem_channels`, `channels` and `depth`.
- Split the SparseUNet `channels` and `layers` into `encoder_channels`, `decoder_channels`, `encoder_depths` and `decoder_depths`, and renamed `base_channels` to `stem_channels`.
- Split the `segmentation` task into `semantic-segmentation` and `part-segmentation`, and renamed the `base` task to `pretraining`.
- Renamed `SegmentationModel` to `SemanticSegmentationModel` and `BaseModel` to `PretrainingModel`, and added `PartSegmentationModel`.
- Renamed the 3DETR classes from `DETR3D*` to `ThreeDETR*`, in the `threedetr` modules.
- Renamed the pretraining models to `<Arch>Pretraining`, and the Point-MAE and Point-M2AE part segmentation models to `*PartSegmentation`.
- Replaced `LitSegmentationModel` with `LitSemanticSegmentationModel` and `LitPartSegmentationModel`.
- Replaced the `generator` argument of the random transforms and `MixDataset` with `seed`, and added `set_random_state`.
- Fixed seeded random transforms repeating the same draws in every `DataLoader` worker (`seed_worker`).
- Updated PointNet++, VoteNet, PointRCNN, 3DETR, PVCNN++, Point-MAE and Point-M2AE to use the `PointNet2*` layers.
- Removed `SAModule`, `GlobalSAModule` and `FPModule`, replaced by `PointNet2SetAbstraction`, `PointNet2GlobalSetAbstraction` and `PointNet2FeaturePropagation`.
- Renamed the `pool` argument of `PointNet2Encoder` to `aggr` and of the PointNet++ models to `sa_aggr`.
- Updated the 17 checkpoints built on set abstraction to the new parameter names.
- Removed `utils.diffusion` and `utils.ensemble`, which nothing used.
- Removed `config.RANDOM_SEED`, which nothing read.

## 0.0.6 (2026-09-23)

- Renamed the ScanObjectNN checkpoints to name their split (`-hardest`, `-objbg`, `-objonly`) and the KPConv checkpoints to `s3dis-area5`.
- Pinned every registered weight URL to its Hub commit.
- Fixed the `point-mamba-base.scanobjectnn-objonly.dingkang-liang` weights (block norms taken from the unused `norm_ffn` layer): OA 83.30 to 92.60.
- Added `accept_terms` to `S3DIS`, `S3DISHdf5`, `ScanNet` and `ScanObjectNN`; `download` asks for it on the terminal otherwise.
- Updated `create_model(pretrained=True)` to raise when the model registers no weights.
- Added `torch_pointcloud.metrics` to the package namespace.
- Added the upstream copyright notices to `THIRD_PARTY_NOTICES.md`.
- Updated the documentation: install order, canonical `latest` links, social card, model overview scores.

## 0.0.5 (2026-09-21)

- Added performances of object detection models on nuScenes.
- Updated the minimum `torch` version to 2.8.
- Updated the CI to test on `torch` 2.8 and to run on pull requests.
- Added `torch` 2.8 to the install selector.
- Updated DGCNN, T-Net, PointNeXt and Point Transformer to use the library's `knn`, `knn_graph` and `radius`.
- Added `CONTRIBUTING.md` and issue templates.
- Added the dependencies and their licenses to `THIRD_PARTY_NOTICES.md`.
- Updated the README with a warning on the required PyG kernels.
- Added social cards to the documentation.
- Added `examples/benchmark.sh` to run every benchmark.
- Removed the `pointnext-xl.s3dis-area6.openpoints` registration (no weights).
- Removed the out-of-memory skip of the PTv3 benchmark.
- Updated the benchmark results after the inferers seed fix.
- Added the secondary metrics (`mAcc`, `OA`, per-class AP) to the registry.

## 0.0.4 (2026-09-20)

- Added versioning of the documentation with mike.
- Moved the metrics from `torch_pointcloud.utils.metrics` to the `torch_pointcloud.metrics` sub-package.
- Added `intersection_over_union` and `accuracy` of a `confusion_matrix`, with `average`, `ignore_index`, `class_names`.
- Removed `compute_iou`, `compute_mean_iou`, `overall_accuracy` and `per_class_accuracy`, superseded by the above.
- Renamed `part_iou` to `part_intersection_over_union`; `part_mean_intersection_over_union` scores it with `average`.
- Added `box_matches`; `average_precision3d` now scores its records, with `average` and `class_names`.
- Removed `mean_average_precision3d`, superseded by `average_precision3d`.
- Updated `instance_average_precision` to take `iou_threshold`, `average` and `class_names`, like the other metrics.
- Updated box AP and `count_points_in_boxes` for faster detection benchmarks.
- Added `inverse_key` to `VoxelPartitionInferer`, `KNNWindowInferer` and `PotentialSphereInferer`, so a `transform`
  that changes the number of points (pad, voxelize) works in every inferer, as it did in `SlidingWindowInferer`.
- Renamed `VoxelPartitionInferer(reduce=...)` to `aggregate`, and the `"weighted_mean"` mode of `KNNWindowInferer`
  to `"mean"`, so every inferer names its aggregation the same way.
- Renamed `TTAInferer(ema_softmax=...)` to `softmax`, now `False` by default and applied in both aggregation modes.
- Added `TTAInferer(transforms=None, num_passes=...)` to repeat the base inferer without augmentation.
- Added `DataKeys.BLOCK_BBOX`, the key `SlidingWindowInferer` writes the block bounds under.
- Fixed seeded inferers drawing the same fragments on every call, which made the votes of a `TTAInferer` identical:
  an int `seed` now advances on each call, and `seed=None` follows the global generator like the transforms.
- Updated the `pointnet2.s3dis-area5.xu-yan` benchmark to 54.83 mIoU (from 54.28), now that its three votes differ.
- Updated the inferers overview in the docs.
- Renamed `serialize_coords` to `serialize_pos` and `RelativePositionalEncoding.coords_boundary` to `pos_boundary`.

## 0.0.3 (2026-09-19)

- Fixed SPUNet and PTv3 color normalizations to reproduce the same processing as original.
- Updated all tests datasets to use random data instead of subsampled versions of original ones (for testing).
- Added `sw_batch_size` parameter for `SlidingWindowInferer` for faster inference.
- Updated benchmark scripts to use `batch_size > 1` for faster benchmarking.
- Updated the `SerializedRPE` attention module operation to use less memory.
- Added `FeaturesDict` so that `return_intermediates=True` returns the same list for every model: the encoder stages
  from fine to coarse, each with `x`, `batch` and `pos` or `pos_grid`.
- Renamed the intermediates keys `features` to `x` and `inverse` to `pooling_inverse`.
- Updated SpUNet, SPFormer-UNet and SPVCNN `forward_features` to return the skips only with `return_intermediates=True`.
- Fixed `octformer-lg` stem channels, the model could not run a forward pass.
- Fixed `reset_classifier` ignoring `global_pool` for PVCNN and PVCNN2.
- Fixed Point-MAE and Point-M2AE segmentation `forward_head` returning dense logits but packed `pre_logits` features.
- Added source links to classes and functions in the docs.

## 0.0.2 (2026-09-16)

- Pinned torch version to 2.10 in the CI to match local development.
- Updated pypi package URLs metadata, README documentation with better CI badges.
- Removed unlinked tutorials from the docs for future releases.
- Fixed `decimate_indices` such that when a generator is provided, it is reseeded for each sample.
- Updated tutorials docs summaries to better highlight the cards.
- Updated examples scripts to auto adjust number of classes based on specified dataset.
- Added tests in CI for all Python versions supported by the project (3.10-3.13).

## 0.0.1 (2026-08-29)

Initial release: a timm-style `create_model` factory and pretrained-weight registry covering
classification, segmentation, detection, self-supervised, and generative point cloud models,
built on packed PyG-style batches. Ships datasets with disk caching, MONAI-style dict transforms,
tiling and sliding-window inferers, optional PyTorch Lightning modules, and one training and one benchmark
script per model under `examples/`.
