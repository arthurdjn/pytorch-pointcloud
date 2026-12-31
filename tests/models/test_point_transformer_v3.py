from typing import Dict, List, Tuple

import pytest
import torch
from torch import Tensor, nn

from torch_pointcloud.layers.dropouts import DropPath
from torch_pointcloud.models import model_info
from torch_pointcloud.models.point_transformer_v3 import (
    PointTransformerV3Classification,
    PointTransformerV3Decoder,
    PointTransformerV3DecoderBlock,
    PointTransformerV3Encoder,
    PointTransformerV3Segmentation,
    encoder_checkpoint_filter_fn,
    joint_checkpoint_filter_fn,
    segmentation_checkpoint_filter_fn,
    serialize,
)
from torch_pointcloud.ops import serialization
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _SPCONV_AVAILABLE

# See: https://docs.pytest.org/en/stable/how-to/skipping.html#summary
pytestmark = pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
requires_cuda = pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is not available")
DEVICE = "cuda" if _CUDA_AVAILABLE else "cpu"


@pytest.fixture
def data() -> Dict[str, Tensor]:
    torch.manual_seed(42)
    lengths = torch.tensor([256, 512])
    pos_grid = torch.randint(0, 64, (int(lengths.sum()), 3))
    x = torch.randn(int(lengths.sum()), 6)
    batch = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
    return dict(
        x=x.to(DEVICE),
        pos_grid=pos_grid.to(DEVICE),
        batch=batch.to(DEVICE),
    )


@pytest.fixture
def model_clf() -> PointTransformerV3Classification:
    return PointTransformerV3Classification(
        in_channels=6,
        num_classes=10,
        serialization_orders=("hilbert", "hilbert-trans"),
        shuffle_serialization_orders=True,
        strides=(2, 2),
        encoder_depths=(1, 1, 1),
        encoder_channels=(16, 32, 64),
        encoder_num_heads=(2, 4, 8),
        encoder_patch_size=(16, 16, 16),
        norm="batch_norm",
        act="gelu",
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        attn_kind="default",
        use_flash_attn=False,
        upcast_attn=False,
        upcast_softmax=False,
        rope_base=10.0,
        dropout=0.0,
        global_pool="max",
        pooling="serialized",
        stem_type="sparse_conv",
        act_kwargs=None,
        norm_kwargs=None,
    ).to(DEVICE)


@pytest.fixture
def model_seg() -> PointTransformerV3Segmentation:
    return PointTransformerV3Segmentation(
        in_channels=6,
        num_classes=10,
        serialization_orders=("hilbert", "hilbert-trans"),
        strides=(2, 2),
        encoder_depths=(1, 1, 1),
        encoder_channels=(16, 32, 64),
        encoder_num_heads=(2, 4, 8),
        encoder_patch_size=(16, 16, 16),
        decoder_depths=(1, 1),
        decoder_channels=(32, 16),
        decoder_num_heads=(4, 2),
        decoder_patch_size=(16, 16),
        norm="batch_norm",
        act="gelu",
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_serialization_orders=True,
        attn_kind="default",
        rope_base=10.0,
        use_flash_attn=False,
        upcast_attn=False,
        upcast_softmax=False,
        dropout=0.0,
        pooling="serialized",
        stem_type="sparse_conv",
        act_kwargs=None,
        norm_kwargs=None,
    ).to(DEVICE)


@pytest.fixture
def model_seg_layer_norm() -> PointTransformerV3Segmentation:
    return PointTransformerV3Segmentation(
        in_channels=6,
        num_classes=10,
        serialization_orders=("hilbert", "hilbert-trans"),
        strides=(2, 2),
        encoder_depths=(1, 1, 1),
        encoder_channels=(16, 32, 64),
        encoder_num_heads=(2, 4, 8),
        encoder_patch_size=(16, 16, 16),
        decoder_depths=(1, 1),
        decoder_channels=(32, 16),
        decoder_num_heads=(4, 2),
        decoder_patch_size=(16, 16),
        norm="layer_norm",
        act="gelu",
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_serialization_orders=True,
        attn_kind="default",
        rope_base=10.0,
        use_flash_attn=False,
        upcast_attn=False,
        upcast_softmax=False,
        dropout=0.0,
        pooling="serialized",
        stem_type="linear",
        act_kwargs=None,
        norm_kwargs=None,
    ).to(DEVICE)


@pytest.fixture
def model_seg_pdnorm() -> PointTransformerV3Segmentation:
    return PointTransformerV3Segmentation(
        in_channels=6,
        num_classes=10,
        strides=(2, 2),
        encoder_depths=(1, 1, 1),
        encoder_channels=(16, 32, 64),
        encoder_num_heads=(2, 4, 8),
        encoder_patch_size=(16, 16, 16),
        decoder_depths=(1, 1),
        decoder_channels=(32, 16),
        decoder_num_heads=(4, 2),
        decoder_patch_size=(16, 16),
        use_flash_attn=False,
        pdnorm_conditions=("ScanNet", "S3DIS"),
    ).to(DEVICE)


@requires_cuda
def test_pt_v3_classification_forward(model_clf: PointTransformerV3Classification, data: Dict[str, Tensor]) -> None:
    logits = model_clf(data["x"], data["pos_grid"], data["batch"])
    assert logits.shape == (int(data["batch"].max()) + 1, model_clf.num_classes)


@requires_cuda
def test_pt_v3_classification_reset_classifier(
    model_clf: PointTransformerV3Classification,
    data: Dict[str, Tensor],
) -> None:
    model_clf.reset_classifier(num_classes=42)
    model_clf.to(DEVICE)
    logits = model_clf(data["x"], data["pos_grid"], data["batch"])
    assert logits.shape == (int(data["batch"].max()) + 1, 42)


@requires_cuda
def test_pt_v3_classification_forward_features_and_head(
    model_clf: PointTransformerV3Classification,
    data: Dict[str, Tensor],
) -> None:
    x, _, batch = model_clf.forward_features(data["x"], data["pos_grid"], data["batch"])
    assert x.shape[0] == batch.shape[0]
    logits = model_clf.forward_head(x, batch)
    assert logits.shape == (int(data["batch"].max()) + 1, model_clf.num_classes)


@requires_cuda
def test_pt_v3_segmentation_forward(model_seg: PointTransformerV3Segmentation, data: Dict[str, Tensor]) -> None:
    logits = model_seg(data["x"], data["pos_grid"], data["batch"])
    assert logits.shape == (data["pos_grid"].shape[0], model_seg.num_classes)


@requires_cuda
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.float16, id="float16"),
        pytest.param(torch.bfloat16, id="bfloat16"),
    ],
)
def test_pt_v3_segmentation_inference_under_autocast(
    dtype: torch.dtype, model_seg: PointTransformerV3Segmentation, data: Dict[str, Tensor]
) -> None:
    """The half-precision pooled features reach the sparse convolutions of the next stage, whose weights are float32."""
    model_seg.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        logits = model_seg(data["x"], data["pos_grid"], data["batch"])
    assert logits.shape == (data["x"].shape[0], 10)
    assert torch.isfinite(logits).all()


@requires_cuda
def test_pt_v3_segmentation_forward_features_decoder_head(
    model_seg: PointTransformerV3Segmentation,
    data: Dict[str, Tensor],
) -> None:
    x, _, _, intermediates = model_seg.forward_features(
        data["x"], data["pos_grid"], data["batch"], return_intermediates=True
    )
    assert len(intermediates) > 0
    x, _, _ = model_seg.forward_decoder(x, intermediates)
    logits = model_seg.forward_head(x)
    assert logits.shape == (data["pos_grid"].shape[0], model_seg.num_classes)


@requires_cuda
def test_pt_v3_segmentation_reset_classifier(
    model_seg: PointTransformerV3Segmentation,
    data: Dict[str, Tensor],
) -> None:
    model_seg.reset_classifier(num_classes=42)
    model_seg.to(DEVICE)
    logits = model_seg(data["x"], data["pos_grid"], data["batch"])
    assert logits.shape == (data["pos_grid"].shape[0], 42)


def test_pt_v3_condition_without_pdnorm_conditions_raises(
    model_seg: PointTransformerV3Segmentation,
    data: Dict[str, Tensor],
) -> None:
    with pytest.raises(ValueError, match="without conditional norms"):
        model_seg(data["x"], data["pos_grid"], data["batch"], condition="ScanNet")


def test_pt_v3_pdnorm_conditions_without_condition_raises(
    model_seg_pdnorm: PointTransformerV3Segmentation,
    data: Dict[str, Tensor],
) -> None:
    with pytest.raises(ValueError, match="pass `condition=`"):
        model_seg_pdnorm(data["x"], data["pos_grid"], data["batch"])


@requires_cuda
def test_pt_v3_pdnorm_forward_with_condition(
    model_seg_pdnorm: PointTransformerV3Segmentation,
    data: Dict[str, Tensor],
) -> None:
    logits = model_seg_pdnorm(data["x"], data["pos_grid"], data["batch"], condition="ScanNet")
    assert logits.shape == (data["pos_grid"].shape[0], model_seg_pdnorm.num_classes)


@requires_cuda
def test_pt_v3_segmentation_grid_pooling_feeds_the_summed_upsampling_to_cpe(data: Dict[str, Tensor]) -> None:
    model = PointTransformerV3Segmentation(
        in_channels=6,
        num_classes=10,
        strides=(2, 2),
        encoder_depths=(1, 1, 1),
        encoder_channels=(16, 32, 64),
        encoder_num_heads=(2, 4, 8),
        encoder_patch_size=(16, 16, 16),
        decoder_depths=(1, 1),
        decoder_channels=(32, 16),
        decoder_num_heads=(4, 2),
        decoder_patch_size=(16, 16),
        use_flash_attn=False,
        pooling="grid",
    ).to(DEVICE)
    assert not any(block.cpe_from_skip for block in model.decoder.blocks)

    logits = model(data["x"], data["pos_grid"], data["batch"])
    assert logits.shape == (data["x"].shape[0], 10)


def test_pt_v3_segmentation_condition_is_keyword_only(
    model_seg_pdnorm: PointTransformerV3Segmentation, data: Dict[str, Tensor]
) -> None:
    with pytest.raises(TypeError, match="positional argument"):
        model_seg_pdnorm(data["x"], data["pos_grid"], data["batch"], None, "ScanNet")


@pytest.mark.parametrize(
    "option",
    [
        pytest.param({"pooling": "gird"}, id="pooling"),
        pytest.param({"stem_type": "Linear"}, id="stem_type"),
    ],
)
def test_pt_v3_encoder_rejects_an_unknown_option(option: Dict[str, str]) -> None:
    with pytest.raises(ValueError, match=next(iter(option))):
        PointTransformerV3Encoder(use_flash_attn=False, **option)  # type: ignore[arg-type]


def test_serialize_is_deprecated() -> None:
    grid = torch.tensor([[0, 0, 0], [1, 2, 3]], dtype=torch.long)
    batch = torch.zeros(2, dtype=torch.long)
    with pytest.warns(FutureWarning, match="will be removed in a future release; use .*ops.serialization.serialize"):
        code, _, _ = serialize(grid, batch, orders=["hilbert"])
    assert torch.equal(code, serialization.serialize(grid, batch, orders=["hilbert"])[0])


@pytest.mark.parametrize(
    "decoder_depths,expected",
    [
        pytest.param((2, 1, 1, 1), [[0.3, 0.225], [0.15], [0.075], [0.0]], id="coarse-heavy"),
        pytest.param((1, 1, 1, 2), [[0.3], [0.225], [0.15], [0.075, 0.0]], id="fine-heavy"),
    ],
)
def test_pt_v3_decoder_drop_path_follows_the_reference_order(
    decoder_depths: Tuple[int, ...],
    expected: List[List[float]],
) -> None:
    """The reference spreads the rates over the stages finest first, each stage in reverse."""
    decoder = PointTransformerV3Decoder(
        encoder_channels=(12, 12, 12, 12, 12),
        decoder_depths=decoder_depths,
        decoder_channels=(12, 12, 12, 12),
        decoder_num_heads=(2, 2, 2, 2),
        decoder_patch_size=(16, 16, 16, 16),
        drop_path=0.3,
        use_flash_attn=False,
    )
    rates = []
    for stage in decoder.blocks:
        assert isinstance(stage, PointTransformerV3DecoderBlock)
        rates.append([b.drop_path.drop_prob if isinstance(b.drop_path, DropPath) else 0.0 for b in stage.blocks])
    assert rates == [pytest.approx(r) for r in expected]


_RELEASED_ENCODER_KEYS = {
    "embedding.mask_token": torch.zeros(1, 4),
    "embedding.stem.linear.weight": torch.ones(4, 2),
    "enc.enc1.block0.mlp.0.fc2.bias": torch.ones(4),
    "enc.enc1.down.norm.0.weight": torch.ones(4),
    "seg_head.weight": torch.ones(3, 4),
}


def test_encoder_checkpoint_filter_fn_keys_a_bare_encoder() -> None:
    filtered = encoder_checkpoint_filter_fn(dict(_RELEASED_ENCODER_KEYS), nn.Linear(2, 4))
    assert sorted(filtered) == [
        "blocks.1.blocks.0.mlp.3.bias",
        "blocks.1.downsample.norm.weight",
        "head.weight",
        "stem.stem.weight",
    ]


def test_encoder_checkpoint_filter_fn_prefixes_a_wrapped_encoder() -> None:
    model = nn.ModuleDict({"encoder": nn.Linear(2, 4), "head": nn.Linear(4, 3)})
    filtered = encoder_checkpoint_filter_fn(dict(_RELEASED_ENCODER_KEYS), model)
    assert sorted(filtered) == [
        "encoder.blocks.1.blocks.0.mlp.3.bias",
        "encoder.blocks.1.downsample.norm.weight",
        "encoder.stem.stem.weight",
        "head.weight",
    ]


_RELEASED_SEGMENTATION_KEYS = {
    "backbone.embedding.stem.linear.weight": torch.ones(4, 6),
    "backbone.enc.enc1.down.norm.0.weight": torch.ones(4),
    "backbone.dec.dec1.up.proj_skip.1.bias": torch.ones(4),
    "backbone.dec.dec0.block0.cpe.0.weight": torch.ones(4, 3, 3, 3, 4),
    "backbone.dec.dec0.block0.attn.qkv.weight": torch.ones(12, 4),
    "seg_head.weight": torch.ones(3, 4),
}
_TRAINING_SEGMENTATION_KEYS = {
    "module.backbone.embedding.stem.conv.weight": torch.ones(4, 3, 3, 3, 6),
    "module.backbone.embedding.stem.norm.running_mean": torch.ones(4),
    "module.backbone.enc.enc1.down.norm.0.weight": torch.ones(4),
    "module.backbone.dec.dec1.up.proj_skip.1.bias": torch.ones(4),
    "module.backbone.dec.dec0.block0.cpe.0.weight": torch.ones(4, 3, 3, 3, 4),
    "module.backbone.dec.dec0.block0.attn.qkv.weight": torch.ones(12, 4),
    "module.seg_head.weight": torch.ones(3, 4),
}


def test_segmentation_checkpoint_filter_fn_numbers_the_decoder_in_execution_order(
    model_seg_layer_norm: PointTransformerV3Segmentation,
) -> None:
    """A released checkpoint of a linear stem, layer-norm model: the decoder stages are reversed and the norms keep
    their names."""
    assert len(model_seg_layer_norm.decoder.blocks) == 2
    filtered = segmentation_checkpoint_filter_fn(dict(_RELEASED_SEGMENTATION_KEYS), model_seg_layer_norm)
    assert sorted(filtered) == [
        "decoder.blocks.0.upsample.norm_skip.bias",
        "decoder.blocks.1.blocks.0.attn.qkv.weight",
        "decoder.blocks.1.blocks.0.cpe_conv.weight",
        "encoder.blocks.1.downsample.norm.weight",
        "encoder.stem.stem.weight",
        "head.weight",
    ]
    assert all(key in model_seg_layer_norm.state_dict() for key in filtered)


def test_segmentation_checkpoint_filter_fn_wraps_the_norms_of_a_batch_norm_training_checkpoint(
    model_seg: PointTransformerV3Segmentation,
) -> None:
    """A distributed training checkpoint of a sparse-conv stem, batch-norm model: the `module.` prefix goes, the
    decoder stages are reversed and the stem, pooling and unpooling norms land under their `module`."""
    assert len(model_seg.decoder.blocks) == 2
    filtered = segmentation_checkpoint_filter_fn(dict(_TRAINING_SEGMENTATION_KEYS), model_seg)
    assert sorted(filtered) == [
        "decoder.blocks.0.upsample.norm_skip.module.bias",
        "decoder.blocks.1.blocks.0.attn.qkv.weight",
        "decoder.blocks.1.blocks.0.cpe_conv.weight",
        "encoder.blocks.1.downsample.norm.module.weight",
        "encoder.stem.norm.module.running_mean",
        "encoder.stem.stem.weight",
        "head.weight",
    ]
    assert all(key in model_seg.state_dict() for key in filtered)


def test_joint_checkpoint_filter_fn_keeps_the_norms_and_the_linear_head_of_one_dataset(
    model_seg: PointTransformerV3Segmentation,
) -> None:
    state_dict = {
        "encoder.stem.stem.weight": torch.zeros(1),
        "encoder.stem.norm.norm.0.module.weight": torch.zeros(1),
        "encoder.stem.norm.norm.1.module.weight": torch.ones(1),
        "decoder.blocks.0.blocks.0.norm1.norm.0.bias": torch.zeros(1),
        "decoder.blocks.0.blocks.0.norm1.norm.1.bias": torch.ones(1),
        "head.layers.0.weight": torch.zeros(1),
        "head.layers.1.weight": torch.ones(1),
    }
    filtered = joint_checkpoint_filter_fn(state_dict, model_seg, dataset_index=1)
    assert filtered == {
        "encoder.stem.stem.weight": torch.zeros(1),
        "encoder.stem.norm.module.weight": torch.ones(1),
        "decoder.blocks.0.blocks.0.norm1.bias": torch.ones(1),
        "head.weight": torch.ones(1),
    }
    assert all(key in model_seg.state_dict() for key in filtered)


def test_joint_checkpoint_filter_fn_head_predicts_the_classes_of_the_cosine_similarity(
    model_seg: PointTransformerV3Segmentation,
) -> None:
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(32, model_seg.num_features, generator=generator)
    bias = torch.randn(32, generator=generator)
    class_embedding = nn.functional.normalize(torch.randn(4 + model_seg.num_classes, 32, generator=generator), dim=1)
    state_dict = {"head.proj.weight": weight, "head.proj.bias": bias, "head.class_embedding": class_embedding}
    head = joint_checkpoint_filter_fn(state_dict, model_seg, dataset_index=1, class_offset=4)
    assert sorted(head) == ["head.bias", "head.weight"]

    x = torch.randn(1000, model_seg.num_features, generator=generator)
    projection = nn.functional.normalize(nn.functional.linear(x, weight, bias), dim=1)
    expected = (projection @ class_embedding[4:].T).argmax(dim=1)
    logits = nn.functional.linear(x, head["head.weight"], head["head.bias"])
    assert torch.equal(logits.argmax(dim=1), expected)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("ptv3-base.nuscenes.pointcept", id="nuscenes"),
        pytest.param("ptv3-base.s3dis-area5.pointcept", id="s3dis-area5"),
        pytest.param("ptv3-base.scannet20.pointcept", id="scannet20"),
        pytest.param("ptv3-base.scannet200.pointcept", id="scannet200"),
        pytest.param("ptv3.dales.jayakumar-pujar", id="dales"),
        pytest.param("ptv3.gridnet-hd.heig-vd-geo", id="gridnet-hd"),
        pytest.param("ptv3-ppt.scannet20.pointcept", id="ppt-scannet20"),
        pytest.param("ptv3-ppt.s3dis-area5.pointcept", id="ppt-s3dis-area5"),
        pytest.param("ptv3-ppt.scannet20.labelmaker", id="labelmaker-scannet20"),
        pytest.param("ptv3-ppt.scannet200.labelmaker", id="labelmaker-scannet200"),
    ],
)
def test_segmentation_registered_transform_runs_without_labels(name: str) -> None:
    """A registered transform runs on a cloud that carries the model inputs and no label, as at inference."""
    transform = model_info(name)["transform"]
    assert transform is not None
    torch.manual_seed(0)
    data = {
        DataKeys.POS: torch.rand(500, 3) * 2.0,
        DataKeys.COLOR: torch.randint(0, 256, (500, 3), dtype=torch.uint8),
        DataKeys.NORMAL: torch.nn.functional.normalize(torch.randn(500, 3), dim=1),
        DataKeys.INTENSITY: torch.rand(500, 1),
        DataKeys.RETURN_NUMBER: torch.randint(1, 4, (500, 1)),
        DataKeys.NUMBER_OF_RETURNS: torch.randint(1, 4, (500, 1)),
    }

    out = transform(data)

    assert DataKeys.SEGMENT not in out
    assert out[DataKeys.X].size(0) == out[DataKeys.POS_GRID].size(0)
    assert out[DataKeys.INVERSE].shape == (500,)


@pytest.mark.parametrize(
    "extent, strides, batch_ids, num_points",
    [
        pytest.param(1, (2, 2), [0, 2], [1, 0, 1], id="no-sample-with-index-one"),
        pytest.param(6, (4, 4), [0, 1], [1, 1], id="stride-larger-than-remaining-depth"),
        pytest.param(6, (4, 4), [0], [1], id="single-sample"),
        pytest.param(8, (2, 2), [0, 1], [8, 8], id="deep-enough-code"),
    ],
)
def test_pt_v3_encoder_serialized_pooling_never_merges_samples(
    extent: int,
    strides: Tuple[int, ...],
    batch_ids: List[int],
    num_points: List[int],
) -> None:
    num_stages = len(strides) + 1
    encoder = PointTransformerV3Encoder(
        in_channels=3,
        strides=strides,
        encoder_depths=(0,) * num_stages,
        encoder_channels=(8,) * num_stages,
        encoder_num_heads=(2,) * num_stages,
        encoder_patch_size=(4,) * num_stages,
        norm="layer_norm",
        stem_type="linear",
    ).eval()
    cells = torch.cartesian_prod(torch.arange(extent), torch.arange(extent), torch.arange(extent))
    pos_grid = cells.repeat(len(batch_ids), 1)
    batch = torch.tensor(batch_ids).repeat_interleave(cells.size(0))

    _, _, pooled_batch = encoder(pos_grid.float(), pos_grid, batch)
    assert pooled_batch.bincount().tolist() == num_points
