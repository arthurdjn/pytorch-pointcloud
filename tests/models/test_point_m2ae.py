import pytest
import torch
from torch_geometric.nn import MLP

from torch_pointcloud.layers import PointPatchEmbed
from torch_pointcloud.models import point_m2ae
from torch_pointcloud.models.point_m2ae import (
    HierarchicalEncoder,
    HierarchicalEncoderMAE,
    PointM2AEClassification,
    PointM2AEPartSegmentation,
    PointM2AEPretraining,
    local_attention_mask,
    multi_scale_group,
)
from torch_pointcloud.ops.masking import random_mask
from torch_pointcloud.utils.imports import (
    _PYG_LIB_AVAILABLE,
)

pytestmark = [
    pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed"),
]

NUM_GROUPS = (512, 256, 64)
GROUP_SIZES = (16, 8, 8)


def _packed(batch_size: int, num_points: int) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.randn(batch_size * num_points, 3)
    batch = torch.arange(batch_size).repeat_interleave(num_points)
    return pos, batch


def test_multi_scale_group_shapes() -> None:
    pos, batch = _packed(2, 1024)
    neighborhoods, centers, idxs = multi_scale_group(pos, batch, NUM_GROUPS, GROUP_SIZES)
    assert [tuple(c.shape) for c in centers] == [(2, 512, 3), (2, 256, 3), (2, 64, 3)]
    assert [tuple(n.shape) for n in neighborhoods] == [(2, 512, 16, 3), (2, 256, 8, 3), (2, 64, 8, 3)]
    assert int(idxs[1].max()) < 2 * 512
    assert int(idxs[2].max()) < 2 * 256


def test_hierarchical_encoder_basic() -> None:
    model = HierarchicalEncoder(
        encoder_depths=(5, 5, 5),
        encoder_dims=(96, 192, 384),
        local_radius=(0.32, 0.64, 1.28),
        num_heads=6,
        drop_path=0.1,
        with_norms=True,
    )
    pos, batch = _packed(2, 1024)
    neighborhoods, centers, idxs = multi_scale_group(pos, batch, NUM_GROUPS, GROUP_SIZES)

    out = model(neighborhoods, centers, idxs)
    assert out.shape == (2, 64, 384)

    stages = model(neighborhoods, centers, idxs, return_stages=True)
    assert [tuple(s.shape) for s in stages] == [(2, 512, 96), (2, 256, 192), (2, 64, 384)]


def test_hierarchical_encoder_custom_token_channels() -> None:
    model = HierarchicalEncoder(
        encoder_depths=(1, 1),
        encoder_dims=(64, 128),
        local_radius=(0.32, 0.64),
        num_heads=4,
        token_local_channels=(32, 48),
        token_global_channels=(96,),
    )
    embed_0, embed_1 = model.token_embed[0], model.token_embed[1]
    assert isinstance(embed_0, PointPatchEmbed) and isinstance(embed_1, PointPatchEmbed)
    assert embed_0.local_mlp.channel_list == [3, 32, 48]
    assert embed_0.global_mlp.channel_list == [96, 96, 64]
    assert embed_1.local_mlp.channel_list == [64, 64, 64]
    assert embed_1.global_mlp.channel_list == [128, 128, 128]

    pos, batch = _packed(2, 1024)
    neighborhoods, centers, idxs = multi_scale_group(pos, batch, (512, 128), (16, 8))
    out = model(neighborhoods, centers, idxs)
    assert out.shape == (2, 128, 128)


def test_hierarchical_encoder_masks_each_stage_with_its_own_centers(monkeypatch: pytest.MonkeyPatch) -> None:
    model = HierarchicalEncoder(
        encoder_depths=(1, 1),
        encoder_dims=(32, 64),
        local_radius=(0.5, 0.5),
        num_heads=4,
        token_local_channels=(16, 32),
        token_global_channels=(32,),
    )
    model.eval()
    torch.manual_seed(0)
    pos, batch = _packed(2, 256)
    neighborhoods, centers, idxs = multi_scale_group(pos, batch, (64, 64), (8, 8))
    centers[1] = torch.randn_like(centers[1])
    masks: list[torch.Tensor] = []

    def recording_mask(mask: torch.Tensor) -> torch.Tensor:
        masks.append(mask)
        return local_attention_mask(mask)

    monkeypatch.setattr(point_m2ae, "local_attention_mask", recording_mask)
    model(neighborhoods, centers, idxs)

    assert len(masks) == 2
    for mask, center in zip(masks, centers):
        assert torch.equal(mask.bool(), torch.cdist(center, center) >= 0.5)


def test_point_m2ae_classification_modelnet() -> None:
    model = PointM2AEClassification(
        in_channels=0,
        num_classes=40,
        group_sizes=(16, 8, 8),
        num_groups=(512, 256, 64),
        encoder_depths=(5, 5, 5),
        encoder_dims=(96, 192, 384),
        local_radius=(0.32, 0.64, 1.28),
        num_heads=6,
        drop_path=0.1,
        concat_pooling=False,
        dropout=0.5,
        head_channels=(256, 256),
    )
    pos, batch = _packed(2, 1024)
    out = model(None, pos, batch)
    assert out.shape == (2, 40)


def test_point_m2ae_classification_scanobjectnn_concat_pooling() -> None:
    model = PointM2AEClassification(
        in_channels=0,
        num_classes=15,
        group_sizes=(32, 16, 16),
        num_groups=(512, 256, 64),
        encoder_depths=(5, 5, 5),
        encoder_dims=(96, 192, 384),
        local_radius=(0.32, 0.64, 1.28),
        num_heads=6,
        drop_path=0.1,
        concat_pooling=True,
        dropout=0.5,
        head_channels=(256, 256),
    )
    pos, batch = _packed(2, 2048)
    out = model(None, pos, batch)
    assert out.shape == (2, 15)


def test_point_m2ae_classification_num_classes_zero_returns_features() -> None:
    model = PointM2AEClassification(
        in_channels=0,
        num_classes=0,
        group_sizes=(8, 4, 4),
        num_groups=(32, 16, 8),
        encoder_depths=(1, 1, 1),
        encoder_dims=(32, 48, 64),
        local_radius=(0.32, 0.64, 1.28),
        num_heads=2,
    )
    assert isinstance(model.head, torch.nn.Identity)
    pos, batch = _packed(2, 256)
    out = model(None, pos, batch)
    assert out.shape == (2, model.feat_dim)


def test_point_m2ae_classification_reset_classifier() -> None:
    model = PointM2AEClassification(
        in_channels=0,
        num_classes=15,
        encoder_depths=(1, 1, 1),
        encoder_dims=(32, 48, 64),
        concat_pooling=True,
        head_channels=(256, 256),
    )
    assert model.head.channel_list == [128, 256, 256, 15]
    model.reset_classifier(7)
    assert model.head.channel_list == [128, 256, 256, 7]
    with pytest.raises(ValueError, match="global_pool"):
        model.reset_classifier(7, global_pool="mean")


def test_point_m2ae_classification_reset_classifier_zero() -> None:
    model = PointM2AEClassification(
        in_channels=0,
        num_classes=15,
        encoder_depths=(1, 1, 1),
        encoder_dims=(32, 48, 64),
    )
    model.reset_classifier(0)
    assert isinstance(model.head, torch.nn.Identity)


def test_point_m2ae_segmentation_basic() -> None:
    model = PointM2AEPartSegmentation(
        in_channels=0,
        num_classes=50,
        num_categories=16,
        group_sizes=(16, 8, 8),
        num_groups=(512, 256, 64),
        encoder_depths=(5, 5, 5),
        encoder_dims=(96, 192, 384),
        local_radius=(0.32, 0.64, 1.28),
        num_heads=6,
    )
    pos, batch = _packed(2, 2048)
    category = torch.nn.functional.one_hot(torch.tensor([0, 3]), 16).float()
    out = model(None, pos, batch, category)
    assert out.shape == (2 * 2048, 50)


def test_point_m2ae_segmentation_reset_classifier() -> None:
    model = PointM2AEPartSegmentation(
        in_channels=0,
        num_classes=50,
        num_categories=16,
        encoder_depths=(1, 1, 1),
        encoder_dims=(32, 48, 64),
    )
    model.reset_classifier(13)
    assert isinstance(model.head, MLP)
    assert model.head.channel_list[-1] == 13


def test_point_m2ae_segmentation_reset_classifier_zero() -> None:
    model = PointM2AEPartSegmentation(
        in_channels=0,
        num_classes=50,
        num_categories=16,
        encoder_depths=(1, 1, 1),
        encoder_dims=(32, 48, 64),
    )
    model.reset_classifier(0)
    assert isinstance(model.head, torch.nn.Identity)


@pytest.mark.parametrize("dtype", [pytest.param(torch.int64, id="int64"), pytest.param(torch.int32, id="int32")])
def test_point_m2ae_segmentation_takes_clouds_of_different_sizes(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    model = PointM2AEPartSegmentation(
        in_channels=0,
        num_classes=5,
        num_categories=16,
        group_sizes=(8, 4, 4),
        num_groups=(32, 16, 8),
        encoder_depths=(1, 1, 1),
        encoder_dims=(32, 48, 64),
        local_radius=(0.32, 0.64, 1.28),
        num_heads=2,
    )
    model.eval()
    pos = torch.randn(160, 3)
    batch = torch.tensor([0] * 100 + [1] * 60, dtype=dtype)
    category = torch.nn.functional.one_hot(torch.tensor([0, 3]), 16).float()

    with torch.no_grad():
        out = model(None, pos, batch, category)
        alone = [model(None, pos[batch == i], batch[batch == i] * 0, category[i : i + 1]) for i in range(2)]
    torch.testing.assert_close(out, torch.cat(alone), atol=1e-5, rtol=1e-5)


def test_point_m2ae_segmentation_forward_head_pre_logits() -> None:
    model = PointM2AEPartSegmentation(
        in_channels=0,
        num_classes=50,
        num_categories=16,
        group_sizes=(16, 8, 8),
        num_groups=(512, 256, 64),
        encoder_depths=(5, 5, 5),
        encoder_dims=(96, 192, 384),
        local_radius=(0.32, 0.64, 1.28),
        num_heads=6,
    )
    model.eval()
    pos, batch = _packed(2, 2048)
    category = torch.nn.functional.one_hot(torch.tensor([0, 3]), 16).float()
    with torch.no_grad():
        x_vis_list, centers = model.forward_features(None, pos, batch)
        feat = model.forward_decoder(x_vis_list, centers, pos, batch, category)
        pre = model.forward_head(feat, pre_logits=True)
    assert pre.shape == (2 * 2048, 3 * 1024 * 2 + 64)


def _mae_encoder() -> HierarchicalEncoderMAE:
    return HierarchicalEncoderMAE(
        encoder_depths=(1, 1, 1),
        encoder_dims=(24, 48, 96),
        num_heads=4,
        mask_ratio=0.75,
    )


def test_hierarchical_encoder_mae_shows_the_neighbors_of_the_visible_tokens() -> None:
    torch.manual_seed(0)
    pos, batch = _packed(2, 256)
    neighborhoods, centers, idxs = multi_scale_group(pos, batch, (32, 16, 8), (8, 4, 2))
    top = torch.tensor([[True] * 6 + [False] * 2, [False] * 2 + [True] * 6])

    _, _, masks = _mae_encoder().eval()(neighborhoods, centers, idxs, bool_masked_pos_top=top)

    for stage in (1, 2):
        neighbors = idxs[stage].reshape(masks[stage].numel(), -1)
        visible = neighbors[~masks[stage].flatten()].unique()
        assert torch.equal((~masks[stage - 1]).flatten().nonzero().flatten(), visible)


def test_hierarchical_encoder_mae_ignores_the_padding() -> None:
    torch.manual_seed(0)
    encoder = _mae_encoder().eval()
    pos, batch = _packed(4, 256)
    pos = pos * 0.2
    top = random_mask(4, 8, 0.75)

    def encode(clouds: list[int]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        index = torch.cat([(batch == i).nonzero().flatten() for i in clouds])
        packed = torch.arange(len(clouds)).repeat_interleave(256)
        groups = multi_scale_group(pos[index], packed, (32, 16, 8), (8, 4, 2))
        x, visible, _ = encoder(*groups, bool_masked_pos_top=top[clouds])
        return x, visible

    x, visible = encode([0, 1, 2, 3])
    assert not visible[0].all()
    for i in range(4):
        x_alone, visible_alone = encode([i])
        for stage in range(3):
            torch.testing.assert_close(
                x[stage][i][visible[stage][i]], x_alone[stage][0][visible_alone[stage][0]], atol=1e-5, rtol=1e-4
            )


def test_hierarchical_encoder_mae_is_finite_in_half_precision() -> None:
    torch.manual_seed(0)
    encoder = _mae_encoder().eval().half()
    neighborhoods, centers, idxs = multi_scale_group(*_packed(4, 256), (32, 16, 8), (8, 4, 2))

    x, visible, _ = encoder(
        [n.half() for n in neighborhoods],
        [c.half() for c in centers],
        idxs,
        bool_masked_pos_top=random_mask(4, 8, 0.75),
    )

    assert not visible[0].all()
    assert all(torch.isfinite(stage).all() for stage in x)


def test_point_m2ae_mae_basic() -> None:
    model = PointM2AEPretraining(
        in_channels=0,
        group_sizes=(16, 8, 8),
        num_groups=(512, 256, 64),
        mask_ratio=0.8,
        encoder_depths=(5, 5, 5),
        encoder_dims=(96, 192, 384),
        local_radius=(0.32, 0.64, 1.28),
        decoder_depths=(1, 1),
        decoder_dims=(384, 192),
        decoder_up_blocks=(1, 1),
        num_heads=6,
        drop_path=0.1,
    )
    pos, batch = _packed(2, 2048)
    pred, target, pred_batch, target_batch = model(None, pos, batch)
    assert pred.shape == (pred_batch.shape[0], 3) and target.shape == (target_batch.shape[0], 3)
    assert pred_batch.max() == target_batch.max()
    assert pred_batch.shape[0] // target_batch.shape[0] == model.group_sizes[0] // model.group_sizes[1]


@pytest.mark.parametrize(
    "mask_ratio",
    [
        pytest.param(0.0, id="zero"),
        pytest.param(1.0, id="one"),
        pytest.param(-0.1, id="negative"),
    ],
)
def test_point_m2ae_mae_invalid_mask_ratio_raises(mask_ratio: float) -> None:
    with pytest.raises(ValueError, match="mask_ratio"):
        PointM2AEPretraining(
            in_channels=0,
            encoder_depths=(1, 1, 1),
            encoder_dims=(32, 48, 64),
            mask_ratio=mask_ratio,
        )


def test_point_m2ae_classification_accepts_features() -> None:
    in_channels = 3
    model = PointM2AEClassification(
        in_channels=in_channels,
        num_classes=40,
        group_sizes=(16, 8, 8),
        num_groups=(512, 256, 64),
        encoder_depths=(1, 1, 1),
        encoder_dims=(96, 192, 384),
        local_radius=(0.32, 0.64, 1.28),
        num_heads=6,
    )
    model.eval()
    embed = model.h_encoder.token_embed[0]
    assert isinstance(embed, PointPatchEmbed)
    assert embed.local_mlp.channel_list[0] == 3 + in_channels
    pos, batch = _packed(2, 1024)
    x_a = torch.randn(pos.size(0), in_channels)
    x_b = torch.randn(pos.size(0), in_channels)

    out_a = model(x_a, pos, batch)
    out_b = model(x_b, pos, batch)
    assert out_a.shape == (2, 40)
    assert not torch.allclose(out_a, out_b)


def test_point_m2ae_segmentation_accepts_features() -> None:
    in_channels = 3
    model = PointM2AEPartSegmentation(
        in_channels=in_channels,
        num_classes=50,
        num_categories=16,
        group_sizes=(16, 8, 8),
        num_groups=(512, 256, 64),
        encoder_depths=(1, 1, 1),
        encoder_dims=(96, 192, 384),
        local_radius=(0.32, 0.64, 1.28),
        num_heads=6,
    )
    model.eval()
    embed = model.h_encoder.token_embed[0]
    assert isinstance(embed, PointPatchEmbed)
    assert embed.local_mlp.channel_list[0] == 3 + in_channels
    pos, batch = _packed(2, 2048)
    category = torch.nn.functional.one_hot(torch.tensor([0, 3]), 16).float()
    x_a = torch.randn(pos.size(0), in_channels)
    x_b = torch.randn(pos.size(0), in_channels)

    out_a = model(x_a, pos, batch, category)
    out_b = model(x_b, pos, batch, category)
    assert out_a.shape == (2 * 2048, 50)
    assert not torch.allclose(out_a, out_b)


@pytest.mark.parametrize(
    "dtype",
    [pytest.param(torch.bfloat16, id="autocast-bfloat16"), pytest.param(torch.float64, id="float64")],
)
def test_point_m2ae_mae_runs_in_other_precisions(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    model = PointM2AEPretraining(
        in_channels=0,
        group_sizes=(8, 4, 4),
        num_groups=(32, 16, 8),
        encoder_depths=(1, 1, 1),
        encoder_dims=(24, 48, 96),
        decoder_depths=(1, 1),
        decoder_dims=(96, 48),
        num_heads=4,
    )
    pos, batch = _packed(2, 200)
    if dtype == torch.float64:
        pred, target, _, _ = model.double()(None, pos.double(), batch)
        assert pred.dtype == target.dtype == torch.float64
    else:
        with torch.autocast("cpu", dtype=dtype):
            pred, target, _, _ = model(None, pos, batch)
    assert pred.shape[1] == target.shape[1] == 3
    assert pred.isfinite().all() and target.isfinite().all()
