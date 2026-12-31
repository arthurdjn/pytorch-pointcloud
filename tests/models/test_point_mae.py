import pytest
import torch
from torch_geometric.nn import MLP

from torch_pointcloud.models import model_info
from torch_pointcloud.models.point_mae import (
    PointMAEClassification,
    PointMAEPartSegmentation,
    PointMAEPretraining,
)
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.imports import (
    _PYG_LIB_AVAILABLE,
)

# See: https://docs.pytest.org/en/stable/how-to/skipping.html#summary
pytestmark = [
    pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed"),
]


def test_point_mae_classification_basic() -> None:
    model = PointMAEClassification(
        in_channels=0,
        num_classes=10,
        embed_dim=384,
        depth=12,
        num_heads=6,
        num_groups=64,
        group_size=32,
        drop_path=0.1,
        dropout=0.5,
        act="gelu",
        spatial_dim=3,
    )
    pos = torch.randn(2048, 3)
    batch = torch.cat([torch.zeros(1024), torch.ones(1024)]).long()

    out = model(None, pos, batch)
    assert out.shape == (2, 10)


def test_point_mae_segmentation_basic() -> None:
    model = PointMAEPartSegmentation(
        in_channels=0,
        num_classes=50,
        num_categories=16,
        embed_dim=384,
        depth=12,
        num_heads=6,
        num_groups=128,
        group_size=32,
        drop_path=0.1,
        dropout=0.5,
        act="gelu",
        spatial_dim=3,
    )
    pos = torch.randn(4096, 3)
    batch = torch.cat([torch.zeros(2048), torch.ones(2048)]).long()
    category = torch.nn.functional.one_hot(torch.tensor([3, 7]), 16).float()

    out = model(None, pos, batch, category)
    assert out.shape == (4096, 50)


def test_point_mae_segmentation_returns_raw_logits() -> None:
    model = PointMAEPartSegmentation(
        in_channels=0,
        num_classes=50,
        num_categories=16,
        embed_dim=384,
        depth=12,
        num_heads=6,
        num_groups=128,
        group_size=32,
    )
    model.eval()
    pos = torch.randn(4096, 3)
    batch = torch.cat([torch.zeros(2048), torch.ones(2048)]).long()
    category = torch.nn.functional.one_hot(torch.tensor([3, 7]), 16).float()

    out = model(None, pos, batch, category)
    prob_mass = out.exp().sum(dim=-1)
    assert not torch.allclose(prob_mass, torch.ones_like(prob_mass), atol=1e-3)


def test_point_mae_segmentation_head_width_follows_embed_dim() -> None:
    model = PointMAEPartSegmentation(
        in_channels=0,
        num_classes=5,
        num_categories=16,
        embed_dim=48,
        depth=12,
        num_heads=2,
        num_groups=8,
        group_size=4,
    )
    model.eval()
    assert isinstance(model.head, MLP)
    assert model.head.channel_list[0] == 1024 + 3 * 48 * 2 + 64
    pos = torch.randn(256, 3)
    batch = torch.cat([torch.zeros(128), torch.ones(128)]).long()
    category = torch.nn.functional.one_hot(torch.tensor([3, 7]), 16).float()

    out = model(None, pos, batch, category)
    assert out.shape == (256, 5)


def test_point_mae_segmentation_takes_clouds_of_different_sizes() -> None:
    torch.manual_seed(0)
    model = PointMAEPartSegmentation(
        in_channels=0, num_classes=5, num_categories=16, embed_dim=48, num_heads=2, num_groups=8, group_size=4
    )
    model.eval()
    pos = torch.randn(160, 3)
    batch = torch.tensor([0] * 100 + [1] * 60)
    category = torch.nn.functional.one_hot(torch.tensor([3, 7]), 16).float()

    with torch.no_grad():
        out = model(None, pos, batch, category)
        alone = [model(None, pos[batch == i], batch[batch == i] * 0, category[i : i + 1]) for i in range(2)]
    torch.testing.assert_close(out, torch.cat(alone), atol=1e-5, rtol=1e-5)


def test_point_mae_classification_num_classes_zero_returns_features() -> None:
    model = PointMAEClassification(
        in_channels=0,
        num_classes=0,
        embed_dim=96,
        depth=2,
        num_heads=2,
        num_groups=16,
        group_size=8,
    )
    assert isinstance(model.head, torch.nn.Identity)
    pos = torch.randn(2048, 3)
    batch = torch.cat([torch.zeros(1024), torch.ones(1024)]).long()
    out = model(None, pos, batch)
    assert out.shape == (2, 2 * model.embed_dim)


def test_point_mae_classification_reset_classifier_rejects_global_pool() -> None:
    model = PointMAEClassification(in_channels=0, num_classes=10, embed_dim=96, depth=2, num_heads=2)
    model.reset_classifier(5)
    assert isinstance(model.head, MLP)
    assert model.head.channel_list[-1] == 5
    with pytest.raises(ValueError, match="global_pool"):
        model.reset_classifier(5, global_pool="mean")


def test_point_mae_masked_autoencoder_basic() -> None:
    model = PointMAEPretraining(
        in_channels=0,
        embed_dim=384,
        encoder_depth=12,
        decoder_depth=4,
        num_heads=6,
        decoder_num_heads=6,
        num_groups=64,
        group_size=32,
        mask_ratio=0.6,
        drop_path=0.1,
        act="gelu",
        spatial_dim=3,
    )
    pos = torch.randn(2048, 3)
    batch = torch.cat([torch.zeros(1024), torch.ones(1024)]).long()
    pred, target, pred_batch, target_batch = model(None, pos, batch)

    assert pred.shape == target.shape == (pred_batch.shape[0], 3)
    assert torch.equal(pred_batch, target_batch)
    assert torch.equal(
        pred_batch, torch.arange(pred_batch.shape[0] // model.group_size).repeat_interleave(model.group_size)
    )


@pytest.mark.parametrize(
    "mask_ratio",
    [
        pytest.param(0.0, id="zero"),
        pytest.param(1.0, id="one"),
        pytest.param(-0.1, id="negative"),
    ],
)
def test_point_mae_masked_autoencoder_invalid_mask_ratio_raises(mask_ratio: float) -> None:
    with pytest.raises(ValueError, match="mask_ratio"):
        PointMAEPretraining(
            in_channels=0,
            embed_dim=48,
            encoder_depth=1,
            decoder_depth=1,
            num_heads=2,
            decoder_num_heads=2,
            num_groups=8,
            group_size=4,
            mask_ratio=mask_ratio,
        )


def test_point_mae_classification_accepts_features() -> None:
    in_channels = 3
    model = PointMAEClassification(
        in_channels=in_channels,
        num_classes=10,
        embed_dim=384,
        depth=2,
        num_heads=6,
        num_groups=64,
        group_size=32,
        act="gelu",
        spatial_dim=3,
    )
    model.eval()
    assert model.encoder.local_mlp.channel_list[0] == 3 + in_channels
    pos = torch.randn(2048, 3)
    batch = torch.cat([torch.zeros(1024), torch.ones(1024)]).long()
    x_a = torch.randn(2048, in_channels)
    x_b = torch.randn(2048, in_channels)

    out_a = model(x_a, pos, batch)
    out_b = model(x_b, pos, batch)
    assert out_a.shape == (2, 10)
    assert not torch.allclose(out_a, out_b)


def test_point_mae_segmentation_accepts_features() -> None:
    in_channels = 3
    model = PointMAEPartSegmentation(
        in_channels=in_channels,
        num_classes=50,
        num_categories=16,
        embed_dim=384,
        depth=12,
        num_heads=6,
        num_groups=128,
        group_size=32,
        act="gelu",
        spatial_dim=3,
    )
    model.eval()
    assert model.encoder.local_mlp.channel_list[0] == 3 + in_channels
    pos = torch.randn(4096, 3)
    batch = torch.cat([torch.zeros(2048), torch.ones(2048)]).long()
    category = torch.nn.functional.one_hot(torch.tensor([3, 7]), 16).float()
    x_a = torch.randn(4096, in_channels)
    x_b = torch.randn(4096, in_channels)

    out_a = model(x_a, pos, batch, category)
    out_b = model(x_b, pos, batch, category)
    assert out_a.shape == (4096, 50)
    assert not torch.allclose(out_a, out_b)


def test_point_mae_segmentation_num_classes_zero_head_is_identity() -> None:
    model = PointMAEPartSegmentation(
        in_channels=0,
        num_classes=0,
        embed_dim=96,
        num_heads=2,
        num_groups=8,
        group_size=4,
    )
    assert isinstance(model.head, torch.nn.Identity)


def test_point_mae_segmentation_validates_fetch_idx_against_depth() -> None:
    with pytest.raises(ValueError, match="fetch_idx"):
        PointMAEPartSegmentation(in_channels=0, num_classes=5, depth=6, embed_dim=96, num_heads=2)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("point-mae-base.modelnet40.yatian-pang", id="point-mae"),
        pytest.param("recon.modelnet40.zekun-qi", id="recon"),
        pytest.param("act.modelnet40.runpei-dong", id="act"),
        pytest.param("pcp-mae.modelnet40.xiangdong-zhang", id="pcp-mae"),
    ],
)
def test_modelnet40_transform_normalizes_the_cloud_before_sampling_it(name: str) -> None:
    torch.manual_seed(0)
    pos = torch.rand(4096, 3) * torch.tensor([3.0, 1.0, 0.5]) + 2.0
    pos[:2048] = pos[:2048] * 0.2
    sample = {DataKeys.POS: pos.clone(), DataKeys.NORMAL: torch.zeros_like(pos)}
    transform = model_info(name)["transform"]
    assert transform is not None
    data = transform(sample)
    centered = pos - pos.mean(dim=0)
    normalized = centered / centered.norm(dim=1).max()
    assert data[DataKeys.POS].shape == (1024, 3)
    assert torch.allclose(data[DataKeys.POS], normalized[data[DataKeys.INDEX]], atol=1e-6)
