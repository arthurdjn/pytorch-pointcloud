from typing import Callable, Dict

import pytest
import torch
from torch import Tensor, nn

from torch_pointcloud.models.spunet import SparseUNetEncoder, SparseUNetSegmentation
from torch_pointcloud.utils.imports import _CUDA_AVAILABLE, _SPCONV_AVAILABLE

# See: https://docs.pytest.org/en/stable/how-to/skipping.html#summary
pytestmark = pytest.mark.skipif(not _SPCONV_AVAILABLE, reason="spconv is not installed")
spconv = pytest.importorskip("spconv.pytorch")


@pytest.fixture
def data() -> Dict[str, Tensor]:
    torch.manual_seed(42)
    lengths = torch.tensor([256, 512])
    pos_grid = torch.randint(0, 64, (int(lengths.sum()), 3))
    x = torch.randn(int(lengths.sum()), 6)
    batch = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
    return dict(x=x, pos_grid=pos_grid, batch=batch)


@pytest.fixture
def model_seg(spconv_to_device: Callable[[nn.Module, str], None]) -> SparseUNetSegmentation:
    model = SparseUNetSegmentation(
        in_channels=6,
        num_classes=10,
        stem_channels=16,
        encoder_channels=(16, 32, 64, 128),
        decoder_channels=(64, 32, 16, 16),
        encoder_depths=(1, 1, 1, 1),
        decoder_depths=(1, 1, 1, 1),
        stem_kernel_size=5,
        kernel_size=3,
        spatial_padding=64,
        act="relu",
        act_kwargs=None,
        norm="batch_norm",
        norm_kwargs=None,
    )
    spconv_to_device(model, "cpu")
    return model


def test_spunet_segmentation_forward(model_seg: SparseUNetSegmentation, data: Dict[str, Tensor]) -> None:
    logits = model_seg(data["x"], data["pos_grid"], data["batch"])
    assert logits.shape == (data["pos_grid"].shape[0], model_seg.num_classes)


def test_spunet_segmentation_reset_classifier(
    model_seg: SparseUNetSegmentation,
    data: Dict[str, Tensor],
    spconv_to_device: Callable[[nn.Module, str], None],
) -> None:
    model_seg.reset_classifier(num_classes=42)
    spconv_to_device(model_seg, "cpu")
    logits = model_seg(data["x"], data["pos_grid"], data["batch"])
    assert logits.shape == (data["pos_grid"].shape[0], 42)


def test_spunet_reset_classifier_initializes_head(model_seg: SparseUNetSegmentation) -> None:
    model_seg.reset_classifier(num_classes=42)
    head = model_seg.head
    assert isinstance(head, spconv.SubMConv3d)
    assert head.bias is not None
    assert torch.all(head.bias == 0)
    assert head.weight.std().item() < 0.05


def test_spunet_segmentation_forward_features_decoder_head(
    model_seg: SparseUNetSegmentation,
    data: Dict[str, Tensor],
) -> None:
    sparse_x, skips = model_seg.forward_features(data["x"], data["pos_grid"], data["batch"], return_intermediates=True)
    assert len(skips) > 0
    sparse_x = model_seg.forward_decoder(sparse_x, skips)
    logits = model_seg.forward_head(sparse_x)
    assert logits.shape == (data["pos_grid"].shape[0], model_seg.num_classes)


def test_spunet_decoder_returns_the_stage_outputs(model_seg: SparseUNetSegmentation, data: Dict[str, Tensor]) -> None:
    sparse_x, skips = model_seg.forward_features(data["x"], data["pos_grid"], data["batch"], return_intermediates=True)
    out, stages = model_seg.decoder(sparse_x, skips, return_intermediates=True)
    assert [stage["x"].shape[1] for stage in stages] == list(model_seg.decoder_channels[:-1])
    assert [stage["pos_grid"].shape[0] for stage in stages] == [skip["x"].shape[0] for skip in skips[:0:-1]]
    assert stages[-1]["batch"].shape[0] == stages[-1]["x"].shape[0]
    assert out.features.shape == (data["pos_grid"].shape[0], model_seg.decoder_channels[-1])


def test_spunet_forward_head_pre_logits(model_seg: SparseUNetSegmentation, data: Dict[str, Tensor]) -> None:
    sparse_x, skips = model_seg.forward_features(data["x"], data["pos_grid"], data["batch"], return_intermediates=True)
    sparse_x = model_seg.forward_decoder(sparse_x, skips)
    feats = model_seg.forward_head(sparse_x, pre_logits=True)
    assert torch.equal(feats, sparse_x.features)
    assert feats.shape[1] == model_seg.decoder_channels[-1]


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA not available")
@pytest.mark.parametrize(
    "dtype", [pytest.param(torch.float16, id="float16"), pytest.param(torch.bfloat16, id="bfloat16")]
)
def test_spunet_segmentation_inference_under_autocast(data: Dict[str, Tensor], dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    model = SparseUNetSegmentation(
        in_channels=6,
        num_classes=10,
        stem_channels=16,
        encoder_channels=(16, 32),
        decoder_channels=(16, 16),
        encoder_depths=(1, 1),
        decoder_depths=(1, 1),
    )
    model.cuda().eval()
    inputs = [data[key].cuda() for key in ("x", "pos_grid", "batch")]
    with torch.no_grad():
        expected = model(*inputs)
        with torch.autocast("cuda", dtype=dtype):
            logits = model(*inputs)
    assert (logits.float() - expected).abs().mean() < 0.02 * expected.abs().mean()


def test_sparse_unet_encoder_rejects_mismatched_down_channels() -> None:
    with pytest.raises(ValueError, match="`down_channels` and `channels` must have the same length"):
        SparseUNetEncoder(in_channels=3, channels=(8, 16), depths=(1, 1), down_channels=(8,))
