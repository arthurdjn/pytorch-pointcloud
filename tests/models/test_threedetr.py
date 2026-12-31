from typing import Any, Dict

import pytest
import torch
from torch import Tensor

from torch_pointcloud.layers import PositionEmbeddingFourier
from torch_pointcloud.models import create_model, list_models
from torch_pointcloud.models.threedetr import PositionEmbeddingFourier as FormerPositionEmbeddingFourier
from torch_pointcloud.models.threedetr import ThreeDETRDetection, ThreeDETROutput
from torch_pointcloud.utils.imports import _PYG_LIB_AVAILABLE

pytestmark = [
    pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed"),
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _small_threedetr(**overrides: Any) -> ThreeDETRDetection:
    kwargs: Dict[str, Any] = dict(
        in_channels=0,
        num_classes=5,
        num_heading_bins=1,
        num_queries=16,
        preencoder_num_points=128,
        encoder_type="vanilla",
        encoder_embed_dim=32,
        encoder_num_heads=2,
        encoder_feedforward_channels=64,
        encoder_depth=2,
        decoder_embed_dim=32,
        decoder_num_heads=2,
        decoder_feedforward_channels=64,
        decoder_depth=2,
    )
    kwargs.update(overrides)
    return ThreeDETRDetection(**kwargs)


def _make_inputs(n_per_scene: int = 1024, batch_size: int = 2) -> Dict[str, Tensor]:
    """Two scenes of `n_per_scene` points each (>= the tokenizer's `preencoder_num_points`)."""
    torch.manual_seed(0)
    n = n_per_scene * batch_size
    pos = torch.rand(n, 3) * 4.0
    batch = torch.arange(batch_size).repeat_interleave(n_per_scene)
    return {"pos": pos.to(DEVICE), "batch": batch.to(DEVICE)}


def _assert_output_shapes(out: ThreeDETROutput, batch_size: int, num_queries: int, num_classes: int, nb: int) -> None:
    assert out["sem_cls_logits"].shape == (batch_size, num_queries, num_classes + 1)
    assert out["center_unnormalized"].shape == (batch_size, num_queries, 3)
    assert out["size_unnormalized"].shape == (batch_size, num_queries, 3)
    assert out["angle_logits"].shape == (batch_size, num_queries, nb)
    assert out["angle_continuous"].shape == (batch_size, num_queries)
    assert out["objectness_prob"].shape == (batch_size, num_queries)
    assert out["sem_cls_prob"].shape == (batch_size, num_queries, num_classes)


def test_threedetr_vanilla_forward_shapes() -> None:
    model = _small_threedetr().to(DEVICE).eval()
    data = _make_inputs()
    with torch.no_grad():
        out = model(None, data["pos"], data["batch"])
        _, enc_features = model.forward_features(None, data["pos"], data["batch"])
    assert enc_features.shape[-1] == model.num_features
    _assert_output_shapes(out, batch_size=2, num_queries=16, num_classes=5, nb=1)
    assert torch.isfinite(out["center_unnormalized"]).all()


def test_threedetr_planar_cloud_is_finite() -> None:
    model = _small_threedetr().eval()
    pos = torch.rand(256, 3)
    pos[:, 2] = 0.0
    with torch.no_grad():
        out = model(None, pos, torch.zeros(256, dtype=torch.long))
    assert all(torch.isfinite(value).all() for value in out.values())


def test_threedetr_masked_forward_shapes() -> None:
    # 3DETR-m halves the token count via one interim downsampling; 12 oriented heading bins.
    model = _small_threedetr(encoder_type="masked", num_heading_bins=12).to(DEVICE).eval()
    data = _make_inputs()
    with torch.no_grad():
        out = model(None, data["pos"], data["batch"])
    _assert_output_shapes(out, batch_size=2, num_queries=16, num_classes=5, nb=12)


def test_threedetr_decode_packed_detections() -> None:
    model = _small_threedetr().to(DEVICE).eval()
    data = _make_inputs()
    with torch.no_grad():
        out = model(None, data["pos"], data["batch"])
        det = model.decode(out)
    for key in ("boxes", "scores", "labels", "batch"):
        assert key in det
    n = det["boxes"].shape[0]
    assert det["boxes"].shape == (n, 7)
    assert det["scores"].shape == (n,)
    assert det["labels"].shape == (n,)
    assert det["batch"].shape == (n,)
    assert set(det["batch"].tolist()) <= {0, 1}
    assert det["labels"].max() < model.num_classes if n else True


def test_threedetr_decode_negates_native_heading() -> None:
    """`decode` returns counter-clockwise headings: the negated `angle_continuous`; all else is unchanged."""
    torch.manual_seed(0)
    model = _small_threedetr(num_heading_bins=12).eval()
    b, q, nb = 2, 16, 12
    out: ThreeDETROutput = {
        "sem_cls_logits": torch.randn(b, q, 6),
        "center_unnormalized": torch.randn(b, q, 3),
        "size_unnormalized": torch.rand(b, q, 3) + 0.5,
        "angle_logits": torch.randn(b, q, nb),
        "angle_residual": torch.randn(b, q, nb) * 0.2,
        "angle_continuous": torch.rand(b, q) * 6 - 3,
        "objectness_prob": torch.rand(b, q),
        "sem_cls_prob": torch.rand(b, q, 5),
    }
    det = model.decode(out)
    assert torch.equal(det["boxes"][:, 6], -out["angle_continuous"].reshape(-1))
    assert torch.equal(det["boxes"][:, :3], out["center_unnormalized"].reshape(-1, 3))
    assert torch.equal(det["boxes"][:, 3:6], out["size_unnormalized"].reshape(-1, 3))
    assert torch.equal(det["scores"], out["objectness_prob"].reshape(-1))
    assert torch.equal(det["labels"], out["sem_cls_prob"].argmax(-1).reshape(-1))


def test_threedetr_reset_classifier() -> None:
    model = _small_threedetr().eval()
    model.reset_classifier(num_classes=9)
    assert model.num_classes == 9
    model = model.to(DEVICE)
    data = _make_inputs()
    with torch.no_grad():
        out = model(None, data["pos"], data["batch"])
    assert out["sem_cls_logits"].shape[-1] == 10
    assert out["sem_cls_prob"].shape[-1] == 9


def test_threedetr_position_embedding_fourier_keeps_the_former_layout() -> None:
    """The deprecated alias takes `(B, N, 3)` positions with `(B, 3)` corners and returns `(B, d, N)`."""
    pos = torch.rand(2, 5, 3)
    lo, hi = pos.amin(dim=1), pos.amax(dim=1)

    with pytest.warns(FutureWarning, match="layers.PositionEmbeddingFourier"):
        former = FormerPositionEmbeddingFourier(d_pos=8, d_in=3)
    embed = PositionEmbeddingFourier(8)
    embed.load_state_dict(former.state_dict())

    assert torch.equal(former(pos, (lo, hi)), embed(pos, (lo[:, None], hi[:, None])).transpose(1, 2))


def test_threedetr_bad_encoder_type() -> None:
    with pytest.raises(ValueError, match="encoder_type"):
        _small_threedetr(encoder_type="bogus")


def test_threedetr_registered_variants() -> None:
    names = list_models("3detr*", task="detection")
    assert "3detr-m.scannet.fair" in names
    assert "3detr.scannet.fair" in names
    assert "3detr.sunrgbd.fair" in names


def test_threedetr_create_model_no_pretrained() -> None:
    model = create_model("3detr.sunrgbd.fair", task="detection")
    assert isinstance(model, ThreeDETRDetection)
    assert model.num_classes == 10
    assert model.num_heading_bins == 12
    assert model.num_queries == 128
    assert model.encoder_type == "vanilla"


def test_threedetr_masked_variant_config() -> None:
    model = create_model("3detr-m.scannet.fair", task="detection")
    assert isinstance(model, ThreeDETRDetection)
    assert model.encoder_type == "masked"
    assert model.num_classes == 18
    assert model.num_heading_bins == 1


@pytest.mark.pretrained
def test_threedetr_pretrained_smoke() -> None:
    model = create_model("3detr-m.scannet.fair", task="detection", pretrained=True).to(DEVICE).eval()
    assert isinstance(model, ThreeDETRDetection)
    torch.manual_seed(0)
    pos = (torch.rand(40000, 3, device=DEVICE) * 4.0).contiguous()
    batch = torch.zeros(40000, dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        out = model(None, pos, batch)
        det = model.decode(out)
    assert out["center_unnormalized"].shape == (1, 256, 3)
    assert torch.isfinite(out["sem_cls_logits"]).all()
    assert det["boxes"].shape[1] == 7
