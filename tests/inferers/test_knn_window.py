from typing import Any, Callable, Dict, List, Tuple

import pytest
import torch
from torch import Tensor

import torch_pointcloud.transforms as T
from torch_pointcloud.inferers import KNNWindowSegmentationInferer, knn_window_segmentation_inference
from torch_pointcloud.utils.data import DataKeys


def _identity_predictor(num_classes: int) -> Tuple[Callable[[Dict[str, Any]], Tensor], Tensor]:
    """Predictor returning the same logit vector at every point. Easy to verify
    that a weighted-mean window inference collapses to that constant."""
    target = torch.randn(num_classes)

    def predictor(window: Dict[str, Any]) -> Tensor:
        pos_w = window[DataKeys.POS]
        return target.to(pos_w.device).expand(pos_w.size(0), num_classes).contiguous()

    return predictor, target


def test_knn_window_inference_constant_weighted_mean_constant_predictor() -> None:
    """With a constant predictor and equal weights, the weighted-mean output equals the predictor value at every point."""
    torch.manual_seed(0)
    n = 1024
    data: Dict[str, Any] = {
        DataKeys.POS: torch.randn(n, 3) * 5,
        DataKeys.BATCH: torch.zeros(n, dtype=torch.long),
    }
    pred, target = _identity_predictor(num_classes=5)
    out = knn_window_segmentation_inference(
        data,
        predictor=pred,
        roi_num_points=128,
        sw_batch_size=4,
        overlap=0.3,
        mode="constant",
        aggregate="mean",
        seed=42,
    )
    assert out.shape == (n, 5)
    assert torch.allclose(out, target.expand(n, 5), atol=1e-4, rtol=1e-4)


def test_knn_window_inference_gaussian_runs_and_preserves_direction() -> None:
    """Gaussian weighting runs end-to-end and preserves the sign / argmax of a
    constant predictor. Edge-of-window points get exponentially small Gaussian
    weights so the magnitude can scale down near the periphery; we only assert
    sign and argmax preservation, which is what matters for argmax-based metrics.
    """
    torch.manual_seed(0)
    n = 1024
    data: Dict[str, Any] = {
        DataKeys.POS: torch.randn(n, 3) * 5,
        DataKeys.BATCH: torch.zeros(n, dtype=torch.long),
    }
    pred, target = _identity_predictor(num_classes=4)
    out = knn_window_segmentation_inference(
        data,
        predictor=pred,
        roi_num_points=128,
        sw_batch_size=2,
        mode="gaussian",
        sigma_scale=0.125,
        aggregate="mean",
        overlap=0.3,
        seed=7,
    )
    assert (torch.sign(out) == torch.sign(target).expand_as(out)).all()
    assert (out.argmax(dim=1) == int(target.argmax())).all()


def test_knn_window_inference_ema_returns_probabilities() -> None:
    """EMA aggregation accumulates softmax values, so all outputs are non-negative and finite."""
    torch.manual_seed(0)
    n = 512
    data: Dict[str, Any] = {
        DataKeys.POS: torch.randn(n, 3) * 5,
        DataKeys.BATCH: torch.zeros(n, dtype=torch.long),
    }

    def predictor(window: Dict[str, Any]) -> Tensor:
        pos_w = window[DataKeys.POS]
        return torch.randn(pos_w.size(0), 6, device=pos_w.device)

    out = knn_window_segmentation_inference(
        data,
        predictor=predictor,
        roi_num_points=64,
        sw_batch_size=1,
        overlap=0.95,
        mode="constant",
        aggregate="ema",
        ema_smoothing=0.5,
        seed=0,
    )
    assert (out >= 0).all()
    assert torch.isfinite(out).all()


def test_knn_window_inference_propagates_extra_per_point_keys() -> None:
    """Per-point keys in `data` (color, intensity, ...) are sliced to the active
    window automatically so the predictor can use them."""
    torch.manual_seed(0)
    n = 256
    data: Dict[str, Any] = {
        DataKeys.POS: torch.randn(n, 3) * 3,
        DataKeys.COLOR: torch.randn(n, 3),
        DataKeys.BATCH: torch.zeros(n, dtype=torch.long),
        "scene_name": "synthetic",
    }

    def predictor(window: Dict[str, Any]) -> Tensor:
        pos = window[DataKeys.POS]
        color = window[DataKeys.COLOR]
        assert window["scene_name"] == "synthetic"
        return (pos.sum(dim=1, keepdim=True) + color.sum(dim=1, keepdim=True)).expand(-1, 3).contiguous()

    out = knn_window_segmentation_inference(
        data, predictor=predictor, roi_num_points=64, sw_batch_size=2, overlap=0.3, seed=1
    )
    assert out.shape == (n, 3)
    assert torch.isfinite(out).all()


def test_knn_window_inference_validates_args() -> None:
    """Invalid arguments raise the appropriate error before any computation starts."""
    pos = torch.zeros(4, 3)
    batch = torch.zeros(4, dtype=torch.long)

    def fake(_window: Dict[str, Any]) -> Tensor:
        return torch.zeros(4, 2)

    data: Dict[str, Any] = {DataKeys.POS: pos, DataKeys.BATCH: batch}

    with pytest.raises(KeyError, match="pos"):
        knn_window_segmentation_inference({DataKeys.BATCH: batch}, predictor=fake)
    with pytest.raises(KeyError, match="batch"):
        knn_window_segmentation_inference({DataKeys.POS: pos}, predictor=fake)
    with pytest.raises(ValueError, match="`overlap`"):
        knn_window_segmentation_inference(data, predictor=fake, overlap=1.5)
    with pytest.raises(ValueError, match="`overlap`"):
        knn_window_segmentation_inference(data, predictor=fake, overlap=0.0)
    with pytest.raises(ValueError, match="`overlap`"):
        knn_window_segmentation_inference(data, predictor=fake, overlap=1e-4)
    with pytest.raises(ValueError, match="`mode`"):
        knn_window_segmentation_inference(data, predictor=fake, mode="other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="`aggregate`"):
        knn_window_segmentation_inference(data, predictor=fake, aggregate="vote")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="`sw_batch_size`"):
        knn_window_segmentation_inference(data, predictor=fake, sw_batch_size=0)
    with pytest.raises(ValueError, match="`ema_smoothing`"):
        knn_window_segmentation_inference(data, predictor=fake, aggregate="ema", ema_smoothing=1.5)
    with pytest.raises(ValueError, match="aligned to the positions"):
        knn_window_segmentation_inference({**data, DataKeys.BATCH: batch[:2]}, predictor=fake)


def test_knn_window_overlap_zero_raises_before_predicting() -> None:
    """A zero coverage threshold would end the loop before the first window, so it is rejected."""
    torch.manual_seed(0)
    n = 100
    data: Dict[str, Any] = {
        DataKeys.POS: torch.randn(n, 3),
        DataKeys.BATCH: torch.zeros(n, dtype=torch.long),
    }

    def predictor(window: Dict[str, Any]) -> Tensor:
        return torch.zeros(window[DataKeys.POS].size(0), 2)

    with pytest.raises(ValueError, match="`overlap`"):
        KNNWindowSegmentationInferer(roi_num_points=32, overlap=0.0)(data, predictor=predictor)


def test_knn_window_gaussian_small_sigma_divides_by_true_weight() -> None:
    """The gaussian weighted mean divides by the true accumulated weight, so a constant predictor
    is recovered exactly at every point even when edge-of-window float32 gaussian weights underflow
    under a sharp `sigma_scale`."""
    torch.manual_seed(0)
    n = 1024
    data: Dict[str, Any] = {
        DataKeys.POS: torch.randn(n, 3) * 5,
        DataKeys.BATCH: torch.zeros(n, dtype=torch.long),
    }
    pred, target = _identity_predictor(num_classes=4)
    out = knn_window_segmentation_inference(
        data,
        predictor=pred,
        roi_num_points=128,
        sw_batch_size=2,
        mode="gaussian",
        sigma_scale=0.05,
        aggregate="mean",
        overlap=0.3,
        seed=7,
    )
    assert torch.allclose(out, target.expand(n, 4), atol=1e-4, rtol=1e-4)


def test_knn_window_gaussian_with_ema_raises() -> None:
    """Gaussian distance weights do not apply to EMA updates, so the combination is rejected."""
    data: Dict[str, Any] = {
        DataKeys.POS: torch.zeros(4, 3),
        DataKeys.BATCH: torch.zeros(4, dtype=torch.long),
    }

    def fake(_window: Dict[str, Any]) -> Tensor:
        return torch.zeros(4, 2)

    with pytest.raises(ValueError, match="gaussian"):
        knn_window_segmentation_inference(data, predictor=fake, mode="gaussian", aggregate="ema")
    with pytest.raises(ValueError, match="gaussian"):
        KNNWindowSegmentationInferer(mode="gaussian", aggregate="ema")(data, predictor=fake)


def test_knn_window_inferer_class_matches_function() -> None:
    """The `KNNWindowSegmentationInferer` class is a thin wrapper around `knn_window_segmentation_inference`.
    Same seed and parameters must give bit-for-bit identical outputs."""
    torch.manual_seed(0)
    n = 256
    data: Dict[str, Any] = {
        DataKeys.POS: torch.randn(n, 3) * 3,
        DataKeys.BATCH: torch.zeros(n, dtype=torch.long),
    }

    def predictor(window: Dict[str, Any]) -> Tensor:
        pos = window[DataKeys.POS]
        return torch.ones(pos.size(0), 3, device=pos.device) * pos.mean()

    kwargs: Dict[str, Any] = dict(
        roi_num_points=64, sw_batch_size=2, overlap=0.3, seed=5, mode="constant", aggregate="mean"
    )
    out_fn = knn_window_segmentation_inference(data, predictor=predictor, **kwargs)
    out_cls = KNNWindowSegmentationInferer(**kwargs)(data, predictor=predictor)
    assert torch.equal(out_fn, out_cls)


def test_knn_window_softmax_averages_probabilities() -> None:
    """`softmax=True` converts each window's logits to probabilities before the weighted mean,
    so output rows sum to 1 regardless of the logit scale."""
    torch.manual_seed(0)
    n = 256
    data: Dict[str, Any] = {
        DataKeys.POS: torch.randn(n, 3) * 3,
        DataKeys.BATCH: torch.zeros(n, dtype=torch.long),
    }

    def predictor(window: Dict[str, Any]) -> Tensor:
        return torch.randn(window[DataKeys.POS].size(0), 4) * 10.0

    out = knn_window_segmentation_inference(
        data, predictor=predictor, roi_num_points=64, overlap=0.3, softmax=True, seed=1
    )
    sums = out.sum(dim=1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_knn_window_empty_scene_returns_zero_by_zero() -> None:
    """With $N = 0$ the predictor is never called and the output is a $(0, 0)$ tensor."""
    data: Dict[str, Any] = {
        DataKeys.POS: torch.zeros(0, 3),
        DataKeys.BATCH: torch.zeros(0, dtype=torch.long),
    }

    def predictor(window: Dict[str, Any]) -> Tensor:
        raise AssertionError("predictor must not be called for an empty scene")

    out = knn_window_segmentation_inference(data, predictor=predictor, roi_num_points=8)
    assert out.shape == (0, 0)


def test_knn_window_scalar_metadata_flows_through_unchanged() -> None:
    """A 0-dim tensor entry (scalar metadata) reaches the predictor untouched and leaves the output
    bit-identical to the same seeded run without it."""
    torch.manual_seed(0)
    n = 256
    data: Dict[str, Any] = {
        DataKeys.POS: torch.randn(n, 3) * 3,
        DataKeys.BATCH: torch.zeros(n, dtype=torch.long),
    }

    def predictor(window: Dict[str, Any]) -> Tensor:
        pos = window[DataKeys.POS]
        return pos.sum(dim=1, keepdim=True).expand(-1, 3).contiguous()

    kwargs: Dict[str, Any] = dict(roi_num_points=64, sw_batch_size=2, overlap=0.3, seed=1)
    out_plain = knn_window_segmentation_inference(data, predictor=predictor, **kwargs)

    seen: List[Tensor] = []

    def predictor_with_label(window: Dict[str, Any]) -> Tensor:
        seen.append(window["label"])
        return predictor(window)

    label = torch.tensor(3)
    out_label = knn_window_segmentation_inference({**data, "label": label}, predictor=predictor_with_label, **kwargs)
    assert seen and all(value is label for value in seen)
    assert torch.equal(out_plain, out_label)


def test_knn_window_rejects_row_altering_transform() -> None:
    data: Dict[str, Any] = {DataKeys.POS: torch.rand(64, 3), DataKeys.BATCH: torch.zeros(64, dtype=torch.long)}

    def predictor(window: Dict[str, Any]) -> Tensor:
        return torch.zeros(window[DataKeys.POS].size(0), 3)

    def drop_row(window: Dict[str, Any]) -> Dict[str, Any]:
        return {key: value[:-1] if torch.is_tensor(value) else value for key, value in window.items()}

    with pytest.raises(ValueError, match="row count"):
        knn_window_segmentation_inference(data, predictor=predictor, roi_num_points=16, transform=drop_row, seed=0)


def test_knn_window_with_divisible_pad_matches_unpadded_scores() -> None:
    """`DivisiblePad` + `inverse_key` round-trips: the predictor is pointwise, so padding changes nothing.

    Every 20-point window is padded to 32 rows, the predictor sees the padded rows under the right batch
    index, and the gather brings each window back to its own 20 points.
    """
    data: Dict[str, Any] = {DataKeys.POS: torch.rand(200, 3), DataKeys.BATCH: torch.zeros(200, dtype=torch.long)}
    batches_seen: List[Tensor] = []

    def pointwise(window: Dict[str, Any]) -> Tensor:
        return window[DataKeys.POS].clone()

    def predictor(window: Dict[str, Any]) -> Tensor:
        assert DataKeys.INVERSE not in window
        batches_seen.append(window[DataKeys.BATCH].clone())
        return pointwise(window)

    kwargs: Dict[str, Any] = {"roi_num_points": 20, "sw_batch_size": 3, "overlap": 0.3, "seed": 0}
    out = knn_window_segmentation_inference(data, predictor=pointwise, **kwargs)
    out_pad = knn_window_segmentation_inference(
        data,
        predictor=predictor,
        transform=T.DivisiblePad(num_samples=32, dst_inverse_key=DataKeys.INVERSE),
        inverse_key=DataKeys.INVERSE,
        **kwargs,
    )
    assert all(torch.equal(batch, torch.arange(3).repeat_interleave(32)) for batch in batches_seen)
    assert torch.equal(out_pad, out)


def test_knn_window_smallest_overlap_predicts_every_point() -> None:
    """A threshold just above the initial coverage noise leaves no point unpredicted."""
    torch.manual_seed(0)
    n = 500
    data: Dict[str, Any] = {
        DataKeys.POS: torch.rand(n, 3) * 4.0,
        DataKeys.BATCH: torch.zeros(n, dtype=torch.long),
    }

    def predictor(window: Dict[str, Any]) -> Tensor:
        return torch.ones(window[DataKeys.POS].size(0), 2)

    out = knn_window_segmentation_inference(data, predictor=predictor, roi_num_points=16, overlap=1.1e-3, seed=0)
    assert torch.equal(out, torch.ones(n, 2))


@pytest.mark.parametrize(
    "pos",
    [
        pytest.param(
            torch.rand(2000, 3, generator=torch.Generator().manual_seed(0)) * 100 + 5e5, id="large_coordinates"
        ),
        pytest.param(torch.ones(2000, 3), id="identical_points"),
        pytest.param(
            torch.rand(2000, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * 100 + 6.5e6,
            id="projected_coordinates",
        ),
    ],
)
def test_knn_window_covers_its_center_and_finishes(pos: Tensor) -> None:
    calls = 0

    def predictor(window: Dict[str, Any]) -> Tensor:
        nonlocal calls
        calls += 1
        assert calls <= 2000, "the same centers are predicted again and again"
        return torch.ones(window[DataKeys.POS].size(0), 2)

    data: Dict[str, Any] = {DataKeys.POS: pos, DataKeys.BATCH: torch.zeros(2000, dtype=torch.long)}
    out = knn_window_segmentation_inference(data, predictor=predictor, roi_num_points=128, seed=0)
    assert torch.equal(out, torch.ones(2000, 2))


def test_knn_window_takes_the_nearest_points_at_large_coordinates() -> None:
    pos = torch.rand(2000, 3, generator=torch.Generator().manual_seed(0)) * 100 + 5e5

    def predictor(window: Dict[str, Any]) -> Tensor:
        window_pos = window[DataKeys.POS].double()
        distances = torch.linalg.norm(pos.double() - window_pos[0], dim=1)
        assert torch.linalg.norm(window_pos - window_pos[0], dim=1).max() == distances.kthvalue(128).values
        return torch.ones(window_pos.size(0), 2)

    data: Dict[str, Any] = {DataKeys.POS: pos, DataKeys.BATCH: torch.zeros(2000, dtype=torch.long)}
    knn_window_segmentation_inference(data, predictor=predictor, roi_num_points=128, seed=0)
