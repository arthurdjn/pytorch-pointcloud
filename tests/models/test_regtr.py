from typing import Any, Dict

import pytest
import torch
from torch import Tensor

from torch_pointcloud.models import create_model
from torch_pointcloud.models.regtr import CrossEncoder, CrossEncoderLayer, RegTROutput, RegTRRegistration
from torch_pointcloud.utils.data import DataKeys
from torch_pointcloud.utils.imports import _PYG_LIB_AVAILABLE

pytestmark = pytest.mark.skipif(not _PYG_LIB_AVAILABLE, reason="pyg-lib is not installed")


def _create_model(**overrides: Any) -> RegTRRegistration:
    kwargs: Dict[str, Any] = dict(
        in_channels=1,
        stem_channels=8,
        encoder_channels=[16, 32],
        depths=[1, 2],
        voxel_sizes=[0.2],
        radii=[0.25, 0.5],
        kp_sigma=[0.2, 0.4],
        max_num_neighbors=[16, 16],
        embed_dim=16,
        num_heads=2,
        mlp_dim=32,
        depth=2,
    )
    kwargs.update(overrides)
    return RegTRRegistration(**kwargs)


def _pair(num_src: int = 400, num_ref: int = 500, seed: int = 0) -> Dict[str, Tensor]:
    torch.manual_seed(seed)
    return {
        DataKeys.POS: torch.rand(num_src, 3) * 2.0,
        DataKeys.BATCH: torch.zeros(num_src, dtype=torch.long),
        DataKeys.REF_POS: torch.rand(num_ref, 3) * 2.0,
        DataKeys.BATCH_REF_POS: torch.zeros(num_ref, dtype=torch.long),
    }


def _forward(model: RegTRRegistration, *pairs: Dict[str, Tensor]) -> RegTROutput:
    pos = torch.cat([pair[DataKeys.POS] for pair in pairs])
    batch = torch.cat([pair[DataKeys.BATCH] + i for i, pair in enumerate(pairs)])
    ref_pos = torch.cat([pair[DataKeys.REF_POS] for pair in pairs])
    ref_batch = torch.cat([pair[DataKeys.BATCH_REF_POS] + i for i, pair in enumerate(pairs)])
    with torch.no_grad():
        return model(None, pos, batch, None, ref_pos, ref_batch)


def test_cross_encoder_layer_ignores_padding() -> None:
    layer = CrossEncoderLayer(8, num_heads=2, mlp_dim=16).eval()
    src, ref = torch.randn(1, 5, 8), torch.randn(1, 4, 8)
    src_pos, ref_pos = torch.randn(1, 5, 8), torch.randn(1, 4, 8)
    no_padding = torch.zeros(1, 5, dtype=torch.bool), torch.zeros(1, 4, dtype=torch.bool)
    padded_ref = torch.cat([ref, torch.randn(1, 3, 8)], dim=1)
    padded_ref_pos = torch.cat([ref_pos, torch.randn(1, 3, 8)], dim=1)
    ref_padding = torch.tensor([[False] * 4 + [True] * 3])
    with torch.no_grad():
        out_src, out_ref = layer(src, ref, src_pos, ref_pos, *no_padding)
        padded_src, padded_out_ref = layer(src, padded_ref, src_pos, padded_ref_pos, no_padding[0], ref_padding)
    assert torch.allclose(out_src, padded_src, atol=1e-5)
    assert torch.allclose(out_ref, padded_out_ref[:, :4], atol=1e-5)


def test_cross_encoder_shapes() -> None:
    encoder = CrossEncoder(8, num_heads=2, mlp_dim=16, depth=3).eval()
    src, ref = torch.randn(2, 5, 8), torch.randn(2, 4, 8)
    padding = torch.zeros(2, 5, dtype=torch.bool), torch.zeros(2, 4, dtype=torch.bool)
    out_src, out_ref = encoder(src, ref, torch.zeros_like(src), torch.zeros_like(ref), *padding)
    assert out_src.shape == (2, 5, 8) and out_ref.shape == (2, 4, 8)
    assert len(encoder.layers) == 3


def test_regtr_forward_decode_shapes() -> None:
    model = _create_model().eval()
    output = _forward(model, _pair())
    registration = model.decode(output)
    num_src, num_ref = output["src_pos"].size(0), output["ref_pos"].size(0)
    assert model.num_features == 32
    assert output["src_feats"].shape == (num_src, 16) and output["ref_feats"].shape == (num_ref, 16)
    assert output["src_corr"].shape == (num_src, 3) and output["ref_corr"].shape == (num_ref, 3)
    assert output["src_overlap"].shape == (num_src,) and output["ref_overlap"].shape == (num_ref,)
    assert registration["transform"].shape == (1, 4, 4)
    rotation = registration["transform"][0, :3, :3]
    assert torch.allclose(rotation @ rotation.T, torch.eye(3), atol=1e-4)
    assert registration["src_points"].shape == (num_src + num_ref, 3)
    assert ((registration["scores"] > 0) & (registration["scores"] < 1)).all()


def test_regtr_batch_matches_single_pairs() -> None:
    model = _create_model().eval()
    first, second = _pair(seed=0), _pair(450, 380, seed=1)
    out = _forward(model, first, second)
    registration = model.decode(out)
    for pair, data in enumerate((first, second)):
        alone = _forward(model, data)
        for key in ("src_corr", "src_overlap"):
            assert torch.allclose(out[key][out["src_batch"] == pair], alone[key], atol=1e-4)
        for ref_key in ("ref_corr", "ref_overlap"):
            assert torch.allclose(out[ref_key][out["ref_batch"] == pair], alone[ref_key], atol=1e-4)
        assert torch.allclose(registration["transform"][pair], model.decode(alone)["transform"][0], atol=1e-4)


def test_regtr_decode_fits_the_regressed_correspondences() -> None:
    model = _create_model()
    src_pos, ref_pos = torch.rand(30, 3), torch.rand(20, 3)
    shift = torch.tensor([0.5, 0.0, -0.2])
    output: RegTROutput = {
        "src_pos": src_pos,
        "src_batch": torch.zeros(30, dtype=torch.long),
        "src_feats": torch.zeros(30, 16),
        "src_corr": src_pos + shift,
        "src_overlap": torch.full((30,), 5.0),
        "ref_pos": ref_pos,
        "ref_batch": torch.zeros(20, dtype=torch.long),
        "ref_feats": torch.zeros(20, 16),
        "ref_corr": ref_pos - shift,
        "ref_overlap": torch.full((20,), 5.0),
    }
    registration = model.decode(output)
    assert torch.allclose(registration["transform"][0, :3, 3], shift, atol=1e-5)
    assert torch.allclose(registration["transform"][0, :3, :3], torch.eye(3), atol=1e-5)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("regtr.3dmatch.zi-jian-yew", id="3dmatch"),
        pytest.param("regtr.modelnet40.zi-jian-yew", id="modelnet40"),
    ],
)
def test_registered_regtr_builds(name: str) -> None:
    model = create_model(name, task="registration")
    assert isinstance(model, RegTRRegistration)
    assert model.num_features == 1024
