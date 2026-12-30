from typing import Any, Dict

import pytest
import torch
from torch import Tensor

import torch_pointcloud.inferers as inferers
from torch_pointcloud.utils.data import DataKeys


def _scene() -> Dict[str, Any]:
    return {
        DataKeys.POS: torch.rand(64, 3, generator=torch.Generator().manual_seed(0)),
        DataKeys.BATCH: torch.zeros(64, dtype=torch.long),
    }


def _predictor(window: Dict[str, Any]) -> Tensor:
    pos: Tensor = window[DataKeys.POS]
    return pos * 2.0


@pytest.mark.parametrize(
    ("former_name", "name", "kwargs"),
    [
        pytest.param("SlidingWindowInferer", "SlidingWindowSegmentationInferer", {"block_size": 0.5}),
        pytest.param("KNNWindowInferer", "KNNWindowSegmentationInferer", {"roi_num_points": 16, "seed": 0}),
        pytest.param("PotentialSphereInferer", "PotentialSphereSegmentationInferer", {"radius": 0.5, "seed": 0}),
        pytest.param("VoxelPartitionInferer", "VoxelPartitionSegmentationInferer", {"voxel_size": 0.2, "seed": 0}),
        pytest.param(
            "TTAInferer", "TTASegmentationInferer", {"base": inferers.SimpleInferer(softmax=True), "num_passes": 2}
        ),
    ],
)
def test_former_inferer_names_warn_and_build_the_renamed_inferer(
    former_name: str,
    name: str,
    kwargs: Dict[str, Any],
) -> None:
    message = f"`{former_name}` is deprecated and will be removed in a future release; use `{name}` instead"
    with pytest.warns(FutureWarning, match=message) as record:
        former = getattr(inferers, former_name)(**kwargs)
    assert record[0].filename == __file__
    renamed = getattr(inferers, name)
    assert isinstance(former, renamed)
    assert torch.equal(former(_scene(), _predictor), renamed(**kwargs)(_scene(), _predictor))


@pytest.mark.parametrize(
    ("former_name", "name", "kwargs"),
    [
        pytest.param("sliding_window_inference", "sliding_window_segmentation_inference", {"block_size": 0.5}),
        pytest.param("knn_window_inference", "knn_window_segmentation_inference", {"roi_num_points": 16, "seed": 0}),
        pytest.param(
            "potential_sphere_inference", "potential_sphere_segmentation_inference", {"radius": 0.5, "seed": 0}
        ),
    ],
)
def test_former_inference_functions_warn_and_run_the_renamed_function(
    former_name: str,
    name: str,
    kwargs: Dict[str, Any],
) -> None:
    message = f"`{former_name}` is deprecated and will be removed in a future release; use `{name}` instead"
    with pytest.warns(FutureWarning, match=message) as record:
        out = getattr(inferers, former_name)(_scene(), predictor=_predictor, **kwargs)
    assert record[0].filename == __file__
    assert torch.equal(out, getattr(inferers, name)(_scene(), predictor=_predictor, **kwargs))
