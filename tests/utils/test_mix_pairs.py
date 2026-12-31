from typing import Any, Dict

import pytest
import torch
from torch.utils.data import Dataset

import torch_pointcloud.transforms as T
from torch_pointcloud.utils.data import PointCloudDataLoader, collate, mix_pairs
from torch_pointcloud.utils.random import Randomizable


def _scenes(sizes: list) -> list:
    return [{"pos": torch.rand(n, 3), "segment": torch.randint(0, 5, (n,))} for n in sizes]


def test_mix_pairs_merges_consecutive_samples() -> None:
    mix = T.Mix3D(keys=("pos", "segment"), instance_key=None, p=1.0)
    mixed = mix_pairs(_scenes([10, 20, 30, 40, 50]), mix, p=1.0)
    assert [s["pos"].shape[0] for s in mixed] == [30, 70, 50]
    assert all(s["segment"].shape[0] == s["pos"].shape[0] for s in mixed)


def test_mix_pairs_probability_and_small_batches() -> None:
    mix = T.Mix3D(keys=("pos", "segment"), instance_key=None, p=1.0)
    scenes = _scenes([10, 20])
    assert mix_pairs(scenes, mix, p=0.0) is scenes
    assert mix_pairs(scenes[:1], mix, p=1.0) is scenes[:1] or mix_pairs(scenes[:1], mix, p=1.0) == scenes[:1]
    generator = torch.Generator().manual_seed(0)
    outcomes = {len(mix_pairs(scenes, mix, p=0.5, generator=generator)) for _ in range(40)}
    assert outcomes == {1, 2}


class _Dataset(Dataset):
    def __init__(self) -> None:
        self.scenes = _scenes([10, 20, 30, 40])

    def __len__(self) -> int:
        return len(self.scenes)

    def __getitem__(self, index: int) -> dict:
        return self.scenes[index]


def test_dataloader_mixes_batches_before_collation() -> None:
    mix = T.Mix3D(keys=("pos", "segment"), instance_key=None, p=1.0)
    loader = PointCloudDataLoader(_Dataset(), batch_size=4, shuffle=False, mix=mix, mix_prob=1.0)
    batch = next(iter(loader))
    assert batch["pos"].shape[0] == 100
    assert batch["batch"].tolist() == [0] * 30 + [1] * 70
    plain = next(iter(PointCloudDataLoader(_Dataset(), batch_size=4, shuffle=False)))
    assert int(plain["batch"].max()) == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="default-collate"),
        pytest.param({"collate_fn": collate}, id="given-collate"),
    ],
)
def test_dataloader_mixes_every_batch_by_default(kwargs: Dict[str, Any]) -> None:
    mix = T.Mix3D(keys=("pos", "segment"), instance_key=None)
    batch = next(iter(PointCloudDataLoader(_Dataset(), batch_size=4, mix=mix, **kwargs)))
    assert batch["batch"].tolist() == [0] * 30 + [1] * 70


class DummySeededDataset(Dataset):
    def __init__(self) -> None:
        self.transform = T.RandomJitter(keys="pos", seed=0)

    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> dict:
        assert self.transform.R is not None
        return {"pos": torch.zeros(1, 3), "seeds": torch.tensor([self.transform.R.initial_seed()])}


class DummySeededMix(Randomizable):
    def __init__(self) -> None:
        self.set_random_state(seed=0)

    def __call__(self, data: dict, other: dict) -> dict:
        assert self.R is not None
        return {"pos": data["pos"], "seeds": torch.cat([data["seeds"], torch.tensor([self.R.initial_seed()])])}


def test_dataloader_seeds_the_mix_per_worker_and_epoch() -> None:
    loader = PointCloudDataLoader(DummySeededDataset(), batch_size=4, num_workers=2, mix=DummySeededMix())
    torch.manual_seed(0)
    epochs = [torch.cat([batch["seeds"] for batch in loader]) for _ in range(2)]
    assert torch.cat(epochs).unique().numel() == 2 * 2 * 2  # epochs x workers x (dataset, mix)

    torch.manual_seed(0)
    assert torch.equal(torch.cat([batch["seeds"] for batch in loader]), epochs[0])
