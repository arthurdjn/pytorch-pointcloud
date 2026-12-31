"""Lightning datamodule wrapping point cloud datasets with the packed-batch collate."""

from typing import TYPE_CHECKING, Any, Callable, Iterable, List, Optional, Sequence, Union

from torch.utils.data import DataLoader, Dataset, Sampler

from torch_pointcloud.datasets.concat import SingleDatasetBatchSampler
from torch_pointcloud.utils.conversion import ensure_tuple
from torch_pointcloud.utils.data import PointCloudDataLoader
from torch_pointcloud.utils.imports import _LIGHTNING_GITHUB_URL, optional_import

if TYPE_CHECKING:
    from lightning.pytorch import LightningDataModule
else:
    LightningDataModule, _ = optional_import("lightning.pytorch", "LightningDataModule", url=_LIGHTNING_GITHUB_URL)


def _set_dataset_transform(dataset: Dataset, transform: Optional[Callable[..., Any]]) -> None:
    children = getattr(dataset, "datasets", None)
    if children is not None:
        for child in children:
            _set_dataset_transform(child, transform)
        return
    if not hasattr(dataset, "transform"):
        wrapped = getattr(dataset, "dataset", None)
        if wrapped is not None:
            _set_dataset_transform(wrapped, transform)
        return
    # The transform of an earlier model is replaced, one set by the user is kept.
    if dataset.transform is not None and dataset.transform is not getattr(dataset, "_model_transform", None):
        return

    wrapped = getattr(dataset, "dataset", None)
    if wrapped is not None and getattr(wrapped, "transform", None) is not None:
        return

    dataset.transform = transform
    setattr(dataset, "_model_transform", transform)


class PointCloudDataModule(LightningDataModule):
    """LightningDataModule wrapping point cloud datasets with the packed-batch collate.

    Each dataset is passed through as-is. To lengthen an epoch,
    wrap the training dataset with `torch_pointcloud.datasets.RepeatDataset(dataset, k=...)`
    before passing it in.

    Loaders are built with `torch_pointcloud.utils.data.PointCloudDataLoader`, which collates to the
    packed-batch `torch_pointcloud.utils.data.collate`. Collation specs are never read off the dataset
    (transforms rewrite keys downstream); pass `stack_keys` / `cat_keys` to control how per-scene ground
    truth is batched (e.g. `cat_keys=("box",)` for a detection dataset). `shuffle` is forced to `True`
    for train and `False` for val/test. Without a `val_dataset`, `val_dataloader` returns an empty list
    so `Trainer.fit` runs train-only.

    Args:
        train_dataset: Dataset for the training loop.
        train_ratios: One positive integer sampling weight per child dataset of a `ConcatDataset` train
            set. When set, the train loader draws single-dataset batches interleaved by these ratios via
            `torch_pointcloud.datasets.SingleDatasetBatchSampler`, so every batch stays single-domain
            (required by per-dataset normalization such as PDNorm). Leave `None` for a single dataset.
        val_dataset: Dataset for the validation loop.
        test_dataset: Dataset for the test loop.
        stack_keys: Keys collated by stacking to a leading batch dim instead of concatenating.
        cat_keys: Packed keys that additionally emit a `batch_<key>` per-element scene index.
        batch_size: Number of point clouds per batch.
        eval_batch_size: Batch size of the val/test loaders; defaults to `batch_size`. Evaluation often
            runs full-resolution scenes while training runs crops, so the two memory envelopes differ
            (a benchmark protocol is typically one scene per batch).
        num_workers: Number of worker processes for data loading.
        pin_memory: Pin tensors in pinned (page-locked) memory before transfer.
        drop_last: Drop the last incomplete batch. Applied to the *train* loader only;
            val/test always set `drop_last=False`.
        timeout: Timeout for collecting a batch from the workers.
        prefetch_factor: Number of batches each worker prefetches ahead.
        persistent_workers: Keep workers alive between epochs.
        pin_memory_device: Target device for `pin_memory` (e.g. `"cuda"`).
    """

    def __init__(
        self,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        test_dataset: Optional[Dataset] = None,
        *,
        train_ratios: Optional[Sequence[int]] = None,
        stack_keys: Optional[Sequence[str]] = None,
        cat_keys: Optional[Sequence[str]] = None,
        batch_size: int = 1,
        eval_batch_size: Optional[int] = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        drop_last: bool = True,
        timeout: float = 0.0,
        prefetch_factor: Optional[int] = None,
        persistent_workers: bool = False,
        pin_memory_device: str = "",
    ) -> None:
        super().__init__()
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.train_ratios = train_ratios
        self.stack_keys = stack_keys
        self.cat_keys = cat_keys
        self.batch_size = batch_size
        self.eval_batch_size = eval_batch_size if eval_batch_size is not None else batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.timeout = timeout
        self.prefetch_factor = prefetch_factor
        self.persistent_workers = persistent_workers
        self.pin_memory_device = pin_memory_device

    def setup(self, stage: str) -> None:
        """Graft the model's evaluation transform onto datasets that have none, and collate its inverse key.

        A segmentation module (`LitSemanticSegmentationModel`, `LitPartSegmentationModel`) with an `inverse_key`
        needs that key in `cat_keys` so multi-scene eval batches carry its `batch_<key>` scene index; it is added
        here. `collate` ignores `cat_keys` absent from the samples, so pipelines that write no inverse map are
        unaffected.

        The LightningModule (built from the registry) carries its `transform`; an experiment leaves
        a dataset's `transform` as `None` to use it, or sets one explicitly for custom augmentation. The
        transform of an earlier model is replaced, so the same datasets can evaluate several models. A
        wrapper dataset (e.g. `MixDataset`) whose wrapped `dataset` already carries a transform is left
        alone: the recipe lives on the wrapped dataset and must not be applied a second time on its output.
        Wrappers that apply no transform of their own (`RepeatDataset`, `ConcatDataset`) are traversed so
        the transform lands on the wrapped datasets that actually run it.
        """
        trainer = getattr(self, "trainer", None)
        lit_model = getattr(trainer, "lightning_module", None)
        inverse_key = getattr(lit_model, "inverse_key", None)
        cat_keys = ensure_tuple(self.cat_keys, none_as_empty=True)
        if isinstance(inverse_key, str) and inverse_key not in cat_keys:
            self.cat_keys = (*cat_keys, inverse_key)
        if lit_model is None:
            return

        transform = getattr(lit_model, "transform", None)
        for dataset in (self.train_dataset, self.val_dataset, self.test_dataset):
            if dataset is not None:
                _set_dataset_transform(dataset, transform)

    def configure_dataloader(
        self,
        dataset: Optional[Dataset],
        *,
        shuffle: bool,
        drop_last: bool,
        batch_size: Optional[int] = None,
        sampler: Optional[Union[Sampler, Iterable]] = None,
        batch_sampler: Optional[Union[Sampler, Iterable]] = None,
    ) -> DataLoader:
        """Build a `PointCloudDataLoader` over the dataset with the module's collation and worker settings."""
        if dataset is None:
            raise ValueError("Requested a dataloader for a dataset that was not provided.")

        # `sampler` and `shuffle` are mutually exclusive in torch.utils.data.DataLoader.
        effective_shuffle = False if sampler is not None or batch_sampler is not None else shuffle

        # A `batch_sampler` already yields whole batches, so DataLoader requires batch_size 1,
        # no separate sampler, and drop_last off.
        if batch_sampler is not None:
            batch_size = 1
            drop_last = False
            sampler = None

        return PointCloudDataLoader(
            dataset,
            stack_keys=self.stack_keys,
            cat_keys=self.cat_keys,
            batch_size=batch_size if batch_size is not None else self.batch_size,
            shuffle=effective_shuffle,
            sampler=sampler,
            batch_sampler=batch_sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=drop_last,
            timeout=self.timeout,
            prefetch_factor=self.prefetch_factor,
            persistent_workers=self.persistent_workers,
            pin_memory_device=self.pin_memory_device,
        )

    def train_dataloader(self) -> DataLoader:
        """Build the shuffled train loader, drawing single-dataset batches when `train_ratios` is set."""
        batch_sampler: Optional[SingleDatasetBatchSampler] = None
        if self.train_ratios is not None:
            sizes = getattr(self.train_dataset, "sizes", None)
            if sizes is None:
                raise ValueError("train_ratios requires train_dataset to be a ConcatDataset exposing `sizes`.")

            batch_sampler = SingleDatasetBatchSampler(
                sizes,
                ratios=self.train_ratios,
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=self.drop_last,
            )

        return self.configure_dataloader(
            self.train_dataset,
            shuffle=True,
            drop_last=self.drop_last,
            batch_sampler=batch_sampler,
        )

    def val_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        """Build the unshuffled validation loader, or an empty list when no validation set was given."""
        # An empty list tells Lightning to skip validation, so a train-only experiment fits cleanly.
        if self.val_dataset is None:
            return []
        return self.configure_dataloader(
            self.val_dataset,
            shuffle=False,
            drop_last=False,
            batch_size=self.eval_batch_size,
        )

    def test_dataloader(self) -> DataLoader:
        """Build the unshuffled test loader, falling back to the validation set when no test set was given."""
        # Fall back to the validation set when no dedicated test set is given: for these benchmarks the
        # held-out split is the validation set, so `Trainer.test` (e.g. a pretrained-weight benchmark)
        # evaluates on it without the experiment having to duplicate the dataset as `test_dataset`.
        dataset = self.test_dataset if self.test_dataset is not None else self.val_dataset
        return self.configure_dataloader(
            dataset,
            shuffle=False,
            drop_last=False,
            batch_size=self.eval_batch_size,
        )
