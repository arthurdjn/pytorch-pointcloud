import pytest
import torch
from torch import Tensor, nn

from torch_pointcloud.models import (
    ClassificationModel,
    DetectionModel,
    InstanceSegmentationModel,
    OpenVocabularySegmentationModel,
    PartSegmentationModel,
    RegistrationModel,
    SemanticSegmentationModel,
)


@pytest.mark.parametrize(
    "model_cls",
    [
        pytest.param(ClassificationModel, id="classification"),
        pytest.param(SemanticSegmentationModel, id="semantic-segmentation"),
        pytest.param(DetectionModel, id="detection"),
        pytest.param(InstanceSegmentationModel, id="instance-segmentation"),
    ],
)
def test_task_abc_cannot_be_instantiated(model_cls: type) -> None:
    with pytest.raises(TypeError, match="abstract"):
        model_cls(in_channels=3, num_classes=5)


def test_part_segmentation_abc_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError, match="abstract"):
        PartSegmentationModel(in_channels=3, num_classes=5, num_categories=16)  # type: ignore[abstract]


def test_classification_subclass_missing_forward_raises() -> None:
    class NoForwardClassification(ClassificationModel):
        pass

    with pytest.raises(TypeError, match="forward"):
        NoForwardClassification(in_channels=3, num_classes=5)  # type: ignore[abstract]


def test_segmentation_subclass_missing_forward_raises() -> None:
    class NoForwardSegmentation(SemanticSegmentationModel):
        pass

    with pytest.raises(TypeError, match="forward"):
        NoForwardSegmentation(in_channels=3, num_classes=5)  # type: ignore[abstract]


@pytest.mark.parametrize("method", ["num_features", "forward_features", "forward_head", "decode"])
def test_detection_subclass_missing_member_raises(method: str) -> None:
    class ForwardOnlyDetection(DetectionModel):
        def forward(self, x: Tensor, pos: Tensor, batch: Tensor) -> Tensor:
            return x

    with pytest.raises(TypeError, match=method):
        ForwardOnlyDetection(in_channels=3, num_classes=5)  # type: ignore[abstract]


def test_detection_subclass_with_full_contract_instantiates() -> None:
    class MinimalDetection(DetectionModel):
        @property
        def num_features(self) -> int:
            return self.in_channels

        def forward_features(self, x: Tensor, pos: Tensor, batch: Tensor) -> Tensor:
            return x

        def forward_head(self, features: Tensor) -> Tensor:
            return features

        def forward(self, x: Tensor, pos: Tensor, batch: Tensor) -> Tensor:
            features = self.forward_features(x, pos, batch)
            return self.forward_head(features)

        def decode(self, output: Tensor) -> Tensor:
            return output

    model = MinimalDetection(in_channels=3, num_classes=5)
    assert model.in_channels == 3
    assert model.num_classes == 5
    assert model.num_features == 3

    with pytest.raises(ValueError, match="forward_features"):
        MinimalDetection(in_channels=3, num_classes=0)


@pytest.mark.parametrize("method", ["num_features", "forward_features", "forward_head", "decode"])
def test_instance_segmentation_subclass_missing_member_raises(method: str) -> None:
    class ForwardOnlyInstanceSegmentation(InstanceSegmentationModel):
        def forward(self, x: Tensor, pos: Tensor, batch: Tensor) -> Tensor:
            return x

    with pytest.raises(TypeError, match=method):
        ForwardOnlyInstanceSegmentation(in_channels=3, num_classes=5)  # type: ignore[abstract]


def test_instance_segmentation_reset_classifier_raises_by_default() -> None:
    class MinimalInstanceSegmentation(InstanceSegmentationModel):
        @property
        def num_features(self) -> int:
            return self.in_channels

        def forward_features(self, x: Tensor, pos: Tensor, batch: Tensor) -> Tensor:
            return x

        def forward_head(self, features: Tensor) -> Tensor:
            return features

        def forward(self, x: Tensor, pos: Tensor, batch: Tensor) -> Tensor:
            features = self.forward_features(x, pos, batch)
            return self.forward_head(features)

        def decode(self, output: Tensor) -> Tensor:
            return output

    model = MinimalInstanceSegmentation(in_channels=3, num_classes=5)
    assert (model.in_channels, model.num_classes, model.num_features) == (3, 5, 3)
    with pytest.raises(NotImplementedError, match="reset_classifier"):
        model.reset_classifier(2)

    with pytest.raises(ValueError, match="forward_features"):
        MinimalInstanceSegmentation(in_channels=3, num_classes=0)


@pytest.mark.parametrize("method", ["num_features", "forward_features", "forward_head", "decode"])
def test_registration_subclass_missing_member_raises(method: str) -> None:
    class ForwardOnlyRegistration(RegistrationModel):
        def forward(
            self, x: Tensor, pos: Tensor, batch: Tensor, ref_x: Tensor, ref_pos: Tensor, ref_batch: Tensor
        ) -> Tensor:
            return x

    with pytest.raises(TypeError, match=method):
        ForwardOnlyRegistration(in_channels=3)  # type: ignore[abstract]


def test_registration_subclass_with_full_contract_instantiates() -> None:
    class MinimalRegistration(RegistrationModel):
        @property
        def num_features(self) -> int:
            return self.in_channels

        def forward_features(
            self, x: Tensor, pos: Tensor, batch: Tensor, ref_x: Tensor, ref_pos: Tensor, ref_batch: Tensor
        ) -> Tensor:
            return torch.cat([x, ref_x])

        def forward_head(self, features: Tensor) -> Tensor:
            return features

        def forward(
            self, x: Tensor, pos: Tensor, batch: Tensor, ref_x: Tensor, ref_pos: Tensor, ref_batch: Tensor
        ) -> Tensor:
            features = self.forward_features(x, pos, batch, ref_x, ref_pos, ref_batch)
            return self.forward_head(features)

        def decode(self, output: Tensor) -> Tensor:
            return torch.eye(4).unsqueeze(0)

    with pytest.raises(TypeError, match="abstract"):
        RegistrationModel(in_channels=3)  # type: ignore[abstract]

    model = MinimalRegistration(in_channels=3)
    assert model.in_channels == 3
    assert model.num_features == 3
    pos, batch = torch.rand(4, 3), torch.zeros(4, dtype=torch.long)
    output = model(torch.rand(4, 3), pos, batch, torch.rand(4, 3), pos, batch)
    assert model.decode(output).shape == (1, 4, 4)


@pytest.mark.parametrize(
    "model_cls",
    [
        pytest.param(ClassificationModel, id="classification"),
        pytest.param(SemanticSegmentationModel, id="semantic-segmentation"),
    ],
)
@pytest.mark.parametrize(
    "method", ["num_features", "configure_head", "reset_classifier", "forward_features", "forward_head"]
)
def test_subclass_missing_split_method_raises(model_cls: type, method: str) -> None:
    class ForwardOnly(model_cls):
        def forward(self, x: Tensor) -> Tensor:
            return x

    with pytest.raises(TypeError, match=method):
        ForwardOnly(in_channels=3, num_classes=5)


def test_segmentation_subclass_with_full_contract_instantiates() -> None:
    class MinimalSegmentation(SemanticSegmentationModel):
        def __init__(self, in_channels: int, num_classes: int) -> None:
            super().__init__(in_channels=in_channels, num_classes=num_classes)
            self.head = self.configure_head()

        @property
        def num_features(self) -> int:
            return self.in_channels

        def configure_head(self) -> nn.Module:
            return nn.Identity() if self.num_classes == 0 else nn.Linear(self.num_features, self.num_classes)

        def reset_classifier(self, num_classes: int) -> None:
            self.num_classes = num_classes
            self.head = self.configure_head()

        def forward_features(self, x: Tensor) -> Tensor:
            return x

        def forward_head(self, x: Tensor, pre_logits: bool = False) -> Tensor:
            return x if pre_logits else self.head(x)

        def forward(self, x: Tensor) -> Tensor:
            features = self.forward_features(x)
            return self.forward_head(features)

    model = MinimalSegmentation(in_channels=3, num_classes=5)
    assert model.num_features == 3
    with pytest.raises(NotImplementedError, match="forward_decoder"):
        model.forward_decoder()

    model.reset_classifier(0)
    assert isinstance(model.head, nn.Identity)
    x = torch.randn(4, 3)
    assert model(x).shape == (4, model.num_features)


class _MinimalPartSegmentation(PartSegmentationModel):
    def __init__(self, in_channels: int, num_classes: int, num_categories: int) -> None:
        super().__init__(in_channels=in_channels, num_classes=num_classes, num_categories=num_categories)
        self.head = self.configure_head()

    @property
    def num_features(self) -> int:
        return self.in_channels + self.num_categories

    def configure_head(self) -> nn.Module:
        return nn.Identity() if self.num_classes == 0 else nn.Linear(self.num_features, self.num_classes)

    def reset_classifier(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.head = self.configure_head()

    def forward_features(self, x: Tensor, category: Tensor) -> Tensor:
        return torch.cat([x, category.expand(x.size(0), -1)], dim=1)

    def forward_head(self, x: Tensor, pre_logits: bool = False) -> Tensor:
        return x if pre_logits else self.head(x)

    def forward(self, x: Tensor, category: Tensor) -> Tensor:
        self.check_category(category)

        features = self.forward_features(x, category)
        return self.forward_head(features)


def test_part_segmentation_subclass_stores_num_categories() -> None:
    model = _MinimalPartSegmentation(in_channels=3, num_classes=5, num_categories=16)
    assert model.num_categories == 16
    category = torch.nn.functional.one_hot(torch.tensor([2]), 16).float()
    assert model(torch.randn(4, 3), category).shape == (4, 5)


def test_open_vocabulary_segmentation_abc_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError, match="abstract"):
        OpenVocabularySegmentationModel(in_channels=3, embed_dim=8)  # type: ignore[abstract]


@pytest.mark.parametrize(
    "method", ["num_features", "configure_head", "reset_classifier", "forward_features", "forward_head"]
)
def test_open_vocabulary_segmentation_subclass_missing_member_raises(method: str) -> None:
    class ForwardOnlyOpenVocabularySegmentation(OpenVocabularySegmentationModel):
        def forward(self, x: Tensor) -> Tensor:
            return x

    with pytest.raises(TypeError, match=method):
        ForwardOnlyOpenVocabularySegmentation(in_channels=3, embed_dim=8)  # type: ignore[abstract]


def test_open_vocabulary_segmentation_subclass_with_full_contract_instantiates() -> None:
    class MinimalOpenVocabularySegmentation(OpenVocabularySegmentationModel):
        def __init__(self, in_channels: int, embed_dim: int) -> None:
            super().__init__(in_channels=in_channels, embed_dim=embed_dim)
            self.head = self.configure_head()

        @property
        def num_features(self) -> int:
            return self.in_channels

        def configure_head(self) -> nn.Module:
            return nn.Linear(self.num_features, self.embed_dim, bias=False)

        def reset_classifier(self, num_classes: int) -> None:
            self.num_classes = num_classes

        def forward_features(self, x: Tensor) -> Tensor:
            return x

        def forward_head(self, x: Tensor, pre_logits: bool = False) -> Tensor:
            return x if pre_logits else torch.nn.functional.normalize(self.head(x), dim=1)

        def forward(self, x: Tensor) -> Tensor:
            features = self.forward_features(x)
            return self.forward_head(features)

    model = MinimalOpenVocabularySegmentation(in_channels=3, embed_dim=8)
    assert model.in_channels == 3
    assert model.embed_dim == 8
    assert model.num_classes is None
    assert model.num_features == 3
    with pytest.raises(NotImplementedError, match="forward_decoder"):
        model.forward_decoder()

    x = torch.randn(4, 3)
    embeddings = model(x)
    assert embeddings.shape == (4, 8)
    assert torch.allclose(embeddings.norm(dim=1), torch.ones(4), atol=1e-5)
    assert model.forward_head(x, pre_logits=True).shape == (4, model.num_features)


@pytest.mark.parametrize(
    "category",
    [
        pytest.param(torch.tensor([2]), id="index"),
        pytest.param(torch.nn.functional.one_hot(torch.tensor([[2]]), 16).float(), id="extra-dim"),
        pytest.param(torch.nn.functional.one_hot(torch.tensor([2]), 8).float(), id="other-width"),
    ],
)
def test_part_segmentation_check_category_rejects_a_misshaped_category(category: Tensor) -> None:
    model = _MinimalPartSegmentation(in_channels=3, num_classes=5, num_categories=16)
    with pytest.raises(ValueError, match=r"one-hot of shape \(B, 16\)"):
        model(torch.randn(4, 3), category)
