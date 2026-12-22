"""Classification heads holding one class set per condition, selected at forward time."""

from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from torch_pointcloud.utils.conversion import ensure_option, ensure_tuple


# inspired by: https://github.com/Pointcept/Pointcept/blob/v1.5.1/pointcept/models/point_prompt_training/point_prompt_training_v1m1_language_guided.py#L19
class CosineSimilarityHead(nn.Module):
    r"""Classifier scoring features by cosine similarity against fixed class embeddings.

    The features are projected into the embedding space, $\ell_2$-normalized and scored against the class table $E$,
    times a fixed scale $\alpha$: $\text{logits} = \alpha \, \hat{z} E^\top$ with
    $\hat{z} = \text{proj}(x) / \lVert \text{proj}(x) \rVert$. Only the projection is learned. The class table is the
    `class_embedding` buffer, stored with the weights: random unit vectors at construction, or the vectors given to
    `from_embeddings`, typically text embeddings of the class names.

    With `conditions`, the head holds one class table per condition (e.g. one per training dataset) behind the same
    projection. The rows of `class_embedding` follow the order of `conditions`.

    Introduced in :arxiv: [Towards Large-scale 3D Representation Learning with Multi-dataset Point Prompt
    Training](https://arxiv.org/abs/2308.09718)

    Args:
        in_channels: Width $C$ of the input features.
        embed_dim: Width $D$ of the embedding space.
        num_classes: Number of classes $K$, or one count per condition when `conditions` is given.
        scale: Scale $\alpha$ of the cosine similarities.
        conditions: Ordered condition names, one per class count. `None` builds a single table.

    Shape:
        - Input: $(N, C)$ packed features.
        - Output: $(N, K)$ logits, with $K$ the class count of the selected condition.

    Example:
        ```python
        import torch
        from torch_pointcloud.layers import CosineSimilarityHead

        head = CosineSimilarityHead(64, embed_dim=512, num_classes=(20, 13), scale=100.0, conditions=["indoor", "office"])
        logits = head(torch.randn(32, 64), condition="office")
        print(logits.shape)  # torch.Size([32, 13])
        ```
    """

    class_embedding: Tensor

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        num_classes: Union[int, Sequence[int]],
        scale: float,
        conditions: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        self.num_classes = ensure_tuple(num_classes)
        self.scale = scale
        self.conditions = None if conditions is None else tuple(conditions)
        if len(self.num_classes) != (1 if self.conditions is None else len(self.conditions)):
            raise ValueError(f"Expected one class count per condition, got {num_classes=} and {conditions=}.")

        self.proj = nn.Linear(in_channels, embed_dim)
        self.register_buffer("class_embedding", F.normalize(torch.randn(sum(self.num_classes), embed_dim), dim=1))

    @classmethod
    def from_embeddings(
        cls,
        in_channels: int,
        class_embedding: Union[Tensor, Sequence[Tensor]],
        scale: float,
        conditions: Optional[Sequence[str]] = None,
    ) -> "CosineSimilarityHead":
        r"""Build a head whose class tables are the given embeddings, $\ell_2$-normalized.

        Args:
            in_channels: Width $C$ of the input features.
            class_embedding: One table, or one table per condition when `conditions` is given.
            scale: Scale $\alpha$ of the cosine similarities.
            conditions: Ordered condition names, one per table.

        Returns:
            The head, with `num_classes` read from the tables.

        Shape:
            - class_embedding: $(K, D)$, or one $(K_i, D)$ table per condition

        Example:
            ```python
            import torch
            from torch_pointcloud.layers import CosineSimilarityHead

            class_embedding = torch.randn(13, 512)  # one text embedding per class name
            head = CosineSimilarityHead.from_embeddings(64, class_embedding, scale=100.0)
            logits = head(torch.randn(32, 64))
            print(logits.shape)  # torch.Size([32, 13])
            ```
        """
        tables = [class_embedding] if isinstance(class_embedding, Tensor) else list(class_embedding)
        head = cls(in_channels, tables[0].shape[1], [table.shape[0] for table in tables], scale, conditions)
        head.class_embedding.copy_(F.normalize(torch.cat(tables).detach(), dim=1))
        return head

    def forward(self, x: Tensor, condition: Optional[str] = None) -> Tensor:
        class_embedding = self.class_embedding
        if self.conditions is not None:
            index = self.conditions.index(ensure_option(condition, self.conditions, name="condition"))
            class_embedding = class_embedding.split(self.num_classes)[index]

        z = F.normalize(self.proj(x), dim=1)
        logits = self.scale * F.linear(z, class_embedding)
        return logits


# inspired by: https://github.com/Pointcept/Pointcept/blob/v1.5.1/pointcept/models/point_prompt_training/point_prompt_training_v1m2_decoupled.py#L44
class ConditionalLinear(nn.Module):
    r"""Linear classifier with one independent `nn.Linear` per condition, selected at forward time.

    Each condition (e.g. one per training dataset) keeps its own label set: the layer of condition $i$ maps the $C$
    input channels to its $K_i$ classes. The layers are `layers[0], ..., layers[n - 1]`, in the order of
    `conditions`.

    Introduced in :arxiv: [Towards Large-scale 3D Representation Learning with Multi-dataset Point Prompt
    Training](https://arxiv.org/abs/2308.09718)

    Args:
        in_channels: Width $C$ of the input features.
        num_classes: One class count $K_i$ per condition.
        conditions: Ordered condition names, one per class count.

    Shape:
        - Input: $(N, C)$ packed features.
        - Output: $(N, K_i)$ logits, with $K_i$ the class count of the selected condition.

    Example:
        ```python
        import torch
        from torch_pointcloud.layers import ConditionalLinear

        head = ConditionalLinear(64, num_classes=(20, 13), conditions=["indoor", "office"])
        logits = head(torch.randn(32, 64), condition="office")
        print(logits.shape)  # torch.Size([32, 13])
        ```
    """

    def __init__(self, in_channels: int, num_classes: Sequence[int], conditions: Sequence[str]) -> None:
        super().__init__()
        self.num_classes = tuple(num_classes)
        self.conditions = tuple(conditions)
        if len(self.num_classes) != len(self.conditions):
            raise ValueError(f"Expected one class count per condition, got {num_classes=} and {conditions=}.")

        self.layers = nn.ModuleList([nn.Linear(in_channels, k) for k in self.num_classes])

    def forward(self, x: Tensor, condition: Optional[str] = None) -> Tensor:
        index = self.conditions.index(ensure_option(condition, self.conditions, name="condition"))
        logits: Tensor = self.layers[index](x)
        return logits
