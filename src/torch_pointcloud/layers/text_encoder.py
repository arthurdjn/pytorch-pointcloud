"""Frozen text encoder of a vision-language model, the vocabulary side of open-vocabulary segmentation."""

import logging
from abc import ABCMeta, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, List, Sequence, Tuple, Type, TypeVar, Union

import torch.nn.functional as F
from torch import Tensor, nn
from typing_extensions import Self

if TYPE_CHECKING:
    from transformers import PreTrainedModel

TextModelT = TypeVar("TextModelT", bound="PreTrainedModel")


def load_text_model(model_class: Type[TextModelT], name: str, revision: str = "main") -> TextModelT:
    r"""Read the text model of a vision-language checkpoint from the Hugging Face Hub.

    Only `model_class` is instantiated: the vision tower of the checkpoint is left out.

    Args:
        model_class: `transformers` class of the text model (e.g. `CLIPTextModelWithProjection`).
        name: Hub id of the checkpoint.
        revision: Commit sha, branch or tag of the checkpoint to read.

    Returns:
        The text model holding the weights of the checkpoint.

    Raises:
        ValueError: If the checkpoint misses weights of `model_class`.
    """
    # The checkpoint also holds the vision tower, which `transformers` reports as unexpected keys at warning level.
    logger = logging.getLogger("transformers")
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        # `output_loading_info=True` returns `(model, loading_info)`, which the `transformers` annotation omits.
        loaded: Tuple[TextModelT, Dict[str, List[str]]] = model_class.from_pretrained(  # type: ignore[assignment]
            name,
            revision=revision,
            output_loading_info=True,
        )
    finally:
        logger.setLevel(level)
    model, loading_info = loaded
    missing = sorted(loading_info["missing_keys"])
    if missing:
        raise ValueError(
            f"{name!r} is not a checkpoint of `{model_class.__name__}`: {len(missing)} of its weights are missing "
            f"(e.g. {missing[0]!r})."
        )
    return model


class TextEncoder(nn.Module, metaclass=ABCMeta):
    r"""Base class of the frozen text encoders embedding prompts into the space an open-vocabulary model is aligned
    with.

    Holds the tokenizer and the text model of a vision-language checkpoint. The model is frozen: its parameters take
    no gradient and `train()` leaves it in evaluation mode. `forward` returns embeddings normalized to unit length,
    so their product with unit point embeddings is a cosine similarity.

    Subclasses read the two parts of their family and implement `encode`, the tokenization and the pooling.

    Args:
        name: Hub id of the checkpoint.
        revision: Commit sha, branch or tag the checkpoint is read at.
        tokenizer: Tokenizer of the checkpoint.
        model: Text model of the checkpoint.
        embed_dim: Width $D$ of the text embeddings.
        context_length: Number of tokens the model reads.
    """

    def __init__(
        self,
        name: str,
        revision: str,
        tokenizer: Any,
        model: nn.Module,
        embed_dim: int,
        context_length: int,
    ) -> None:
        super().__init__()
        self.name = name
        self.revision = revision
        self.tokenizer = tokenizer
        self.model = model
        self.model.train(False)
        self.model.requires_grad_(False)
        self._embed_dim = embed_dim
        self.context_length = context_length

    @property
    def embed_dim(self) -> int:
        """Width $D$ of the text embeddings."""
        return self._embed_dim

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        self.model.train(False)
        return self

    @abstractmethod
    def encode(self, prompts: List[str]) -> Tensor:
        r"""Tokenize prompts and embed them, before the normalization.

        Args:
            prompts: $K$ prompts.

        Returns:
            One embedding per prompt.

        Shape:
            - Output: $(K, D)$ where $D$ = `embed_dim`.
        """

    def forward(self, texts: Union[str, Sequence[str]]) -> Tensor:
        r"""Embed prompts into unit vectors.

        Args:
            texts: $K$ prompts, or one prompt as a string ($K = 1$). A prompt longer than the context length of the
                model (`context_length` tokens) is truncated.

        Returns:
            The unit-length text embeddings.

        Shape:
            - Output: $(K, D)$ where $D$ = `embed_dim`.
        """
        prompts = [texts] if isinstance(texts, str) else list(texts)
        if not prompts:
            raise ValueError("`texts` is empty: pass at least one prompt.")

        embeddings = self.encode(prompts)
        return F.normalize(embeddings, dim=-1)
