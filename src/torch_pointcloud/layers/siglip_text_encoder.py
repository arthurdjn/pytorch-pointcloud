"""Frozen SigLIP text encoder, the vocabulary side of open-vocabulary segmentation."""

import logging
from typing import TYPE_CHECKING, Dict, List, Sequence, Tuple, Union

import torch.nn.functional as F
from torch import Tensor, nn

from torch_pointcloud.utils.imports import _TRANSFORMERS_GITHUB_URL, optional_import

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast, SiglipTextModel
else:
    SiglipTextModel, _ = optional_import("transformers", "SiglipTextModel", url=_TRANSFORMERS_GITHUB_URL)
    PreTrainedTokenizerFast, _ = optional_import(
        "transformers", "PreTrainedTokenizerFast", url=_TRANSFORMERS_GITHUB_URL
    )


class SigLIPTextEncoder(nn.Module):
    r"""Frozen SigLIP text tower embedding prompts into the space an open-vocabulary model is aligned with.

    The text model is read from the Hugging Face Hub through `transformers` (the vision tower is not instantiated)
    and frozen; the tokenizer is the `tokenizer.json` of the checkpoint, read by the `tokenizers` backend. SigLIP
    pools the last token of a sequence padded to the context length, so every prompt is padded (and truncated) to
    `context_length` tokens and the model sees no attention mask, as in training. The embeddings are normalized to
    unit length, so their product with unit point embeddings is a cosine similarity.

    Args:
        name: Hub id of a SigLIP checkpoint (e.g. `google/siglip-base-patch16-224`).
        revision: Commit sha, branch or tag of the checkpoint to read. A branch can move; a commit sha pins the
            embedding space.

    Example:
        ```{.python notest}
        from torch_pointcloud.layers import SigLIPTextEncoder

        text_encoder = SigLIPTextEncoder(
            "google/siglip-base-patch16-224",
            revision="7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
        )
        text = text_encoder(["leg of a chair", "back of a chair"])  # (2, 768), unit norm
        ```
    """

    def __init__(self, name: str, revision: str = "main") -> None:
        super().__init__()
        self.name = name
        self.revision = revision
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(name, revision=revision)
        # The checkpoint also holds the vision tower, which `transformers` reports as unexpected keys at warning level.
        logger = logging.getLogger("transformers")
        level = logger.level
        logger.setLevel(logging.ERROR)
        try:
            # `output_loading_info=True` returns `(model, loading_info)`, which the `transformers` annotation omits.
            loaded: Tuple[SiglipTextModel, Dict[str, List[str]]] = SiglipTextModel.from_pretrained(  # type: ignore[assignment]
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
                f"{name!r} is not a SigLIP checkpoint: {len(missing)} weights of the text model are missing from it "
                f"(e.g. {missing[0]!r})."
            )

        self.model: nn.Module = model
        self.model.train(False)
        self.model.requires_grad_(False)
        self._embed_dim = int(model.config.hidden_size)
        self.context_length = int(model.config.max_position_embeddings)

    @property
    def embed_dim(self) -> int:
        """Width $D$ of the text embeddings."""
        return self._embed_dim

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

        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=self.context_length,
            return_attention_mask=False,
            return_tensors="pt",
        ).to(self.model.device)
        embeddings = self.model(input_ids=tokens["input_ids"]).pooler_output
        return F.normalize(embeddings, dim=-1)
