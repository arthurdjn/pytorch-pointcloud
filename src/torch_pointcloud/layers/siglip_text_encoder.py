"""Frozen SigLIP text encoder, the vocabulary side of open-vocabulary segmentation."""

from typing import TYPE_CHECKING, List

from torch import Tensor

from torch_pointcloud.utils.imports import _TRANSFORMERS_GITHUB_URL, optional_import

from .text_encoder import TextEncoder, load_text_model

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerFast, SiglipTextModel
else:
    SiglipTextModel, _ = optional_import("transformers", "SiglipTextModel", url=_TRANSFORMERS_GITHUB_URL)
    PreTrainedTokenizerFast, _ = optional_import(
        "transformers", "PreTrainedTokenizerFast", url=_TRANSFORMERS_GITHUB_URL
    )


class SigLIPTextEncoder(TextEncoder):
    r"""Frozen SigLIP text tower embedding prompts into the space an open-vocabulary model is aligned with.

    The text model is read from the Hugging Face Hub through `transformers` (the vision tower is not instantiated)
    and frozen: its parameters take no gradient and `train()` leaves it in evaluation mode. The tokenizer is the
    `tokenizer.json` of the checkpoint, read by the `tokenizers` backend. SigLIP pools the last token of a sequence
    padded to the context length, so every prompt is padded (and truncated) to `context_length` tokens and the model
    sees no attention mask, as in training. The embeddings are normalized to unit length, so their product with unit
    point embeddings is a cosine similarity.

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
        tokenizer = PreTrainedTokenizerFast.from_pretrained(name, revision=revision)
        model = load_text_model(SiglipTextModel, name, revision)
        super().__init__(
            name,
            revision,
            tokenizer=tokenizer,
            model=model,
            embed_dim=int(model.config.hidden_size),
            context_length=int(model.config.max_position_embeddings),
        )

    def encode(self, prompts: List[str]) -> Tensor:
        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=self.context_length,
            return_attention_mask=False,
            return_tensors="pt",
        ).to(self.model.device)
        return self.model(input_ids=tokens["input_ids"]).pooler_output
