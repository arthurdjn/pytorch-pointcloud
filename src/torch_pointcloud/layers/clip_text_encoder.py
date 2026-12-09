"""Frozen CLIP text encoder, the vocabulary side of open-vocabulary segmentation."""

from typing import TYPE_CHECKING, List

from torch import Tensor

from torch_pointcloud.utils.imports import _TRANSFORMERS_GITHUB_URL, optional_import

from .text_encoder import TextEncoder, load_text_model

if TYPE_CHECKING:
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
else:
    CLIPTextModelWithProjection, _ = optional_import(
        "transformers", "CLIPTextModelWithProjection", url=_TRANSFORMERS_GITHUB_URL
    )
    CLIPTokenizer, _ = optional_import("transformers", "CLIPTokenizer", url=_TRANSFORMERS_GITHUB_URL)


class CLIPTextEncoder(TextEncoder):
    r"""Frozen CLIP text tower embedding prompts into the space an open-vocabulary model is aligned with.

    The text model and its projection are read from the Hugging Face Hub through `transformers` (the vision tower is
    not instantiated) and frozen: their parameters take no gradient and `train()` leaves them in evaluation mode.
    Prompts are tokenized, truncated to the context length of the model, encoded and projected, and the embeddings
    are normalized to unit length, so their product with unit point embeddings is a cosine similarity.

    Args:
        name: Hub id of a CLIP checkpoint (e.g. `openai/clip-vit-large-patch14-336`).
        revision: Commit sha, branch or tag of the checkpoint to read. A branch can move; a commit sha pins the
            embedding space.

    Example:
        ```{.python notest}
        from torch_pointcloud.layers import CLIPTextEncoder

        text_encoder = CLIPTextEncoder(
            "openai/clip-vit-large-patch14-336",
            revision="ce19dc912ca5cd21c8a653c79e251e808ccabcd1",
        )
        text = text_encoder(["a chair", "a table"])  # (2, 768), unit norm
        ```
    """

    def __init__(self, name: str, revision: str = "main") -> None:
        tokenizer = CLIPTokenizer.from_pretrained(name, revision=revision)
        model = load_text_model(CLIPTextModelWithProjection, name, revision)
        projection_dim = model.config.projection_dim
        assert projection_dim is not None
        super().__init__(
            name,
            revision,
            tokenizer=tokenizer,
            model=model,
            embed_dim=int(projection_dim),
            context_length=int(model.config.max_position_embeddings),
        )

    def encode(self, prompts: List[str]) -> Tensor:
        tokens = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.context_length,
            return_tensors="pt",
        ).to(self.model.device)
        return self.model(**tokens).text_embeds
