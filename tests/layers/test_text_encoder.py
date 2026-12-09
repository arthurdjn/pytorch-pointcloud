from typing import List

import pytest
import torch
from torch import Tensor, nn

from torch_pointcloud.layers.text_encoder import TextEncoder

WORDS = ["a", "chair", "table", "leg"]


class WordSum(nn.Module):
    """Sum of the word embeddings of each prompt, through a dropout a frozen model must keep off."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.EmbeddingBag(len(WORDS), 8, mode="sum")
        self.dropout = nn.Dropout(0.5)

    def forward(self, ids: Tensor, offsets: Tensor) -> Tensor:
        return self.dropout(self.embedding(ids, offsets))


class WordCountEncoder(TextEncoder):
    def __init__(self) -> None:
        super().__init__("words", "main", tokenizer=WORDS.index, model=WordSum(), embed_dim=8, context_length=4)

    def encode(self, prompts: List[str]) -> Tensor:
        rows = [[self.tokenizer(word) for word in prompt.split()[: self.context_length]] for prompt in prompts]
        offsets = torch.tensor([0] + [len(row) for row in rows[:-1]]).cumsum(0)
        ids = torch.tensor([i for row in rows for i in row])
        return self.model(ids, offsets)


@pytest.fixture
def text_encoder() -> WordCountEncoder:
    torch.manual_seed(0)
    return WordCountEncoder()


def test_text_encoder_requires_encode() -> None:
    with pytest.raises(TypeError, match="abstract"):
        TextEncoder("words", "main", tokenizer=None, model=nn.Identity(), embed_dim=8, context_length=4)  # type: ignore[abstract]


def test_text_encoder_forward_returns_unit_embeddings(text_encoder: WordCountEncoder) -> None:
    text = text_encoder(["a chair", "leg a table"])
    assert text.shape == (2, text_encoder.embed_dim)
    assert torch.allclose(text.norm(dim=1), torch.ones(2), atol=1e-6)


def test_text_encoder_embeds_a_bare_string_as_one_prompt(text_encoder: WordCountEncoder) -> None:
    assert torch.equal(text_encoder("a chair"), text_encoder(["a chair"]))


def test_text_encoder_rejects_an_empty_vocabulary(text_encoder: WordCountEncoder) -> None:
    with pytest.raises(ValueError, match="`texts` is empty"):
        text_encoder([])


def test_text_encoder_freezes_its_model(text_encoder: WordCountEncoder) -> None:
    assert all(not p.requires_grad for p in text_encoder.parameters())
    assert not text_encoder.model.training


def test_text_encoder_stays_in_eval_mode_under_train(text_encoder: WordCountEncoder) -> None:
    parent = nn.ModuleDict({"text_encoder": text_encoder})
    parent.train()
    assert text_encoder.training
    assert not any(module.training for module in text_encoder.model.modules())
    assert torch.equal(text_encoder(["a chair"]), text_encoder(["a chair"]))
