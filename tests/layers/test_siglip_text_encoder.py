import json
from pathlib import Path
from typing import Any, Dict
from unittest.mock import Mock

import pytest
import torch

from torch_pointcloud.utils.imports import _TRANSFORMERS_AVAILABLE

# See: https://docs.pytest.org/en/stable/how-to/skipping.html#summary
pytestmark = [
    pytest.mark.skipif(not _TRANSFORMERS_AVAILABLE, reason="transformers is not installed"),
]
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from torch_pointcloud.layers.siglip_text_encoder import SigLIPTextEncoder  # noqa: E402

CONTEXT_LENGTH = 16


def _write_tokenizer(path: Path) -> int:
    """A word-level `tokenizer.json`: one token per lowercase word, `</s>` for padding."""
    words = ["<unk>", "</s>", "leg", "back", "seat", "of", "a", "chair", "table"]
    vocab = {word: i for i, word in enumerate(words)}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))
    config = {"pad_token": "</s>", "unk_token": "<unk>", "model_max_length": CONTEXT_LENGTH}
    (path / "tokenizer_config.json").write_text(json.dumps(config))
    return len(vocab)


def _text_config(vocab_size: int) -> Dict[str, Any]:
    return dict(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=37,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=CONTEXT_LENGTH,
        pad_token_id=1,
    )


@pytest.fixture(scope="module")
def siglip_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A randomly initialized two-layer SigLIP and a word-level tokenizer, so the tests need no download."""
    path = tmp_path_factory.mktemp("siglip")
    vocab_size = _write_tokenizer(path)
    vision_config = dict(
        hidden_size=32, intermediate_size=37, num_hidden_layers=2, num_attention_heads=4, image_size=32
    )
    config = transformers.SiglipConfig(text_config=_text_config(vocab_size), vision_config=vision_config)
    torch.manual_seed(0)
    transformers.SiglipModel(config).save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def text_encoder(siglip_dir: Path) -> SigLIPTextEncoder:
    return SigLIPTextEncoder(str(siglip_dir))


def test_siglip_text_encoder_forward(text_encoder: SigLIPTextEncoder) -> None:
    prompts = ["leg of a chair", "back of a chair", "seat"]
    with torch.no_grad():
        text = text_encoder(prompts)
    assert text.shape == (len(prompts), text_encoder.embed_dim)
    assert text_encoder.embed_dim == 32
    assert torch.allclose(text.norm(dim=1), torch.ones(len(prompts)), atol=1e-5)
    assert torch.isfinite(text).all()


def test_siglip_text_encoder_matches_siglip_text_features(text_encoder: SigLIPTextEncoder, siglip_dir: Path) -> None:
    """The prompts are padded to the context length and encoded without an attention mask, as SigLIP was trained."""
    prompts = ["leg of a chair", "table"]
    siglip = transformers.SiglipModel.from_pretrained(siglip_dir).eval()
    input_ids = torch.tensor(
        [
            [2, 5, 6, 7, *[1] * (CONTEXT_LENGTH - 4)],
            [8, *[1] * (CONTEXT_LENGTH - 1)],
        ]
    )
    with torch.no_grad():
        text = text_encoder(prompts)
        features = siglip.get_text_features(input_ids=input_ids)
        expected = torch.nn.functional.normalize(getattr(features, "pooler_output", features), dim=-1)
    assert torch.allclose(text, expected, atol=1e-6)


def test_siglip_text_encoder_embedding_depends_on_padding_length(
    text_encoder: SigLIPTextEncoder, siglip_dir: Path
) -> None:
    """SigLIP pools the last position, so an unpadded prompt does not embed like the padded one."""
    siglip = transformers.SiglipModel.from_pretrained(siglip_dir).eval()
    with torch.no_grad():
        text = text_encoder(["leg of a chair"])
        features = siglip.get_text_features(input_ids=torch.tensor([[2, 5, 6, 7]]))
        unpadded = torch.nn.functional.normalize(getattr(features, "pooler_output", features), dim=-1)
    assert not torch.allclose(text, unpadded, atol=1e-3)


def test_siglip_text_encoder_is_frozen(text_encoder: SigLIPTextEncoder) -> None:
    assert not text_encoder.model.training
    assert all(not p.requires_grad for p in text_encoder.parameters())
    with torch.no_grad():
        first = text_encoder(["leg of a chair"])
        second = text_encoder(["leg of a chair"])
    assert torch.equal(first, second)


def test_siglip_text_encoder_stays_in_eval_mode_under_train(text_encoder: SigLIPTextEncoder) -> None:
    parent = torch.nn.ModuleDict({"text_encoder": text_encoder})
    parent.train()
    assert text_encoder.training
    assert not any(module.training for module in text_encoder.model.modules())


def test_siglip_text_encoder_embeds_a_bare_string_as_one_prompt(text_encoder: SigLIPTextEncoder) -> None:
    with torch.no_grad():
        text = text_encoder("leg of a chair")
        expected = text_encoder(["leg of a chair"])
    assert text.shape == (1, text_encoder.embed_dim)
    assert torch.equal(text, expected)


def test_siglip_text_encoder_rejects_an_empty_vocabulary(text_encoder: SigLIPTextEncoder) -> None:
    with pytest.raises(ValueError, match="`texts` is empty"):
        text_encoder([])


def test_siglip_text_encoder_reads_the_given_revision(siglip_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    revision = "0123456789abcdef0123456789abcdef01234567"
    tokenizer = Mock(wraps=transformers.PreTrainedTokenizerFast.from_pretrained)
    model = Mock(wraps=transformers.SiglipTextModel.from_pretrained)
    monkeypatch.setattr(transformers.PreTrainedTokenizerFast, "from_pretrained", tokenizer)
    monkeypatch.setattr(transformers.SiglipTextModel, "from_pretrained", model)
    text_encoder = SigLIPTextEncoder(str(siglip_dir), revision=revision)
    assert text_encoder.revision == revision
    assert tokenizer.call_args.kwargs["revision"] == revision
    assert model.call_args.kwargs["revision"] == revision


def test_siglip_text_encoder_truncates_long_prompts(text_encoder: SigLIPTextEncoder) -> None:
    prompt = " ".join(["chair"] * 100)  # 100 tokens, beyond the 16-token context
    with torch.no_grad():
        text = text_encoder([prompt])
    assert text.shape == (1, text_encoder.embed_dim)
    assert text_encoder.context_length == CONTEXT_LENGTH


def test_siglip_text_encoder_rejects_a_checkpoint_without_the_pooling_head(tmp_path: Path) -> None:
    """A CLIP text tower of the same sizes loads into `SiglipTextModel` but lacks its pooling head."""
    vocab_size = _write_tokenizer(tmp_path)
    clip_config = transformers.CLIPTextConfig(**_text_config(vocab_size))
    transformers.CLIPTextModel(clip_config).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="is not a checkpoint of `SiglipTextModel`"):
        SigLIPTextEncoder(str(tmp_path))
