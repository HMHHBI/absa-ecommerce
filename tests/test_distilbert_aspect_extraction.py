from types import SimpleNamespace

import pytest
import torch

from src.models.aspect_extraction_distilbert import (
    DistilBERTAspectExtractor,
)


class FakeTokenizer:
    is_fast = True

    def __call__(self, sentence, **kwargs):
        return {
            "input_ids": torch.tensor([[101, 200, 201, 202, 102]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1]]),
            "offset_mapping": torch.tensor(
                [[[0, 0], [0, 4], [4, 7], [8, 12], [0, 0]]]
            ),
        }


class FakeModel:
    config = SimpleNamespace(
        id2label={
            0: "O",
            1: "B-ASP",
            2: "I-ASP",
        },
        max_position_embeddings=512,
    )

    def __call__(self, **kwargs):
        logits = torch.zeros((1, 5, 3))

        # CLS: O
        logits[0, 0, 0] = 10

        # First subword of "battery": B-ASP
        logits[0, 1, 1] = 10

        # Continuation subword: deliberately O.
        # It must not override the original token's B-ASP.
        logits[0, 2, 0] = 10

        # "life": I-ASP
        logits[0, 3, 2] = 10

        # SEP: O
        logits[0, 4, 0] = 10

        return SimpleNamespace(logits=logits)


def make_extractor():
    extractor = DistilBERTAspectExtractor.__new__(
        DistilBERTAspectExtractor
    )
    extractor.tokenizer = FakeTokenizer()
    extractor.model = FakeModel()
    extractor.device = torch.device("cpu")
    extractor.max_length = 512

    return extractor


def test_predict_maps_wordpieces_to_original_tokens():
    extractor = make_extractor()

    predictions = extractor.predict_sentence("battery life")

    assert predictions == ["B-ASP", "I-ASP"]


def test_predict_uses_first_subword_for_original_token():
    extractor = make_extractor()

    predictions = extractor.predict_sentence("battery life")

    # The continuation subword predicted O, but the original
    # token retains the first subword's B-ASP prediction.
    assert predictions[0] == "B-ASP"


def test_predict_rejects_non_string_input():
    extractor = make_extractor()

    with pytest.raises(TypeError, match="must be a string"):
        extractor.predict_sentence(123)


def test_predict_rejects_empty_sentence():
    extractor = make_extractor()

    with pytest.raises(ValueError, match="cannot be empty"):
        extractor.predict_sentence("   ")


def test_predict_rejects_sequence_exceeding_model_limit():
    extractor = make_extractor()
    extractor.max_length = 4

    with pytest.raises(ValueError, match="exceeds DistilBERT maximum"):
        extractor.predict_sentence("battery life")
