import pytest

from src.models.distilbert_data import (
    IGNORE_INDEX,
    encode_distilbert_records,
)


class FakeFastTokenizer:
    is_fast = True

    def __call__(
        self,
        sentence,
        return_offsets_mapping,
        truncation,
        add_special_tokens,
    ):
        assert return_offsets_mapping is True
        assert truncation is False
        assert add_special_tokens is True

        return {
            "input_ids": [101, 200, 201, 202, 203, 102],
            "attention_mask": [1, 1, 1, 1, 1, 1],
            "offset_mapping": [
                (0, 0),
                (0, 4),
                (4, 7),
                (8, 12),
                (13, 17),
                (0, 0),
            ],
        }


def sample_record():
    return {
        "sentence": "battery life good",
        "offsets": [(0, 7), (8, 12), (13, 17)],
        "labels": ["B-ASP", "I-ASP", "O"],
    }


def test_aligns_original_bio_labels_to_first_wordpiece():
    result = encode_distilbert_records(
        [sample_record()],
        FakeFastTokenizer(),
    )

    assert result[0]["input_ids"] == [101, 200, 201, 202, 203, 102]
    assert result[0]["attention_mask"] == [1, 1, 1, 1, 1, 1]
    assert result[0]["labels"] == [
        IGNORE_INDEX,
        1,
        IGNORE_INDEX,
        2,
        0,
        IGNORE_INDEX,
    ]


def test_rejects_slow_tokenizer():
    class SlowTokenizer:
        is_fast = False

    with pytest.raises(ValueError, match="fast tokenizer"):
        encode_distilbert_records(
            [sample_record()],
            SlowTokenizer(),
        )


def test_rejects_empty_records():
    with pytest.raises(ValueError, match="cannot be empty"):
        encode_distilbert_records([], FakeFastTokenizer())


def test_rejects_invalid_max_length():
    with pytest.raises(ValueError, match="positive"):
        encode_distilbert_records(
            [sample_record()],
            FakeFastTokenizer(),
            max_length=0,
        )


def test_rejects_sentence_exceeding_max_length():
    with pytest.raises(ValueError, match="exceeds DistilBERT maximum"):
        encode_distilbert_records(
            [sample_record()],
            FakeFastTokenizer(),
            max_length=5,
        )


def test_rejects_unaligned_original_token():
    record = {
        "sentence": "battery life good",
        "offsets": [(0, 7), (8, 12), (18, 22)],
        "labels": ["B-ASP", "I-ASP", "O"],
    }

    with pytest.raises(ValueError, match="Unable to align"):
        encode_distilbert_records(
            [record],
            FakeFastTokenizer(),
        )


def test_rejects_mismatched_offsets_and_labels():
    record = {
        "sentence": "battery life good",
        "offsets": [(0, 7)],
        "labels": ["B-ASP", "I-ASP"],
    }

    with pytest.raises(ValueError, match="different lengths"):
        encode_distilbert_records(
            [record],
            FakeFastTokenizer(),
        )


def test_rejects_unknown_bio_label():
    record = {
        "sentence": "battery life good",
        "offsets": [(0, 7), (8, 12), (13, 17)],
        "labels": ["X-ASP", "I-ASP", "O"],
    }

    with pytest.raises(ValueError, match="Unknown BIO labels"):
        encode_distilbert_records(
            [record],
            FakeFastTokenizer(),
        )
