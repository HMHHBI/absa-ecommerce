import pandas as pd
import pytest

from src.preprocessing.bio import (
    tokenize_with_offsets,
    normalize_annotation_spans,
    create_bio_labels,
    prepare_bio_dataset,
)


def test_tokenize_with_offsets_preserves_original_positions():
    sentence = "Battery-life is great!"

    tokens = tokenize_with_offsets(sentence)

    assert [item["token"] for item in tokens] == [
        "Battery", "-", "life", "is", "great", "!"
    ]

    for item in tokens:
        assert sentence[item["start"]:item["end"]] == item["token"]


def test_tokenizer_rejects_non_string_input():
    with pytest.raises(TypeError, match="Sentence must be a string"):
        tokenize_with_offsets(None)


def test_create_bio_labels_for_multi_token_aspect():
    sentence = "Battery life is excellent."

    tokens, labels = create_bio_labels(
        sentence,
        [{"start": 0, "end": 12}],
    )

    assert [item["token"] for item in tokens[:2]] == [
        "Battery", "life"
    ]
    assert labels == [
        "B-ASP", "I-ASP", "O", "O", "O"
    ]


def test_normalize_annotation_spans_trims_trailing_whitespace():
    sentence = "battery life is good"

    spans = normalize_annotation_spans(
        sentence,
        [{"start": 0, "end": 13}],
    )

    assert spans == [(0, 12)]


def test_create_bio_labels_rejects_misaligned_span():
    with pytest.raises(ValueError, match="has no matching tokens"):
        create_bio_labels(
            "battery is good",
            [{"start": 1, "end": 6}],
        )


def test_normalize_annotation_spans_rejects_overlaps():
    with pytest.raises(ValueError, match="Overlapping"):
        normalize_annotation_spans(
            "battery life is good",
            [
                {"start": 0, "end": 7},
                {"start": 4, "end": 12},
            ],
        )


def test_prepare_bio_dataset_creates_sentence_level_records():
    df = pd.DataFrame([
        {
            "id": "1",
            "Sentence": "Battery life is excellent.",
            "from": 0,
            "to": 12,
        },
        {
            "id": "1",
            "Sentence": "Battery life is excellent.",
            "from": 16,
            "to": 25,
        },
    ])

    result = prepare_bio_dataset(df)

    assert len(result) == 1
    assert result.iloc[0]["labels"] == [
        "B-ASP", "I-ASP", "O", "B-ASP", "O"
    ]


def test_prepare_bio_dataset_excludes_unaligned_sentence(capsys):
    df = pd.DataFrame([
        {
            "id": "1",
            "Sentence": "battery is good",
            "from": 1,
            "to": 6,
        },
        {
            "id": "2",
            "Sentence": "screen is clear",
            "from": 0,
            "to": 6,
        },
    ])

    result = prepare_bio_dataset(df)

    assert len(result) == 1
    assert result.iloc[0]["id"] == "2"
    assert "Excluded 1 sentence(s)" in capsys.readouterr().out
