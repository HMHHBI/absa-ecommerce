import pandas as pd
import pytest

from src.models.bilstm_data import prepare_bilstm_records


def test_prepares_sentence_level_records_and_deduplicates_spans():
    df = pd.DataFrame([
        {"Sentence": "The screen is excellent", "from": 4, "to": 10},
        {"Sentence": "The screen is excellent", "from": 4, "to": 10},
        {"Sentence": "Battery life is poor", "from": 0, "to": 12},
    ])

    records, excluded = prepare_bilstm_records(df)

    assert len(records) == 2
    assert excluded == []
    assert records[0]["aspect_count"] == 1
    assert records[0]["labels"] == ["O", "B-ASP", "O", "O"]
    assert records[1]["labels"] == ["B-ASP", "I-ASP", "O", "O"]


def test_excludes_entire_sentence_when_one_span_is_unalignable():
    df = pd.DataFrame([
        {"Sentence": "The screen is excellent", "from": 4, "to": 10},
        {"Sentence": "The screen is excellent", "from": 39, "to": 55},
        {"Sentence": "Battery life is poor", "from": 0, "to": 12},
    ])

    records, excluded = prepare_bilstm_records(df)

    assert len(records) == 1
    assert records[0]["sentence"] == "Battery life is poor"
    assert len(excluded) == 1
    assert excluded[0]["sentence"] == "The screen is excellent"
    assert excluded[0]["spans"] == [(4, 10), (39, 55)]


def test_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        prepare_bilstm_records(pd.DataFrame({"Sentence": ["hello"]}))


def test_rejects_empty_dataframe():
    df = pd.DataFrame(columns=["Sentence", "from", "to"])

    with pytest.raises(ValueError, match="cannot be empty"):
        prepare_bilstm_records(df)


def test_rejects_null_sentence():
    df = pd.DataFrame([
        {"Sentence": None, "from": 0, "to": 1},
    ])

    with pytest.raises(ValueError, match="null values"):
        prepare_bilstm_records(df)


def test_rejects_dataframe_with_no_alignable_sentences():
    df = pd.DataFrame([
        {"Sentence": "The screen is excellent", "from": 39, "to": 55},
    ])

    with pytest.raises(ValueError, match="No valid sentence records"):
        prepare_bilstm_records(df)
