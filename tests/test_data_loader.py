import pandas as pd
import pytest

from src.data.loader import (
    load_dataset,
    load_sentence_level_dataset,
    REQUIRED_COLUMNS,
)


def sample_dataset():
    return pd.DataFrame({
        "id": [1, 1, 2],
        "Sentence": [
            "Good battery life.",
            "Good battery life.",
            "Poor screen.",
        ],
        "Aspect Term": ["battery life", "battery", "screen"],
        "polarity": ["positive", "positive", "negative"],
        "from": [5, 5, 5],
        "to": [17, 12, 11],
    })


def test_load_dataset_with_custom_path(tmp_path):
    path = tmp_path / "reviews.csv"
    sample_dataset().to_csv(path, index=False)

    result = load_dataset("restaurant", path)

    assert len(result) == 3
    assert result["domain"].unique().tolist() == ["restaurant"]
    assert REQUIRED_COLUMNS.issubset(result.columns)


def test_load_dataset_rejects_missing_columns(tmp_path):
    path = tmp_path / "invalid.csv"
    pd.DataFrame({"Sentence": ["Example"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        load_dataset("custom", path)


def test_load_dataset_rejects_unknown_domain_without_path():
    with pytest.raises(ValueError, match="Unknown domain"):
        load_dataset("unknown")


def test_load_dataset_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset("custom", tmp_path / "missing.csv")


def test_sentence_level_dataset_groups_annotations(tmp_path):
    path = tmp_path / "reviews.csv"
    sample_dataset().to_csv(path, index=False)

    result = load_sentence_level_dataset("restaurant", path)

    assert len(result) == 2
    first = result.iloc[0]

    assert first["aspects"] == ["battery life", "battery"]
    assert first["polarities"] == ["positive", "positive"]
    assert first["aspect_positions"] == [(5, 17), (5, 12)]
    assert first["domain"] == "restaurant"
