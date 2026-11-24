import pandas as pd
import pytest

from src.preprocessing.dataset import prepare_dataset


def make_dataset():
    sentence = "The SCREEN works perfectly."

    return pd.DataFrame([{
        "id": "1",
        "Sentence": sentence,
        "Aspect Term": "SCREEN",
        "polarity": "positive",
        "from": 4,
        "to": 10,
    }])


def test_prepare_dataset_preserves_original_annotations(tmp_path):
    path = tmp_path / "reviews.csv"
    make_dataset().to_csv(path, index=False)

    result = prepare_dataset("reviews.csv", path)

    assert result.loc[0, "Sentence"] == "The SCREEN works perfectly."
    assert result.loc[0, "Aspect Term"] == "SCREEN"
    assert result.loc[0, "from"] == 4
    assert result.loc[0, "to"] == 10


def test_prepare_dataset_adds_normalized_columns(tmp_path):
    path = tmp_path / "reviews.csv"
    make_dataset().to_csv(path, index=False)

    result = prepare_dataset("reviews.csv", path)

    assert result.loc[0, "normalized_sentence"] == "the screen works perfectly."
    assert result.loc[0, "normalized_aspect"] == "screen"


def test_prepare_dataset_rejects_missing_columns(tmp_path):
    path = tmp_path / "invalid.csv"
    pd.DataFrame({"Sentence": ["Good screen"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        prepare_dataset("invalid.csv", path)


def test_prepare_dataset_rejects_invalid_offsets(tmp_path):
    df = make_dataset()
    df.loc[0, "to"] = 100

    path = tmp_path / "invalid_offsets.csv"
    df.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Invalid aspect offsets"):
        prepare_dataset("invalid_offsets.csv", path)


def test_prepare_dataset_rejects_aspect_mismatch(tmp_path):
    df = make_dataset()
    df.loc[0, "Aspect Term"] = "BATTERY"

    path = tmp_path / "mismatch.csv"
    df.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Aspect offset mismatch"):
        prepare_dataset("mismatch.csv", path)


def test_prepare_dataset_rejects_empty_dataset(tmp_path):
    path = tmp_path / "empty.csv"
    make_dataset().iloc[0:0].to_csv(path, index=False)

    with pytest.raises(ValueError, match="no records"):
        prepare_dataset("empty.csv", path)
