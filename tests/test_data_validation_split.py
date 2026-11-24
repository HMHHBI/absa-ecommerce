import pandas as pd
import pytest

from src.data.validate import validate_dataset
from src.data.split import create_dataset_splits, validate_no_leakage


def make_dataset():
    rows = []
    for i in range(20):
        sentence = f"This product has feature number {i}."
        rows.append({
            "id": i,
            "Sentence": sentence,
            "Aspect Term": "feature",
            "polarity": "positive",
            "from": sentence.index("feature"),
            "to": sentence.index("feature") + len("feature"),
        })

    return pd.DataFrame(rows)


def test_validation_accepts_valid_custom_dataset(tmp_path):
    path = tmp_path / "valid.csv"
    make_dataset().to_csv(path, index=False)

    assert validate_dataset("custom", path) == []


def test_validation_detects_invalid_aspect_offset(tmp_path):
    df = make_dataset()
    df.loc[0, "to"] = 2

    path = tmp_path / "invalid.csv"
    df.to_csv(path, index=False)

    errors = validate_dataset("custom", path)

    assert any("aspect" in message.lower() for _, message in errors)


def test_split_is_reproducible(tmp_path):
    path = tmp_path / "reviews.csv"
    make_dataset().to_csv(path, index=False)

    train1, val1 = create_dataset_splits(
        domain="custom", dataset_path=path, random_state=42
    )
    train2, val2 = create_dataset_splits(
        domain="custom", dataset_path=path, random_state=42
    )

    pd.testing.assert_frame_equal(train1, train2)
    pd.testing.assert_frame_equal(val1, val2)


def test_split_prevents_sentence_leakage(tmp_path):
    path = tmp_path / "reviews.csv"
    make_dataset().to_csv(path, index=False)

    train, validation = create_dataset_splits(
        domain="custom", dataset_path=path
    )

    assert set(train["Sentence"]).isdisjoint(
        set(validation["Sentence"])
    )


def test_leakage_validator_rejects_overlap():
    train = pd.DataFrame({"Sentence": ["Same sentence"]})
    validation = pd.DataFrame({"Sentence": ["Same sentence"]})

    with pytest.raises(ValueError, match="Data leakage"):
        validate_no_leakage(train, validation)
