import pandas as pd
import pytest

from src.models.sentiment_baseline import (
    prepare_features,
    train_baseline,
    save_baseline,
    load_baseline,
)

def make_dataframe():
    rows = [
        ("The battery is excellent.", "battery", 4, 11, "positive"),
        ("The battery is poor.", "battery", 4, 11, "negative"),
        ("The screen is acceptable.", "screen", 4, 10, "neutral"),
        ("The screen is excellent.", "screen", 4, 10, "positive"),
        ("The keyboard is terrible.", "keyboard", 4, 12, "negative"),
        ("The keyboard is average.", "keyboard", 4, 12, "neutral"),
        ("The food is excellent.", "food", 4, 8, "positive"),
        ("The food is terrible.", "food", 4, 8, "conflict"),
    ]

    return pd.DataFrame(
        rows,
        columns=["Sentence", "Aspect Term", "from", "to", "polarity"],
    )


def test_prepare_features_marks_target_aspect():
    df = make_dataframe().iloc[[0]].copy()

    features = prepare_features(df)

    assert len(features) == 1
    assert "[ASP] battery [/ASP]" in features[0]
    assert "aspect: battery" in features[0]


def test_prepare_features_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="cannot be empty"):
        prepare_features(pd.DataFrame())


def test_prepare_features_rejects_missing_columns():
    df = pd.DataFrame({"Sentence": ["The battery is good."]})

    with pytest.raises(ValueError, match="missing required columns"):
        prepare_features(df)


def test_prepare_features_rejects_non_string_sentence():
    df = make_dataframe().iloc[[0]].copy()
    df.loc[df.index[0], "Sentence"] = None

    with pytest.raises(ValueError, match="Invalid or empty sentence"):
        prepare_features(df)


def test_prepare_features_rejects_invalid_offsets():
    df = make_dataframe().iloc[[0]].copy()
    df.loc[df.index[0], "to"] = 100

    with pytest.raises(ValueError, match="Invalid aspect offsets"):
        prepare_features(df)


def test_prepare_features_rejects_fractional_offsets():
    df = make_dataframe().iloc[[0]].copy()
    df["from"] = df["from"].astype(float)
    df.loc[df.index[0], "from"] = 4.5

    with pytest.raises(ValueError, match="finite integers"):
        prepare_features(df)


def test_prepare_features_rejects_aspect_mismatch():
    df = make_dataframe().iloc[[0]].copy()
    df.loc[df.index[0], "Aspect Term"] = "screen"

    with pytest.raises(ValueError, match="does not match"):
        prepare_features(df)


def test_train_baseline_rejects_missing_polarity():
    df = make_dataframe().drop(columns=["polarity"])

    with pytest.raises(ValueError, match="missing required columns"):
        train_baseline(df)


def test_train_baseline_rejects_missing_labels():
    df = make_dataframe()
    df.loc[df.index[0], "polarity"] = None

    with pytest.raises(ValueError, match="missing values"):
        train_baseline(df)


def test_train_baseline_rejects_unsupported_labels():
    df = make_dataframe()
    df.loc[df.index[0], "polarity"] = "unknown"

    with pytest.raises(ValueError, match="Unsupported polarity"):
        train_baseline(df)


def test_train_baseline_requires_at_least_two_classes():
    df = make_dataframe()
    df["polarity"] = "positive"

    with pytest.raises(ValueError, match="at least two"):
        train_baseline(df)


def test_train_baseline_trains_valid_data():
    model = train_baseline(make_dataframe())

    assert hasattr(model, "predict")
    assert set(model.named_steps["classifier"].classes_) == {
        "positive",
        "negative",
        "neutral",
        "conflict",
    }


def test_save_and_load_baseline(tmp_path):
    train_df = make_dataframe()
    model = train_baseline(train_df)

    artifact_path = tmp_path / "laptop" / "sentiment_model.joblib"

    save_baseline(model, artifact_path)
    loaded_model = load_baseline(artifact_path)

    features = prepare_features(train_df)

    assert artifact_path.is_file()
    assert list(loaded_model.predict(features)) == list(model.predict(features))


def test_load_baseline_rejects_missing_artifact(tmp_path):
    artifact_path = tmp_path / "missing.joblib"

    with pytest.raises(FileNotFoundError, match="not found"):
        load_baseline(artifact_path)
