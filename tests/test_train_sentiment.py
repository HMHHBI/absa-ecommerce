import pandas as pd
import pytest

from src.models import train_sentiment


def make_dataframe():
    return pd.DataFrame(
        {
            "Sentence": [
                "The laptop battery is excellent.",
                "The laptop screen is poor.",
                "The laptop keyboard is average.",
                "The laptop price is reasonable.",
            ],
            "Aspect Term": [
                "battery",
                "screen",
                "keyboard",
                "price",
            ],
            "polarity": [
                "positive",
                "negative",
                "neutral",
                "conflict",
            ],
            "from": [12, 12, 12, 12],
            "to": [19, 18, 20, 17],
        }
    )


def prepare_datasets(tmp_path, monkeypatch):
    monkeypatch.setattr(train_sentiment, "PROJECT_ROOT", tmp_path)

    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True)

    train_df = make_dataframe()
    validation_df = make_dataframe().copy()

    validation_df["Sentence"] = validation_df["Sentence"].str.replace(
        "The laptop",
        "This laptop",
        regex=False,
    )

    train_df.to_csv(
        processed_dir / "train_laptop.csv",
        index=False,
    )

    validation_df.to_csv(
        processed_dir / "validation_laptop.csv",
        index=False,
    )

    return train_df, validation_df


def test_train_domain_saves_artifacts(tmp_path, monkeypatch):
    _, validation_df = prepare_datasets(tmp_path, monkeypatch)

    class FakeModel:
        def predict(self, features):
            return validation_df["polarity"].to_numpy()

    monkeypatch.setattr(
        train_sentiment,
        "train_baseline",
        lambda train_df: FakeModel(),
    )

    monkeypatch.setattr(
        train_sentiment,
        "prepare_features",
        lambda df: list(range(len(df))),
    )

    def fake_save(model, artifact_path):
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_bytes(b"test-checkpoint")
        return artifact_path

    monkeypatch.setattr(
        train_sentiment,
        "save_baseline",
        fake_save,
    )

    metadata = train_sentiment.train_domain(
        domain="laptop",
        output_dir=tmp_path / "output",
    )

    domain_dir = tmp_path / "output" / "laptop"

    assert (domain_dir / "sentiment_model.joblib").is_file()
    assert (domain_dir / "metadata.json").is_file()
    assert (domain_dir / "validation_predictions.csv").is_file()

    assert metadata["model_family"] == "sentiment_v0"
    assert metadata["domain"] == "laptop"
    assert metadata["validation"]["accuracy"] == 1.0
    assert metadata["validation"]["macro_f1"] == 1.0


def test_train_domain_rejects_sentence_leakage(
    tmp_path,
    monkeypatch,
):
    train_df, validation_df = prepare_datasets(
        tmp_path,
        monkeypatch,
    )

    validation_df.loc[0, "Sentence"] = train_df.loc[0, "Sentence"]

    processed_dir = tmp_path / "data" / "processed"
    validation_df.to_csv(
        processed_dir / "validation_laptop.csv",
        index=False,
    )

    with pytest.raises(ValueError, match="overlapping sentences"):
        train_sentiment.train_domain(
            domain="laptop",
            output_dir=tmp_path / "output",
        )


def test_train_domain_rejects_missing_dataset(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        train_sentiment,
        "PROJECT_ROOT",
        tmp_path,
    )

    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        train_sentiment.train_domain(
            domain="laptop",
            output_dir=tmp_path / "output",
        )


def test_train_domain_rejects_invalid_domain(tmp_path):
    with pytest.raises(ValueError, match="domain must be"):
        train_sentiment.train_domain(
            domain="invalid",
            output_dir=tmp_path / "output",
        )


def test_train_domain_does_not_overwrite_existing_output(
    tmp_path,
    monkeypatch,
):
    prepare_datasets(tmp_path, monkeypatch)

    output_dir = tmp_path / "output"
    existing_domain_dir = output_dir / "laptop"
    existing_domain_dir.mkdir(parents=True)

    with pytest.raises(FileExistsError):
        train_sentiment.train_domain(
            domain="laptop",
            output_dir=output_dir,
        )
