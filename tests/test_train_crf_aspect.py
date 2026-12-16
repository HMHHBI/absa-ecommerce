import pandas as pd
import pytest

from src.models.train_crf_aspect import (
    extract_spans,
    evaluate_model,
    train_domain,
)


def test_extract_spans_handles_bio_labels():
    labels = ["O", "B-ASP", "I-ASP", "O", "B-ASP"]
    offsets = [(0, 3), (4, 8), (9, 13), (14, 17), (18, 22)]

    assert extract_spans(labels, offsets) == [
        (4, 13),
        (18, 22),
    ]


def test_extract_spans_handles_unclosed_aspect():
    labels = ["O", "B-ASP", "I-ASP"]
    offsets = [(0, 3), (4, 8), (9, 13)]

    assert extract_spans(labels, offsets) == [(4, 13)]


def test_extract_spans_handles_consecutive_begin_labels():
    labels = ["B-ASP", "B-ASP"]
    offsets = [(0, 4), (5, 9)]

    assert extract_spans(labels, offsets) == [
        (0, 4),
        (5, 9),
    ]


def test_evaluate_model_calculates_exact_span_metrics(monkeypatch):
    records = pd.DataFrame([
        {
            "sentence": "good screen, poor battery",
            "tokens": ["good", "screen", "poor", "battery"],
            "offsets": [(0, 4), (5, 11), (13, 17), (18, 25)],
            "labels": ["O", "B-ASP", "O", "B-ASP"],
        }
    ])

    def fake_predict_sentence(model, tokens):
        return ["O", "B-ASP", "O", "O"]

    monkeypatch.setattr(
        "src.models.train_crf_aspect.predict_sentence",
        fake_predict_sentence,
    )

    metrics, predictions = evaluate_model(
        object(),
        records,
    )

    assert metrics["true_positive"] == 1
    assert metrics["false_positive"] == 0
    assert metrics["false_negative"] == 1
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["evaluated_sentences"] == 1

    assert len(predictions) == 1
    assert predictions.iloc[0]["Aspect Term"] == "screen"
    assert bool(predictions.iloc[0]["matched"]) is True


def test_evaluate_model_handles_no_predictions(monkeypatch):
    records = pd.DataFrame([
        {
            "sentence": "good screen",
            "tokens": ["good", "screen"],
            "offsets": [(0, 4), (5, 11)],
            "labels": ["O", "B-ASP"],
        }
    ])

    monkeypatch.setattr(
        "src.models.train_crf_aspect.predict_sentence",
        lambda model, tokens: ["O", "O"],
    )

    metrics, predictions = evaluate_model(object(), records)

    assert metrics["true_positive"] == 0
    assert metrics["false_positive"] == 0
    assert metrics["false_negative"] == 1
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    assert predictions.empty


def test_train_domain_rejects_invalid_domain(tmp_path):
    with pytest.raises(ValueError, match="domain must be"):
        train_domain("mobile", tmp_path)


def test_train_domain_rejects_existing_output_directory(tmp_path):
    existing = tmp_path / "laptop"
    existing.mkdir()

    with pytest.raises(FileExistsError, match="already exists"):
        train_domain("laptop", tmp_path)


def test_train_domain_rejects_missing_dataset(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "src.models.train_crf_aspect.PROJECT_ROOT",
        tmp_path,
    )

    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        train_domain("laptop", tmp_path / "runs")


def test_train_domain_rejects_sentence_leakage(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "src.models.train_crf_aspect.PROJECT_ROOT",
        tmp_path,
    )

    data_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True)

    dataframe = pd.DataFrame({
        "Sentence": ["shared sentence"],
        "Aspect Term": ["sentence"],
        "polarity": ["positive"],
        "from": [7],
        "to": [15],
    })

    dataframe.to_csv(data_dir / "train_laptop.csv", index=False)
    dataframe.to_csv(data_dir / "validation_laptop.csv", index=False)

    with pytest.raises(ValueError, match="overlapping sentences"):
        train_domain("laptop", tmp_path / "runs")


def test_train_domain_rejects_empty_aligned_training_data(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "src.models.train_crf_aspect.PROJECT_ROOT",
        tmp_path,
    )

    data_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True)

    train_df = pd.DataFrame({
        "Sentence": ["chef's special"],
        "Aspect Term": ["chef"],
        "polarity": ["positive"],
        "from": [0],
        "to": [4],
    })

    validation_df = pd.DataFrame({
        "Sentence": ["excellent screen"],
        "Aspect Term": ["screen"],
        "polarity": ["positive"],
        "from": [10],
        "to": [16],
    })

    train_df.to_csv(data_dir / "train_laptop.csv", index=False)
    validation_df.to_csv(data_dir / "validation_laptop.csv", index=False)

    with pytest.raises(ValueError, match="No valid training sentences"):
        train_domain("laptop", tmp_path / "runs")
