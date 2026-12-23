from src.models.train_bilstm_aspect import evaluate_exact_spans


class StubModel:
    def __init__(self, predictions):
        self.predictions = iter(predictions)

    def predict_sentence(self, tokens):
        return next(self.predictions)


def test_exact_span_evaluation_perfect_predictions():
    records = [
        {
            "sentence": "good battery life",
            "tokens": ["good", "battery", "life"],
            "offsets": [(0, 4), (5, 12), (13, 17)],
            "labels": ["O", "B-ASP", "I-ASP"],
        }
    ]

    model = StubModel([["O", "B-ASP", "I-ASP"]])

    result = evaluate_exact_spans(model, records)

    assert result["true_positive"] == 1
    assert result["false_positive"] == 0
    assert result["false_negative"] == 0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0


def test_exact_span_evaluation_counts_false_positive_and_negative():
    records = [
        {
            "sentence": "good battery life",
            "tokens": ["good", "battery", "life"],
            "offsets": [(0, 4), (5, 12), (13, 17)],
            "labels": ["O", "B-ASP", "I-ASP"],
        }
    ]

    # Predict "good" instead of the gold span "battery life".
    model = StubModel([["B-ASP", "O", "O"]])

    result = evaluate_exact_spans(model, records)

    assert result["true_positive"] == 0
    assert result["false_positive"] == 1
    assert result["false_negative"] == 1
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


def test_exact_span_evaluation_handles_empty_predictions():
    records = [
        {
            "sentence": "good battery",
            "tokens": ["good", "battery"],
            "offsets": [(0, 4), (5, 12)],
            "labels": ["O", "B-ASP"],
        }
    ]

    model = StubModel([["O", "O"]])

    result = evaluate_exact_spans(model, records)

    assert result["true_positive"] == 0
    assert result["false_positive"] == 0
    assert result["false_negative"] == 1
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


def test_train_domain_generates_artifacts(tmp_path, monkeypatch):
    import json

    import pandas as pd

    import src.models.train_bilstm_aspect as training

    class StubExtractor:
        def __init__(self, config=None, device=None):
            self.config = config or {}
            self.device = device or "cpu"
            self.vocabulary = {"good": 1, "battery": 2, "life": 3}
            self.history = []

        def fit(self, train_records, validation_records):
            self.history = [
                {
                    "epoch": 1,
                    "train_loss": 0.5,
                    "validation_loss": 0.4,
                }
            ]
            return self

        def predict_sentence(self, tokens):
            return ["O", "B-ASP", "I-ASP"]

        def save(self, destination):
            from pathlib import Path
            Path(destination).write_bytes(b"test-checkpoint")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        training,
        "BiLSTMAspectExtractor",
        StubExtractor,
    )

    data_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True)

    sample = pd.DataFrame([
        {
            "Sentence": "good battery life",
            "from": 5,
            "to": 17,
        }
    ])

    sample.to_csv(data_dir / "train_laptop.csv", index=False)
    sample.to_csv(data_dir / "validation_laptop.csv", index=False)

    metadata = training.train_domain(
        domain="laptop",
        config={"seed": 42},
        output_dir="artifacts/bilstm",
        train_path=data_dir / "train_laptop.csv",
        validation_path=data_dir / "validation_laptop.csv",
    )

    output = tmp_path / "artifacts" / "bilstm" / "laptop"

    assert (output / "bilstm_aspect_extractor.pt").is_file()
    assert (output / "metadata.json").is_file()
    assert (output / "validation_predictions.csv").is_file()
    assert (output / "alignment_exclusions.json").is_file()

    saved_metadata = json.loads(
        (output / "metadata.json").read_text(encoding="utf-8")
    )

    assert saved_metadata["domain"] == "laptop"
    assert saved_metadata["validation"]["exact_span_metrics"]["f1"] == 1.0
    assert saved_metadata["validation"]["best_epoch"] == 1
    assert metadata["vocabulary_size"] == 3
