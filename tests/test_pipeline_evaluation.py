import json

import pandas as pd
import pytest
import hashlib
from pathlib import Path

import src.pipeline.evaluate_pipeline as evaluator


@pytest.mark.parametrize("domain", ["laptop", "restaurant"])
def test_evaluate_pipeline_uses_active_models_without_training(
    domain,
    tmp_path,
    monkeypatch,
):
    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"
    processed_dir.mkdir()

    validation_df = pd.DataFrame({
        "Sentence": ["screen is good"],
        "Aspect Term": ["screen"],
        "from": [0],
        "to": [6],
        "polarity": ["positive"],
    })
    validation_df.to_csv(
        processed_dir / f"validation_{domain}.csv",
        index=False,
    )

    class FakePipeline:
        def __init__(self):
            self.predict_calls = []

        def fit(self, *_args, **_kwargs):
            raise AssertionError("Evaluation must not train models.")

        def predict(self, sentence):
            self.predict_calls.append(sentence)
            return {
                "sentence": sentence,
                "aspects": [{
                    "term": "screen",
                    "from": 0,
                    "to": 6,
                    "sentiment": "positive",
                }],
            }

    fake_pipeline = FakePipeline()
    loader_calls = []

    config = {
        "aspect_backend": "bilstm" if domain == "laptop" else "crf",
        "aspect_model_path": f"/models/{domain}/aspect",
        "sentiment_model_path": f"/models/{domain}/sentiment.joblib",
    }

    def fake_loader(requested_domain):
        loader_calls.append(requested_domain)
        return fake_pipeline

    monkeypatch.setattr(evaluator, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(evaluator, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(
        evaluator,
        "get_domain_config",
        lambda requested_domain: config,
    )
    monkeypatch.setattr(
        evaluator,
        "load_active_pipeline",
        fake_loader,
    )

    summary = evaluator.evaluate_pipeline(domain=domain)

    assert loader_calls == [domain]
    assert fake_pipeline.predict_calls == ["screen is good"]
    assert summary["model_configuration"]["aspect_backend"] == (
        config["aspect_backend"]
    )
    assert summary["joint_exact_match_metrics"]["F1"] == 1.0
    assert summary["matched_aspect_sentiment"]["accuracy"] == 1.0

    expected_files = [
        f"active_absa_{domain}_joint_class_metrics.csv",
        f"active_absa_{domain}_matched_predictions.csv",
        f"active_absa_{domain}_matched_confusion_matrix.csv",
        f"active_absa_{domain}_summary.json",
    ]
    for filename in expected_files:
        assert (artifacts_dir / filename).is_file()

    saved_summary = json.loads(
        (artifacts_dir / expected_files[3]).read_text(encoding="utf-8")
    )
    assert saved_summary["domain"] == domain
    assert saved_summary["model_configuration"] == config

    confusion = pd.read_csv(
        artifacts_dir / expected_files[2],
        index_col=0,
    )
    assert confusion.loc["positive", "positive"] == 1


def test_evaluate_pipeline_handles_zero_matched_aspects(
    tmp_path,
    monkeypatch,
):
    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"
    processed_dir.mkdir()

    pd.DataFrame({
        "Sentence": ["screen is good"],
        "Aspect Term": ["screen"],
        "from": [0],
        "to": [6],
        "polarity": ["positive"],
    }).to_csv(
        processed_dir / "validation_laptop.csv",
        index=False,
    )

    class FakePipeline:
        def predict(self, sentence):
            return {"sentence": sentence, "aspects": []}

    monkeypatch.setattr(evaluator, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(evaluator, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(
        evaluator,
        "get_domain_config",
        lambda _domain: {
            "aspect_backend": "bilstm",
            "aspect_model_path": "/models/aspect.pt",
            "sentiment_model_path": "/models/sentiment.joblib",
        },
    )
    monkeypatch.setattr(
        evaluator,
        "load_active_pipeline",
        lambda _domain: FakePipeline(),
    )

    summary = evaluator.evaluate_pipeline("laptop")

    assert summary["validation_population"]["exact_span_matched_aspects"] == 0
    assert summary["matched_aspect_sentiment"]["accuracy"] == 0.0

    confusion = pd.read_csv(
        artifacts_dir / "active_absa_laptop_matched_confusion_matrix.csv",
        index_col=0,
    )
    assert confusion.to_numpy().sum() == 0


def test_evaluate_pipeline_rejects_unsupported_domain(
    tmp_path,
    monkeypatch,
):
    artifacts_dir = tmp_path / "artifacts"
    monkeypatch.setattr(evaluator, "ARTIFACTS_DIR", artifacts_dir)

    with pytest.raises(ValueError, match="Unsupported domain"):
        evaluator.evaluate_pipeline(domain="tablet")

    assert not artifacts_dir.exists()


def test_validate_annotations_rejects_invalid_offsets():
    invalid = pd.DataFrame({
        "Sentence": ["screen is good"],
        "Aspect Term": ["screen"],
        "from": [1],
        "to": [7],
        "polarity": ["positive"],
    })

    with pytest.raises(ValueError, match="does not match"):
        evaluator.validate_annotations(invalid)


def test_validate_annotations_rejects_conflicting_duplicate_labels():
    conflicting = pd.DataFrame({
        "Sentence": ["screen is good", "screen is good"],
        "Aspect Term": ["screen", "screen"],
        "from": [0, 0],
        "to": [6, 6],
        "polarity": ["positive", "negative"],
    })

    with pytest.raises(ValueError, match="Conflicting sentiment"):
        evaluator.validate_annotations(conflicting)


def test_validate_annotations_records_identical_duplicate_annotations():
    duplicated = pd.DataFrame({
        "Sentence": ["screen is good", "screen is good"],
        "Aspect Term": ["screen", "screen"],
        "from": [0, 0],
        "to": [6, 6],
        "polarity": ["positive", "positive"],
    })

    result = evaluator.validate_annotations(duplicated)

    assert result["duplicate_annotation_rows"] == 1
    assert result["duplicate_span_groups"] == 1


@pytest.mark.parametrize("domain", ["laptop", "restaurant"])
def test_evaluate_pipeline_records_reproducibility_provenance(
    domain,
    tmp_path,
    monkeypatch,
):
    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"
    processed_dir.mkdir()

    validation_path = processed_dir / f"validation_{domain}.csv"
    pd.DataFrame(
        {
            "Sentence": ["screen is good"],
            "Aspect Term": ["screen"],
            "from": [0],
            "to": [6],
            "polarity": ["positive"],
        }
    ).to_csv(validation_path, index=False)

    config = {
        "aspect_backend": "bilstm" if domain == "laptop" else "crf",
        "aspect_model_path": str(tmp_path / "missing_aspect"),
        "sentiment_model_path": str(tmp_path / "missing_sentiment.joblib"),
    }

    class FakePipeline:
        def predict(self, sentence):
            return {
                "sentence": sentence,
                "aspects": [
                    {
                        "term": "screen",
                        "from": 0,
                        "to": 6,
                        "sentiment": "positive",
                    }
                ],
            }

    monkeypatch.setattr(evaluator, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(evaluator, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(
        evaluator,
        "get_domain_config",
        lambda _domain: config,
    )
    monkeypatch.setattr(
        evaluator,
        "load_active_pipeline",
        lambda _domain: FakePipeline(),
    )

    summary = evaluator.evaluate_pipeline(domain)
    provenance = summary["provenance"]

    # Validation dataset fingerprint must match the actual evaluated CSV.
    dataset = provenance["validation_dataset"]
    expected_hash = hashlib.sha256(validation_path.read_bytes()).hexdigest()

    assert dataset["status"] == "available"
    assert dataset["sha256"] == expected_hash
    assert dataset["file_count"] == 1

    # Evaluator source must be fingerprinted.
    source = provenance["evaluator"]
    assert source["status"] == "available"
    assert (
        source["sha256"]
        == hashlib.sha256(Path(evaluator.__file__).resolve().read_bytes()).hexdigest()
    )

    # Git and environment collection must be present.
    assert "status" in provenance["source"]
    assert "commit" in provenance["source"]
    assert "dirty" in provenance["source"]
    assert "python" in provenance["environment"]
    assert "platform" in provenance["environment"]
    assert "packages" in provenance["environment"]
    assert isinstance(provenance["environment"]["packages"], dict)

    # Missing checkpoint paths must not prevent evaluation.
    assert provenance["checkpoints"]["aspect"]["status"] == "unavailable"
    assert provenance["checkpoints"]["aspect"]["sha256"] is None
    assert provenance["checkpoints"]["sentiment"]["status"] == "unavailable"
    assert provenance["checkpoints"]["sentiment"]["sha256"] is None

    # Persisted summary must contain the same provenance.
    saved_path = artifacts_dir / f"active_absa_{domain}_summary.json"
    saved_summary = json.loads(saved_path.read_text(encoding="utf-8"))

    assert saved_summary["provenance"] == provenance
