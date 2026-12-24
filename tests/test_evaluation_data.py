import json

import pandas as pd
import pytest

import app.evaluation_data as evaluation


@pytest.mark.parametrize("domain", ["laptop", "restaurant"])
def test_load_historical_end_to_end_artifacts(domain, tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ARTIFACTS_DIR", tmp_path)

    metrics = pd.DataFrame({
        "class": ["positive"],
        "support": [10],
        "TP": [8],
        "FP": [2],
        "FN": [2],
        "precision": [0.8],
        "recall": [0.8],
        "f1": [0.8],
    })
    matrix = pd.DataFrame(
        [[8, 2], [1, 9]],
        index=["positive", "negative"],
        columns=["positive", "negative"],
    )

    metrics.to_csv(
        tmp_path / f"end_to_end_v0_{domain}_joint_class_metrics.csv",
        index=False,
    )
    matrix.to_csv(
        tmp_path / f"end_to_end_v0_{domain}_matched_confusion_matrix.csv"
    )

    loaded_metrics = evaluation.load_historical_end_to_end_class_metrics(domain)
    loaded_matrix = evaluation.load_historical_end_to_end_confusion_matrix(domain)

    pd.testing.assert_frame_equal(loaded_metrics, metrics)
    pd.testing.assert_frame_equal(loaded_matrix, matrix)


def test_load_active_model_metadata(tmp_path, monkeypatch):
    aspect_checkpoint = (
        tmp_path / "aspect_run" / "models" / "laptop" / "best_model"
    )
    aspect_checkpoint.mkdir(parents=True)

    sentiment_checkpoint = (
        tmp_path / "sentiment_run" / "models" / "laptop" / "sentiment_model.joblib"
    )
    sentiment_checkpoint.parent.mkdir(parents=True)
    sentiment_checkpoint.write_bytes(b"test-checkpoint")

    aspect_run = {
        "run_id": "aspect-test-run",
        "created_at": "2026-12-12",
        "model_family": "distilbert",
        "results": {
            "laptop": {
                "validation": {
                    "sentence_count": 100,
                    "aspect_count": 120,
                    "exact_span_metrics": {"f1": 0.77},
                }
            }
        },
    }

    sentiment_metadata = {
        "run_id": "sentiment-test-run",
        "domain": "laptop",
        "model_family": "logistic_regression",
        "model_version": "V0",
        "validation": {
            "sentence_count": 100,
            "annotation_count": 120,
            "macro_f1": 0.48,
        },
    }

    (tmp_path / "aspect_run" / "run.json").write_text(
        json.dumps(aspect_run),
        encoding="utf-8",
    )
    (sentiment_checkpoint.parent / "metadata.json").write_text(
        json.dumps(sentiment_metadata),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        evaluation,
        "get_domain_config",
        lambda domain: {
            "aspect_backend": "distilbert",
            "aspect_model_path": str(aspect_checkpoint),
            "sentiment_model_path": str(sentiment_checkpoint),
        },
    )

    result = evaluation.load_active_model_metadata("laptop")

    assert result["aspect_run_id"] == "aspect-test-run"
    assert result["sentiment_run_id"] == "sentiment-test-run"
    assert result["aspect_validation"]["exact_span_metrics"]["f1"] == 0.77
    assert result["sentiment_validation"]["macro_f1"] == 0.48


@pytest.mark.parametrize(
    "loader,args",
    [
        (evaluation.load_historical_end_to_end_class_metrics, ("tablet",)),
        (evaluation.load_historical_end_to_end_confusion_matrix, ("tablet",)),
        (evaluation.load_active_model_metadata, ("tablet",)),
    ],
)
def test_domain_aware_loaders_reject_unsupported_domain(loader, args):
    with pytest.raises(ValueError, match="Unsupported evaluation domain"):
        loader(*args)


def test_load_active_neural_sentiment_run_metadata(tmp_path, monkeypatch):
    aspect_checkpoint = tmp_path / "aspect_run" / "models" / "laptop" / "best_model"
    aspect_checkpoint.mkdir(parents=True)

    sentiment_run_dir = tmp_path / "sentiment_run"
    sentiment_checkpoint = sentiment_run_dir / "models" / "laptop" / "best_model"
    sentiment_checkpoint.mkdir(parents=True)

    aspect_run = {
        "run_id": "aspect-run",
        "model_family": "distilbert",
        "results": {
            "laptop": {
                "validation": {
                    "sentence_count": 297,
                    "aspect_count": 464,
                    "exact_span_metrics": {"f1": 0.77},
                }
            }
        },
    }

    sentiment_run = {
        "run_id": "sentiment-run",
        "model_family": "distilbert",
        "task": "sentiment_classification",
        "status": "completed",
        "domains": ["laptop"],
        "config_snapshot": "artifacts/runs/sentiment_run/config.json",
        "results": {
            "laptop": {
                "domain": "laptop",
                "checkpoint": (
                    "sentiment_run/models/laptop/best_model"
                ),
                "accuracy": 0.7318,
                "macro_f1": 0.6037,
                "weighted_f1": 0.7262,
            }
        },
    }

    config_path = tmp_path / "artifacts" / "runs" / "sentiment_run" / "config.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        json.dumps({"model_name": "distilbert-base-uncased"}),
        encoding="utf-8",
    )

    aspect_run_file = tmp_path / "aspect_run" / "run.json"
    aspect_run_file.write_text(json.dumps(aspect_run), encoding="utf-8")

    sentiment_run_file = sentiment_run_dir / "run.json"
    sentiment_run_file.write_text(json.dumps(sentiment_run), encoding="utf-8")

    monkeypatch.setattr(evaluation, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        evaluation,
        "get_domain_config",
        lambda domain: {
            "aspect_backend": "distilbert",
            "aspect_model_path": str(aspect_checkpoint),
            "sentiment_backend": "distilbert",
            "sentiment_model_path": str(sentiment_checkpoint),
        },
    )

    result = evaluation.load_active_model_metadata("laptop")

    assert result["sentiment_run_id"] == "sentiment-run"
    assert result["sentiment_model_family"] == "distilbert"
    assert result["sentiment_model_version"] == "distilbert-base-uncased"
    assert result["sentiment_validation"]["accuracy"] == 0.7318
    assert result["sentiment_validation"]["macro_f1"] == 0.6037
    assert result["sentiment_validation"]["weighted_f1"] == 0.7262
    assert "annotation_count" not in result["sentiment_validation"]
    assert "sentence_count" not in result["sentiment_validation"]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("domains", ["restaurant"], "does not include domain"),
        ("task", "aspect_extraction", "unexpected task"),
        ("model_family", "bilstm", "does not match run metadata"),
        ("status", "running", "not completed"),
    ],
)
def test_neural_sentiment_metadata_rejects_invalid_run(
    tmp_path, monkeypatch, field, value, message
):
    aspect_checkpoint = tmp_path / "aspect_run" / "models" / "laptop" / "best_model"
    aspect_checkpoint.mkdir(parents=True)

    sentiment_run_dir = tmp_path / "sentiment_run"
    sentiment_checkpoint = sentiment_run_dir / "models" / "laptop" / "best_model"
    sentiment_checkpoint.mkdir(parents=True)

    aspect_run = {
        "run_id": "aspect-run",
        "model_family": "distilbert",
        "results": {"laptop": {"validation": {}}},
    }

    sentiment_run = {
        "run_id": "sentiment-run",
        "model_family": "distilbert",
        "task": "sentiment_classification",
        "status": "completed",
        "domains": ["laptop"],
        "results": {
            "laptop": {
                "checkpoint": (
                    "artifacts/runs/sentiment_run/" "models/laptop/best_model"
                ),
                "macro_f1": 0.60,
            }
        },
    }
    sentiment_run[field] = value

    (tmp_path / "aspect_run" / "run.json").write_text(
        json.dumps(aspect_run), encoding="utf-8"
    )
    (sentiment_run_dir / "run.json").write_text(
        json.dumps(sentiment_run), encoding="utf-8"
    )

    monkeypatch.setattr(evaluation, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        evaluation,
        "get_domain_config",
        lambda domain: {
            "aspect_backend": "distilbert",
            "aspect_model_path": str(aspect_checkpoint),
            "sentiment_backend": "distilbert",
            "sentiment_model_path": str(sentiment_checkpoint),
        },
    )

    with pytest.raises(ValueError, match=message):
        evaluation.load_active_model_metadata("laptop")
