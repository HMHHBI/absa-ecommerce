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


@pytest.mark.parametrize(
    "domain,run_id",
    [
        ("laptop", "20261127T074340Z_distilbert_aspect_extraction_7b61bbaab5d9"),
        ("restaurant", "20261127T074435Z_distilbert_aspect_extraction_9ec0c0a6c4ec"),
    ],
)
def test_load_historical_distilbert_artifacts(
    domain, run_id, tmp_path, monkeypatch
):
    monkeypatch.setattr(evaluation, "ARTIFACTS_DIR", tmp_path)

    evaluation_dir = tmp_path / "runs" / run_id / "evaluation"
    evaluation_dir.mkdir(parents=True)

    hybrid = {
        "domain": domain,
        "aspect_metrics": {"F1": 0.75},
        "joint_metrics": {"F1": 0.50},
    }
    (evaluation_dir / "hybrid_metrics.json").write_text(
        json.dumps(hybrid),
        encoding="utf-8",
    )

    class_metrics = pd.DataFrame({
        "class": ["positive"],
        "support": [10],
        "f1": [0.75],
    })
    confusion = pd.DataFrame(
        [[8, 2], [1, 9]],
        index=["positive", "negative"],
        columns=["positive", "negative"],
    )

    class_metrics.to_csv(
        evaluation_dir / "per_class_joint_metrics.csv",
        index=False,
    )
    confusion.to_csv(
        evaluation_dir / "matched_sentiment_confusion_matrix.csv"
    )

    assert evaluation.load_historical_distilbert_hybrid_metrics(domain) == hybrid

    pd.testing.assert_frame_equal(
        evaluation.load_historical_distilbert_class_metrics(domain),
        class_metrics,
    )
    pd.testing.assert_frame_equal(
        evaluation.load_historical_distilbert_confusion_matrix(domain),
        confusion,
    )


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
        (evaluation.load_historical_distilbert_hybrid_metrics, ("tablet",)),
        (evaluation.load_historical_distilbert_class_metrics, ("tablet",)),
        (evaluation.load_historical_distilbert_confusion_matrix, ("tablet",)),
        (evaluation.load_active_model_metadata, ("tablet",)),
    ],
)
def test_domain_aware_loaders_reject_unsupported_domain(loader, args):
    with pytest.raises(ValueError, match="Unsupported evaluation domain"):
        loader(*args)


def test_historical_distilbert_loader_rejects_domain_mismatch(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(evaluation, "ARTIFACTS_DIR", tmp_path)

    run_id = "20261127T074340Z_distilbert_aspect_extraction_7b61bbaab5d9"
    evaluation_dir = tmp_path / "runs" / run_id / "evaluation"
    evaluation_dir.mkdir(parents=True)

    (evaluation_dir / "hybrid_metrics.json").write_text(
        json.dumps({"domain": "restaurant"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Domain mismatch"):
        evaluation.load_historical_distilbert_hybrid_metrics("laptop")
