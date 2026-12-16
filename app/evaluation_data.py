from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

LABELS = ["positive", "negative", "neutral", "conflict"]


# Verified from reports/experiment_log.md
BASELINE_METRICS = {
    "aspect": {
        "precision": 0.7310,
        "recall": 0.6853,
        "f1": 0.7075,
    },
    "joint": {
        "precision": 0.4805,
        "recall": 0.4504,
        "f1": 0.4650,
    },
    "validation_sentences": 297,
    "gold_aspects": 464,
    "predicted_aspects": 435,
    "correct_joint_predictions": 209,
}


# Verified from notebooks/distilbert_experiments.ipynb, cells 27 and 29-30.
# Evaluated on the same 297 validation sentences as the CRF baseline.
DISTILBERT_METRICS = {
    "aspect": {
        "precision": 0.6476,
        "recall": 0.7565,
        "f1": 0.6978,
    },
    "joint": {
        "precision": 0.4170,
        "recall": 0.4871,
        "f1": 0.4493,
    },
    "validation_sentences": 297,
    "gold_aspects": 464,
    "predicted_aspects": 542,
    "correct_joint_predictions": 226,
    "matched_aspects": 351,
    "correct_matched_sentiments": 226,
    "incorrect_matched_sentiments": 125,
    "matched_sentiment_accuracy": 0.6439,
}


def load_distilbert_class_metrics():
    """Return DistilBERT joint aspect-sentiment metrics by class."""
    return pd.DataFrame([
        {
            "class": "positive",
            "support": 189,
            "TP": 108,
            "FP": 127,
            "FN": 81,
            "precision": 0.459574,
            "recall": 0.571429,
            "f1": 0.509434,
        },
        {
            "class": "negative",
            "support": 187,
            "TP": 98,
            "FP": 103,
            "FN": 89,
            "precision": 0.487562,
            "recall": 0.524064,
            "f1": 0.505155,
        },
        {
            "class": "neutral",
            "support": 81,
            "TP": 20,
            "FP": 78,
            "FN": 61,
            "precision": 0.204082,
            "recall": 0.246914,
            "f1": 0.223464,
        },
        {
            "class": "conflict",
            "support": 7,
            "TP": 0,
            "FP": 8,
            "FN": 7,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        },
    ])


def load_distilbert_confusion_matrix():
    """Return sentiment confusion matrix for exact-span matched aspects."""
    return pd.DataFrame(
        [
            [108, 20, 15, 2],
            [23, 98, 24, 1],
            [18, 18, 20, 0],
            [0, 2, 2, 0],
        ],
        index=LABELS,
        columns=LABELS,
    )


def load_experiment_summary():
    path = ARTIFACTS_DIR / "sentiment_feature_experiment_summary.csv"

    if not path.exists():
        raise FileNotFoundError(f"Experiment summary not found: {path}")

    return pd.read_csv(path)


def load_experiment_metrics():
    path = ARTIFACTS_DIR / "sentiment_feature_experiment_metrics.csv"

    if not path.exists():
        raise FileNotFoundError(f"Experiment metrics not found: {path}")

    return pd.read_csv(path)


def load_experiment_predictions(version="V0"):
    path = ARTIFACTS_DIR / "sentiment_feature_experiment_predictions.csv"

    if not path.exists():
        raise FileNotFoundError(f"Experiment predictions not found: {path}")

    predictions = pd.read_csv(path)

    return predictions[predictions["version"] == version].copy()


def calculate_sentiment_diagnostics(version="V0"):
    predictions = load_experiment_predictions(version)

    y_true = predictions["polarity"]
    y_pred = predictions["predicted"]

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS,
    )

    report_df = pd.DataFrame(report).transpose()

    return {
        "confusion_matrix": matrix_df,
        "classification_report": report_df,
        "predictions": predictions,
    }


def calculate_active_sentiment_diagnostics(domain):
    """Calculate sentiment diagnostics from the active model's held-out validation predictions."""
    _validate_domain(domain)

    config = get_domain_config(domain)
    sentiment_model_path = config.get("sentiment_model_path")

    if not sentiment_model_path:
        raise ValueError(f"No active sentiment checkpoint configured for {domain}.")

    predictions_path = (
        Path(sentiment_model_path).resolve().parent
        / "validation_predictions.csv"
    )

    if not predictions_path.is_file():
        raise FileNotFoundError(
            f"Validation predictions not found for active sentiment model: "
            f"{predictions_path}"
        )

    predictions = pd.read_csv(predictions_path)

    required_columns = {"polarity", "predicted"}
    missing_columns = required_columns - set(predictions.columns)

    if missing_columns:
        raise ValueError(
            f"Validation predictions are missing columns: {sorted(missing_columns)}"
        )

    if predictions.empty:
        raise ValueError("Active sentiment validation predictions are empty.")

    if predictions[list(required_columns)].isna().any().any():
        raise ValueError("Validation predictions contain missing sentiment labels.")

    for column in ("polarity", "predicted"):
        unexpected = set(predictions[column].unique()) - set(LABELS)
        if unexpected:
            raise ValueError(
                f"Unexpected labels in {column}: {sorted(unexpected)}"
            )

    y_true = predictions["polarity"]
    y_pred = predictions["predicted"]

    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )

    return {
        "confusion_matrix": pd.DataFrame(
            matrix,
            index=LABELS,
            columns=LABELS,
        ),
        "classification_report": pd.DataFrame(report).transpose(),
        "predictions": predictions,
    }


def load_end_to_end_class_metrics():
    path = ARTIFACTS_DIR / "end_to_end_v0_joint_class_metrics.csv"

    if not path.exists():
        raise FileNotFoundError(f"End-to-end class metrics not found: {path}")

    return pd.read_csv(path)


def load_end_to_end_confusion_matrix():
    path = ARTIFACTS_DIR / "end_to_end_v0_matched_confusion_matrix.csv"

    if not path.exists():
        raise FileNotFoundError(f"End-to-end confusion matrix not found: {path}")

    return pd.read_csv(path, index_col=0)


# --------------------------------------------------
# DOMAIN-AWARE AND ACTIVE MODEL EVALUATION
# --------------------------------------------------

import json

from src.experiments.model_registry import get_domain_config


SUPPORTED_DOMAINS = {"laptop", "restaurant"}


def _validate_domain(domain):
    if domain not in SUPPORTED_DOMAINS:
        raise ValueError(f"Unsupported evaluation domain: {domain}")


def load_historical_end_to_end_class_metrics(domain):
    """Load historical CRF/V0 joint metrics for the selected domain."""
    _validate_domain(domain)

    path = ARTIFACTS_DIR / f"end_to_end_v0_{domain}_joint_class_metrics.csv"

    if not path.is_file():
        raise FileNotFoundError(f"Historical metrics not found: {path}")

    return pd.read_csv(path)


def load_historical_end_to_end_confusion_matrix(domain):
    """Load historical CRF/V0 matched-aspect confusion matrix."""
    _validate_domain(domain)

    path = (
        ARTIFACTS_DIR
        / f"end_to_end_v0_{domain}_matched_confusion_matrix.csv"
    )

    if not path.is_file():
        raise FileNotFoundError(f"Historical confusion matrix not found: {path}")

    return pd.read_csv(path, index_col=0)


def load_historical_distilbert_hybrid_metrics(domain):
    """Load saved DistilBERT hybrid evaluation for the selected domain."""
    _validate_domain(domain)

    run_ids = {
        "laptop": "20261127T074340Z_distilbert_aspect_extraction_7b61bbaab5d9",
        "restaurant": "20261127T074435Z_distilbert_aspect_extraction_9ec0c0a6c4ec",
    }

    path = (
        ARTIFACTS_DIR
        / "runs"
        / run_ids[domain]
        / "evaluation"
        / "hybrid_metrics.json"
    )

    if not path.is_file():
        raise FileNotFoundError(f"Hybrid evaluation metrics not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)

    if metrics.get("domain") != domain:
        raise ValueError(f"Domain mismatch in evaluation artifact: {path}")

    return metrics


def load_active_model_metadata(domain):
    """
    Read metadata for the currently registered aspect and sentiment models.

    This function performs file reads only. It does not load model weights,
    train models, or run inference.
    """
    _validate_domain(domain)

    config = get_domain_config(domain)

    aspect_backend = config.get("aspect_backend")
    aspect_model_path = config.get("aspect_model_path")
    sentiment_model_path = config.get("sentiment_model_path")

    if not all((aspect_backend, aspect_model_path, sentiment_model_path)):
        raise ValueError(f"No complete active model configuration for {domain}.")

    aspect_checkpoint = Path(aspect_model_path)
    sentiment_checkpoint = Path(sentiment_model_path)

    if not aspect_checkpoint.exists():
        raise FileNotFoundError(
            f"Active aspect checkpoint not found: {aspect_checkpoint}"
        )

    if not sentiment_checkpoint.is_file():
        raise FileNotFoundError(
            f"Active sentiment checkpoint not found: {sentiment_checkpoint}"
        )

    aspect_run_file = (
        aspect_checkpoint.parent.parent.parent / "run.json"
    )
    sentiment_metadata_file = (
        sentiment_checkpoint.parent / "metadata.json"
    )

    if not aspect_run_file.is_file():
        raise FileNotFoundError(
            f"Aspect run metadata not found: {aspect_run_file}"
        )

    if not sentiment_metadata_file.is_file():
        raise FileNotFoundError(
            f"Sentiment metadata not found: {sentiment_metadata_file}"
        )

    with aspect_run_file.open("r", encoding="utf-8") as file:
        aspect_run = json.load(file)

    with sentiment_metadata_file.open("r", encoding="utf-8") as file:
        sentiment_metadata = json.load(file)

    aspect_result = aspect_run.get("results", {}).get(domain)

    if not aspect_result:
        raise ValueError(f"Aspect run has no results for {domain}.")

    if sentiment_metadata.get("domain") != domain:
        raise ValueError(f"Sentiment metadata domain mismatch for {domain}.")

    if aspect_run.get("model_family") != aspect_backend:
        raise ValueError(
            f"Active aspect backend does not match run metadata for {domain}."
        )

    return {
        "domain": domain,
        "aspect_backend": aspect_backend,
        "aspect_checkpoint": str(aspect_checkpoint),
        "aspect_run_id": aspect_run.get("run_id"),
        "aspect_created_at": aspect_run.get("created_at"),
        "aspect_validation": aspect_result.get("validation", {}),
        "sentiment_checkpoint": str(sentiment_checkpoint),
        "sentiment_run_id": sentiment_metadata.get("run_id"),
        "sentiment_model_family": sentiment_metadata.get("model_family"),
        "sentiment_model_version": sentiment_metadata.get("model_version"),
        "sentiment_validation": sentiment_metadata.get("validation", {}),
    }


def _get_distilbert_evaluation_dir(domain):
    """Return the saved DistilBERT evaluation directory for a domain."""
    _validate_domain(domain)

    run_ids = {
        "laptop": "20261127T074340Z_distilbert_aspect_extraction_7b61bbaab5d9",
        "restaurant": "20261127T074435Z_distilbert_aspect_extraction_9ec0c0a6c4ec",
    }

    path = ARTIFACTS_DIR / "runs" / run_ids[domain] / "evaluation"

    if not path.is_dir():
        raise FileNotFoundError(
            f"DistilBERT evaluation directory not found: {path}"
        )

    return path


def load_historical_distilbert_class_metrics(domain):
    """Load per-class joint metrics from the saved DistilBERT evaluation."""
    path = _get_distilbert_evaluation_dir(domain) / "per_class_joint_metrics.csv"

    if not path.is_file():
        raise FileNotFoundError(f"DistilBERT class metrics not found: {path}")

    return pd.read_csv(path)


def load_historical_distilbert_confusion_matrix(domain):
    """Load matched-aspect sentiment confusion matrix."""
    path = (
        _get_distilbert_evaluation_dir(domain)
        / "matched_sentiment_confusion_matrix.csv"
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"DistilBERT confusion matrix not found: {path}"
        )

    return pd.read_csv(path, index_col=0)
