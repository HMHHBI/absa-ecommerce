from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

LABELS = ["positive", "negative", "neutral", "conflict"]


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


def load_active_model_metadata(domain):
    """
    Read metadata for the currently registered aspect and sentiment models.

    Supports legacy checkpoint metadata.json and current experiment run.json.
    This function performs file reads only; it does not load model weights,
    train models, or run inference.
    """
    _validate_domain(domain)

    config = get_domain_config(domain)

    aspect_backend = config.get("aspect_backend")
    aspect_model_path = config.get("aspect_model_path")
    sentiment_backend = config.get("sentiment_backend")
    sentiment_model_path = config.get("sentiment_model_path")

    if not all((aspect_backend, aspect_model_path, sentiment_model_path)):
        raise ValueError(f"No complete active model configuration for {domain}.")

    aspect_checkpoint = Path(aspect_model_path)
    sentiment_checkpoint = Path(sentiment_model_path)

    if not aspect_checkpoint.exists():
        raise FileNotFoundError(
            f"Active aspect checkpoint not found: {aspect_checkpoint}"
        )

    if not sentiment_checkpoint.exists():
        raise FileNotFoundError(
            f"Active sentiment checkpoint not found: {sentiment_checkpoint}"
        )

    aspect_run_file = aspect_checkpoint.parent.parent.parent / "run.json"
    sentiment_metadata_file = sentiment_checkpoint.parent / "metadata.json"
    sentiment_run_file = sentiment_checkpoint.parent.parent.parent / "run.json"

    if not aspect_run_file.is_file():
        raise FileNotFoundError(f"Aspect run metadata not found: {aspect_run_file}")

    with aspect_run_file.open("r", encoding="utf-8") as file:
        aspect_run = json.load(file)

    aspect_result = aspect_run.get("results", {}).get(domain)

    if not aspect_result:
        raise ValueError(f"Aspect run has no results for {domain}.")

    if aspect_run.get("model_family") != aspect_backend:
        raise ValueError(
            f"Active aspect backend does not match run metadata for {domain}."
        )

    # Legacy format: metadata.json inside the sentiment checkpoint.
    if sentiment_metadata_file.is_file():
        with sentiment_metadata_file.open("r", encoding="utf-8") as file:
            sentiment_metadata = json.load(file)

        if sentiment_metadata.get("domain") != domain:
            raise ValueError(f"Sentiment metadata domain mismatch for {domain}.")

        if (
            sentiment_backend
            and sentiment_metadata.get("model_family") != sentiment_backend
        ):
            raise ValueError(
                f"Active sentiment backend does not match metadata for {domain}."
            )

        sentiment_validation = sentiment_metadata.get("validation", {})
        sentiment_run_id = sentiment_metadata.get("run_id")
        sentiment_model_family = sentiment_metadata.get("model_family")
        sentiment_model_version = sentiment_metadata.get("model_version")

    # Current format: run.json at the experiment run root.
    elif sentiment_run_file.is_file():
        with sentiment_run_file.open("r", encoding="utf-8") as file:
            sentiment_run = json.load(file)

        if domain not in sentiment_run.get("domains", []):
            raise ValueError(f"Sentiment run does not include domain {domain}.")

        if domain not in sentiment_run.get("results", {}):
            raise ValueError(f"Sentiment run has no results for {domain}.")

        if sentiment_run.get("task") != "sentiment_classification":
            raise ValueError("Active sentiment run has an unexpected task.")

        if sentiment_run.get("model_family") != sentiment_backend:
            raise ValueError(
                f"Active sentiment backend does not match run metadata for {domain}."
            )

        if sentiment_run.get("status") != "completed":
            raise ValueError("Active sentiment run is not completed.")

        sentiment_result = sentiment_run["results"][domain]

        # Verify the run result identifies the registered checkpoint.
        recorded_checkpoint = sentiment_result.get("checkpoint")
        if recorded_checkpoint:
            recorded_path = Path(recorded_checkpoint)
            if not recorded_path.is_absolute():
                recorded_path = PROJECT_ROOT / recorded_path

            if recorded_path.resolve() != sentiment_checkpoint.resolve():
                raise ValueError(
                    f"Sentiment checkpoint does not match run metadata for {domain}."
                )

        # Resolve the config snapshot relative to the project root.
        config_snapshot = sentiment_run.get("config_snapshot")
        snapshot = {}

        if config_snapshot:
            config_path = Path(config_snapshot)
            if not config_path.is_absolute():
                config_path = PROJECT_ROOT / config_path

            if config_path.is_file():
                with config_path.open("r", encoding="utf-8") as file:
                    snapshot = json.load(file)

        sentiment_validation = {
            key: sentiment_result[key]
            for key in ("accuracy", "macro_f1", "weighted_f1")
            if key in sentiment_result
        }
        sentiment_run_id = sentiment_run.get("run_id")
        sentiment_model_family = sentiment_run.get("model_family")
        sentiment_model_version = snapshot.get("model_version") or snapshot.get(
            "model_name"
        )

    else:
        raise FileNotFoundError(
            f"Sentiment metadata not found: "
            f"{sentiment_metadata_file} or {sentiment_run_file}"
        )

    return {
        "domain": domain,
        "aspect_backend": aspect_backend,
        "aspect_checkpoint": str(aspect_checkpoint),
        "aspect_run_id": aspect_run.get("run_id"),
        "aspect_created_at": aspect_run.get("created_at"),
        "aspect_validation": aspect_result.get("validation", {}),
        "sentiment_checkpoint": str(sentiment_checkpoint),
        "sentiment_run_id": sentiment_run_id,
        "sentiment_model_family": sentiment_model_family,
        "sentiment_model_version": sentiment_model_version,
        "sentiment_validation": sentiment_validation,
    }
