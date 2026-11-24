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
