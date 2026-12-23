"""Evaluate the currently registered ABSA pipeline without training."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from src.experiments.model_registry import get_domain_config
from src.pipeline.model_loader import load_active_pipeline

from src.experiments.run_manager import (
    collect_environment,
    collect_source_revision,
    describe_path,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

DOMAINS = {"laptop", "restaurant"}
LABELS = ["positive", "negative", "neutral", "conflict"]


def calculate_metrics(gold, predicted):
    """Calculate exact-match precision, recall and F1."""
    tp = len(gold & predicted)
    fp = len(predicted - gold)
    fn = len(gold - predicted)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def validate_annotations(validation_df):
    """Validate offsets, labels and duplicate-span consistency."""
    required = {
        "Sentence",
        "Aspect Term",
        "from",
        "to",
        "polarity",
    }
    missing = required - set(validation_df.columns)

    if missing:
        raise ValueError(
            f"Validation data is missing columns: {sorted(missing)}"
        )

    if validation_df.empty:
        raise ValueError("Validation dataframe cannot be empty.")

    seen = {}
    duplicate_rows = 0
    duplicate_groups = set()

    for index, row in validation_df.iterrows():
        sentence = row["Sentence"]
        aspect = row["Aspect Term"]
        polarity = row["polarity"]

        if not isinstance(sentence, str) or not isinstance(aspect, str):
            raise ValueError(
                f"Invalid sentence or aspect text at validation row {index}."
            )

        if polarity not in LABELS:
            raise ValueError(
                f"Unsupported polarity at validation row {index}: {polarity!r}"
            )

        try:
            start = int(row["from"])
            end = int(row["to"])
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f"Invalid aspect offsets at validation row {index}."
            ) from error

        if start < 0 or end <= start or end > len(sentence):
            raise ValueError(
                f"Invalid aspect boundaries at validation row {index}: "
                f"({start}, {end}) for sentence length {len(sentence)}."
            )

        if sentence[start:end] != aspect:
            raise ValueError(
                f"Aspect text does not match its offsets at validation "
                f"row {index}: expected {aspect!r}, "
                f"found {sentence[start:end]!r}."
            )

        span_key = (sentence, start, end)

        if span_key in seen:
            duplicate_rows += 1
            duplicate_groups.add(span_key)

            if seen[span_key] != polarity:
                raise ValueError(
                    "Conflicting sentiment annotations for the same "
                    f"aspect span at validation row {index}: {span_key}."
                )
        else:
            seen[span_key] = polarity

    return {
        "duplicate_annotation_rows": duplicate_rows,
        "duplicate_span_groups": len(duplicate_groups),
    }


def evaluate_pipeline(domain="laptop"):
    """Evaluate the active registered models for one domain."""
    if domain not in DOMAINS:
        raise ValueError(
            f"Unsupported domain: {domain!r}. "
            "Choose 'laptop' or 'restaurant'."
        )

    validation_path = PROCESSED_DIR / f"validation_{domain}.csv"
    validation_df = pd.read_csv(validation_path)

    annotation_integrity = validate_annotations(validation_df)

    # Load the registered models. Do not fit or retrain anything.
    config = get_domain_config(domain)
    pipeline = load_active_pipeline(domain)

    gold_aspects = set()
    predicted_aspects = set()
    gold_joint = set()
    predicted_joint = set()

    gold_sentiment_by_span = {}
    predicted_sentiment_by_span = {}

    # Each unique sentence is passed to the active pipeline once.
    for sentence, group in validation_df.groupby(
        "Sentence",
        sort=False,
    ):
        result = pipeline.predict(sentence)

        for _, row in group.iterrows():
            start = int(row["from"])
            end = int(row["to"])
            polarity = row["polarity"]
            span_key = (sentence, start, end)

            gold_aspects.add(span_key)
            gold_joint.add((*span_key, polarity))
            gold_sentiment_by_span[span_key] = polarity

        for aspect in result["aspects"]:
            start = int(aspect["from"])
            end = int(aspect["to"])
            sentiment = aspect["sentiment"]

            if sentiment not in LABELS:
                raise ValueError(
                    f"Active pipeline returned unsupported sentiment: "
                    f"{sentiment!r}"
                )

            if start < 0 or end <= start or end > len(sentence):
                raise ValueError(
                    "Active pipeline returned invalid aspect boundaries: "
                    f"({start}, {end})."
                )

            span_key = (sentence, start, end)
            predicted_aspects.add(span_key)
            predicted_joint.add((*span_key, sentiment))
            predicted_sentiment_by_span[span_key] = sentiment

    aspect_metrics = calculate_metrics(
        gold_aspects,
        predicted_aspects,
    )
    joint_metrics = calculate_metrics(
        gold_joint,
        predicted_joint,
    )

    # Per-class joint exact-match metrics.
    class_results = []

    for label in LABELS:
        gold_class = {
            item for item in gold_joint if item[3] == label
        }
        predicted_class = {
            item for item in predicted_joint if item[3] == label
        }
        metrics = calculate_metrics(gold_class, predicted_class)

        class_results.append({
            "class": label,
            "support": len(gold_class),
            "TP": metrics["TP"],
            "FP": metrics["FP"],
            "FN": metrics["FN"],
            "precision": metrics["Precision"],
            "recall": metrics["Recall"],
            "f1": metrics["F1"],
        })

    class_metrics_df = pd.DataFrame(class_results)

    # Conditional sentiment diagnostics: only exact-span matches.
    matched_spans = gold_aspects & predicted_aspects
    matched_predictions = []

    for span_key in sorted(matched_spans):
        sentence, start, end = span_key
        gold_sentiment = gold_sentiment_by_span[span_key]
        predicted_sentiment = predicted_sentiment_by_span[span_key]

        matched_predictions.append({
            "Sentence": sentence,
            "Aspect": sentence[start:end],
            "from": start,
            "to": end,
            "gold_sentiment": gold_sentiment,
            "predicted_sentiment": predicted_sentiment,
            "correct": gold_sentiment == predicted_sentiment,
        })

    matched_columns = [
        "Sentence",
        "Aspect",
        "from",
        "to",
        "gold_sentiment",
        "predicted_sentiment",
        "correct",
    ]
    matched_df = pd.DataFrame(
        matched_predictions,
        columns=matched_columns,
    )

    if matched_df.empty:
        matrix = [[0 for _ in LABELS] for _ in LABELS]
    else:
        matrix = confusion_matrix(
            matched_df["gold_sentiment"],
            matched_df["predicted_sentiment"],
            labels=LABELS,
        )
    confusion_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS,
    )
    confusion_df.index.name = "Actual"
    confusion_df.columns.name = "Predicted"

    matched_count = len(matched_df)
    correct_matched_sentiment = (
        int(matched_df["correct"].sum()) if matched_count else 0
    )

    provenance = {
        "source": collect_source_revision(),
        "environment": collect_environment(),
        "validation_dataset": describe_path(validation_path),
        "evaluator": describe_path(Path(__file__).resolve()),
        "checkpoints": {
            "aspect": describe_path(config["aspect_model_path"]),
            "sentiment": describe_path(config["sentiment_model_path"]),
        },
    }

    summary = {
        "evaluation_type": "active_registered_hybrid_absa",
        "domain": domain,
        "model_configuration": {
            "aspect_backend": config["aspect_backend"],
            "aspect_model_path": config["aspect_model_path"],
            "sentiment_model_path": config["sentiment_model_path"],
        },
        "provenance": provenance,
        "validation_population": {
            "annotation_rows": len(validation_df),
            "unique_sentences": int(validation_df["Sentence"].nunique()),
            "unique_gold_aspects": len(gold_aspects),
            "duplicate_annotation_rows": (
                annotation_integrity["duplicate_annotation_rows"]
            ),
            "duplicate_span_groups": (annotation_integrity["duplicate_span_groups"]),
            "predicted_aspects": len(predicted_aspects),
            "exact_span_matched_aspects": matched_count,
        },
        "aspect_exact_span_metrics": aspect_metrics,
        "joint_exact_match_metrics": joint_metrics,
        "matched_aspect_sentiment": {
            "correct_predictions": correct_matched_sentiment,
            "accuracy": (
                correct_matched_sentiment / matched_count if matched_count else 0.0
            ),
            "interpretation": (
                "Conditional on exact aspect-span extraction; "
                "not the end-to-end joint score."
            ),
        },
        "per_class_joint_metrics": class_results,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    prefix = f"active_absa_{domain}"

    class_metrics_df.to_csv(
        ARTIFACTS_DIR / f"{prefix}_joint_class_metrics.csv",
        index=False,
    )
    matched_df.to_csv(
        ARTIFACTS_DIR / f"{prefix}_matched_predictions.csv",
        index=False,
    )
    confusion_df.to_csv(
        ARTIFACTS_DIR / f"{prefix}_matched_confusion_matrix.csv",
    )
    (ARTIFACTS_DIR / f"{prefix}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print(f"ACTIVE HYBRID ABSA VALIDATION — {domain.upper()}")
    print("=" * 68)
    print("Active aspect backend:", config["aspect_backend"])
    print("Validation rows:", len(validation_df))
    print("Unique validation sentences:", validation_df["Sentence"].nunique())
    print("Unique gold aspects:", len(gold_aspects))
    print("Duplicate annotation rows:", annotation_integrity[
        "duplicate_annotation_rows"
    ])
    print("Predicted aspects:", len(predicted_aspects))
    print("Exact-span matched aspects:", matched_count)

    print("\n1. ASPECT EXTRACTION — EXACT SPAN")
    print(pd.Series(aspect_metrics).to_string())

    print("\n2. JOINT ASPECT + SENTIMENT — EXACT MATCH")
    print(pd.Series(joint_metrics).to_string())

    print("\n3. PER-CLASS JOINT METRICS")
    print(class_metrics_df.round(4).to_string(index=False))

    print("\n4. MATCHED-ASPECT SENTIMENT CONFUSION MATRIX")
    print(confusion_df)
    print(
        "\nMatched-aspect sentiment accuracy:",
        f"{summary['matched_aspect_sentiment']['accuracy']:.4f}",
    )
    print(
        "Note: matched-aspect sentiment accuracy is conditional on "
        "exact aspect extraction."
    )

    print("\nEvaluation artifacts saved in:", ARTIFACTS_DIR)
    print("Summary:", ARTIFACTS_DIR / f"{prefix}_summary.json")
    print("=" * 68)

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate active registered hybrid ABSA models."
    )
    parser.add_argument(
        "--domain",
        choices=sorted(DOMAINS),
        default="laptop",
        help="Domain to evaluate using its active registered models.",
    )
    args = parser.parse_args()
    evaluate_pipeline(domain=args.domain)
