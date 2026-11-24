
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from src.pipeline.absa_pipeline import ABSAPipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

LABELS = ["positive", "negative", "neutral", "conflict"]


def calculate_metrics(gold, predicted):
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


def evaluate_pipeline(domain="laptop"):
    if domain not in {"laptop", "restaurant"}:
        raise ValueError(
            f"Unsupported domain: {domain!r}. "
            "Choose 'laptop' or 'restaurant'."
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(
        PROCESSED_DIR / f"train_{domain}.csv"
    )
    validation_df = pd.read_csv(
        PROCESSED_DIR / f"validation_{domain}.csv"
    )

    pipeline = ABSAPipeline()
    pipeline.fit(train_df)

    gold_aspects = set()
    predicted_aspects = set()

    gold_joint = set()
    predicted_joint = set()

    gold_sentiment_by_span = {}
    predicted_sentiment_by_span = {}

    # Evaluate each unique sentence once.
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
            start = aspect["from"]
            end = aspect["to"]
            sentiment = aspect["sentiment"]

            span_key = (sentence, start, end)

            predicted_aspects.add(span_key)
            predicted_joint.add((*span_key, sentiment))
            predicted_sentiment_by_span[span_key] = sentiment

    # Overall exact-span aspect extraction metrics.
    aspect_metrics = calculate_metrics(
        gold_aspects,
        predicted_aspects,
    )

    # Joint exact-match metrics.
    joint_metrics = calculate_metrics(
        gold_joint,
        predicted_joint,
    )

    # Per-class joint metrics.
    class_results = []

    for label in LABELS:
        gold_class = {
            item for item in gold_joint if item[3] == label
        }

        predicted_class = {
            item for item in predicted_joint if item[3] == label
        }

        metrics = calculate_metrics(
            gold_class,
            predicted_class,
        )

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

    # Sentiment diagnostics only on exact-span matched aspects.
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

    matched_df = pd.DataFrame(matched_predictions)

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

    # Save evaluation artifacts.
    class_metrics_df.to_csv(
        ARTIFACTS_DIR / f"end_to_end_v0_{domain}_joint_class_metrics.csv",
        index=False,
    )

    matched_df.to_csv(
        ARTIFACTS_DIR / f"end_to_end_v0_{domain}_matched_predictions.csv",
        index=False,
    )

    confusion_df.to_csv(
        ARTIFACTS_DIR / f"end_to_end_v0_{domain}_matched_confusion_matrix.csv",
    )

    # Console output.
    print("\n" + "=" * 65)
    print(f"END-TO-END ABSA VALIDATION — V0 — {domain.upper()}")
    print("=" * 65)

    print(f"Validation sentences: {validation_df['Sentence'].nunique()}")
    print(f"Gold aspects:         {len(gold_aspects)}")
    print(f"Predicted aspects:    {len(predicted_aspects)}")

    print("\n1. ASPECT EXTRACTION — EXACT SPAN")
    print("-" * 65)

    for key, value in aspect_metrics.items():
        if key in ("Precision", "Recall", "F1"):
            print(f"{key:<15}: {value:.4f}")
        else:
            print(f"{key:<15}: {value}")

    print("\n2. JOINT ASPECT + SENTIMENT — EXACT MATCH")
    print("-" * 65)

    for key, value in joint_metrics.items():
        if key in ("Precision", "Recall", "F1"):
            print(f"{key:<15}: {value:.4f}")
        else:
            print(f"{key:<15}: {value}")

    print("\n3. PER-CLASS JOINT METRICS")
    print("-" * 65)
    print(class_metrics_df.round(4).to_string(index=False))

    print("\n4. MATCHED-ASPECT SENTIMENT CONFUSION MATRIX")
    print("-" * 65)
    print(confusion_df)

    print(f"\nExact-span matched aspects: {len(matched_df)}")
    print(
        "Correct matched sentiment predictions:",
        int(matched_df["correct"].sum()),
    )

    print("\nEvaluation artifacts saved in:", ARTIFACTS_DIR)
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the Traditional ML ABSA pipeline."
    )
    parser.add_argument(
        "--domain",
        choices=["laptop", "restaurant"],
        default="laptop",
        help="Dataset domain to evaluate.",
    )

    args = parser.parse_args()
    evaluate_pipeline(domain=args.domain)
