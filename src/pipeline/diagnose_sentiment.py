from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.pipeline.absa_pipeline import ABSAPipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

LABELS = ["positive", "negative", "neutral", "conflict"]


def diagnose_sentiment():
    train_df = pd.read_csv(PROCESSED_DIR / "train_laptop.csv")
    validation_df = pd.read_csv(PROCESSED_DIR / "validation_laptop.csv")

    # Train the complete pipeline using training data only.
    pipeline = ABSAPipeline()
    pipeline.fit(train_df)

    gold_labels = []
    predicted_labels = []
    diagnostic_rows = []

    # Evaluate each unique validation sentence once.
    for sentence, group in validation_df.groupby(
        "Sentence",
        sort=False,
    ):
        result = pipeline.predict(sentence)

        # Gold annotations indexed by exact character span.
        gold_by_span = {}

        for _, row in group.iterrows():
            span = (int(row["from"]), int(row["to"]))
            polarity = row["polarity"]

            if span in gold_by_span and gold_by_span[span] != polarity:
                raise ValueError(
                    f"Conflicting gold labels for span {span}: {sentence}"
                )

            gold_by_span[span] = polarity

        # Predicted annotations indexed by exact character span.
        predicted_by_span = {
            (aspect["from"], aspect["to"]): aspect["sentiment"]
            for aspect in result["aspects"]
        }

        # Only evaluate aspects with exactly matching boundaries.
        matched_spans = set(gold_by_span) & set(predicted_by_span)

        for start, end in sorted(matched_spans):
            gold = gold_by_span[(start, end)]
            predicted = predicted_by_span[(start, end)]

            gold_labels.append(gold)
            predicted_labels.append(predicted)

            diagnostic_rows.append({
                "Sentence": sentence,
                "Aspect": sentence[start:end],
                "from": start,
                "to": end,
                "gold_sentiment": gold,
                "predicted_sentiment": predicted,
                "correct": gold == predicted,
            })

    if not gold_labels:
        raise RuntimeError("No exact-span matched aspects were found.")

    # Calculate diagnostic metrics.
    matrix = confusion_matrix(
        gold_labels,
        predicted_labels,
        labels=LABELS,
    )

    report = classification_report(
        gold_labels,
        predicted_labels,
        labels=LABELS,
        target_names=LABELS,
        zero_division=0,
    )

    accuracy = accuracy_score(gold_labels, predicted_labels)

    diagnostics = pd.DataFrame(diagnostic_rows)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = ARTIFACTS_DIR / "matched_aspect_sentiment_errors.csv"
    diagnostics.to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print("MATCHED-ASPECT SENTIMENT DIAGNOSTIC")
    print("=" * 65)

    print(f"Exact-span matched aspects: {len(gold_labels)}")
    print(f"Correct predictions:        {diagnostics['correct'].sum()}")
    print(f"Incorrect predictions:      {(~diagnostics['correct']).sum()}")
    print(f"Conditional accuracy:       {accuracy:.4f}")

    print("\nCONFUSION MATRIX")
    print("Rows = Gold | Columns = Predicted")
    print("-" * 65)

    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS,
    )
    print(matrix_df.to_string())

    print("\nCLASSIFICATION REPORT")
    print("-" * 65)
    print(report)

    print("\nMOST COMMON SENTIMENT ERRORS")
    print("-" * 65)

    errors = diagnostics[~diagnostics["correct"]]

    if errors.empty:
        print("No sentiment errors among matched aspects.")
    else:
        error_counts = (
            errors.groupby(
                ["gold_sentiment", "predicted_sentiment"]
            )
            .size()
            .sort_values(ascending=False)
        )

        print(error_counts.to_string())

    print(f"\nDiagnostic examples saved to: {output_file}")
    print("=" * 65)


if __name__ == "__main__":
    diagnose_sentiment()
