from pathlib import Path

import pandas as pd

from src.pipeline.absa_pipeline_experiment import ABSAPipeline
from src.pipeline.evaluate_pipeline import calculate_metrics, LABELS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def evaluate_pipeline():
    train_df = pd.read_csv(PROCESSED_DIR / "train_laptop.csv")
    validation_df = pd.read_csv(PROCESSED_DIR / "validation_laptop.csv")

    pipeline = ABSAPipeline()
    pipeline.fit(train_df)

    gold_aspects = set()
    predicted_aspects = set()

    gold_joint = set()
    predicted_joint = set()

    prediction_records = []

    for sentence, group in validation_df.groupby(
        "Sentence",
        sort=False,
    ):
        result = pipeline.predict(sentence)

        for _, row in group.iterrows():
            start = int(row["from"])
            end = int(row["to"])
            polarity = row["polarity"]

            gold_aspects.add((sentence, start, end))
            gold_joint.add((sentence, start, end, polarity))

        for aspect in result["aspects"]:
            start = aspect["from"]
            end = aspect["to"]
            sentiment = aspect["sentiment"]

            predicted_aspects.add((sentence, start, end))
            predicted_joint.add(
                (sentence, start, end, sentiment)
            )

            prediction_records.append({
                "Sentence": sentence,
                "Aspect Term": aspect["term"],
                "from": start,
                "to": end,
                "predicted_sentiment": sentiment,
            })

    aspect_metrics = calculate_metrics(
        gold_aspects,
        predicted_aspects,
    )

    joint_metrics = calculate_metrics(
        gold_joint,
        predicted_joint,
    )

    print("\n" + "=" * 65)
    print("END-TO-END ABSA VALIDATION — V1 SENTIMENT")
    print("=" * 65)

    print("Validation sentences:", validation_df["Sentence"].nunique())
    print("Gold aspects:", len(gold_aspects))
    print("Predicted aspects:", len(predicted_aspects))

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

        print(f"\n{label.upper()}")

        for key in ("Precision", "Recall", "F1"):
            print(f"  {key:<12}: {metrics[key]:.4f}")

        print(f"  {'Support':<12}: {len(gold_class)}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    predictions_df = pd.DataFrame(prediction_records)

    predictions_df.to_csv(
        ARTIFACTS_DIR / "end_to_end_v1_predictions.csv",
        index=False,
    )

    print("\nSaved predictions:")
    print(ARTIFACTS_DIR / "end_to_end_v1_predictions.csv")

    print("\n" + "=" * 65)


if __name__ == "__main__":
    evaluate_pipeline()
