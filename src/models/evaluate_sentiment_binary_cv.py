from pathlib import Path

import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.models.sentiment_baseline import (
    train_baseline,
    prepare_features,
)
from src.data.loader import load_laptop_train

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

LABELS = ["positive", "negative"]


def evaluate_cross_validation(n_splits=5, random_state=42):

    # Load original dataset.
    df = load_laptop_train()

    # Keep only positive and negative annotations.
    df = df[df["polarity"].isin(LABELS)].copy().reset_index(drop=True)

    X_groups = df["Sentence"]
    y = df["polarity"]

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    all_actual = []
    all_predictions = []

    fold_results = []
    prediction_records = []

    print("=" * 65)
    print("BINARY SENTIMENT: GROUPED STRATIFIED CROSS-VALIDATION")
    print("=" * 65)

    print("Total binary annotations:", len(df))
    print("Unique sentences:", df["Sentence"].nunique())
    print("Number of folds:", n_splits)

    print("\nClass distribution:")
    print(df["polarity"].value_counts())

    for fold, (train_indices, test_indices) in enumerate(
        splitter.split(df, y, groups=X_groups),
        start=1,
    ):

        train_df = df.iloc[train_indices].copy()
        test_df = df.iloc[test_indices].copy()

        train_groups = set(train_df["Sentence"])
        test_groups = set(test_df["Sentence"])

        overlap = train_groups & test_groups

        if overlap:
            raise ValueError(
                f"Sentence leakage detected in fold {fold}: {len(overlap)}"
            )

        # Train only on this fold's training data.
        model = train_baseline(train_df)

        predictions = model.predict(prepare_features(test_df))

        actual = test_df["polarity"].to_numpy()

        accuracy = accuracy_score(actual, predictions)

        precision, recall, f1, _ = precision_recall_fscore_support(
            actual,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0,
        )

        fold_results.append(
            {
                "fold": fold,
                "train_samples": len(train_df),
                "test_samples": len(test_df),
                "accuracy": accuracy,
                "macro_precision": precision,
                "macro_recall": recall,
                "macro_f1": f1,
            }
        )

        for row_index, (_, row), prediction in zip(
            test_indices,
            test_df.iterrows(),
            predictions,
        ):
            prediction_records.append(
                {
                    "row_index": row_index,
                    "fold": fold,
                    "sentence_id": row["id"],
                    "Sentence": row["Sentence"],
                    "Aspect Term": row["Aspect Term"],
                    "polarity": row["polarity"],
                    "predicted": prediction,
                    "correct": row["polarity"] == prediction,
                }
            )

        all_actual.extend(actual)
        all_predictions.extend(predictions)

        print(f"\nFOLD {fold}")
        print("-" * 65)
        print("Training annotations:", len(train_df))
        print("Test annotations:", len(test_df))
        print("Training unique sentences:", len(train_groups))
        print("Test unique sentences:", len(test_groups))
        print("Sentence overlap:", len(overlap))
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {f1:.4f}")

    results_df = pd.DataFrame(fold_results)
    predictions_df = pd.DataFrame(prediction_records)

    # Verify out-of-fold prediction integrity.
    if len(predictions_df) != len(df):
        raise ValueError(
            "Not every binary annotation received an out-of-fold prediction."
        )

    if predictions_df["row_index"].nunique() != len(df):
        raise ValueError(
            "Duplicate or missing binary out-of-fold predictions detected."
        )

    if set(predictions_df["polarity"].unique()) != set(LABELS):
        raise ValueError("Unexpected actual labels in predictions.")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    predictions_path = ARTIFACTS_DIR / "sentiment_binary_cv_predictions.csv"

    errors_path = ARTIFACTS_DIR / "sentiment_binary_cv_errors.csv"

    metrics_path = ARTIFACTS_DIR / "sentiment_binary_cv_metrics.csv"

    predictions_df.to_csv(predictions_path, index=False)

    predictions_df[~predictions_df["correct"]].to_csv(errors_path, index=False)

    results_df.to_csv(metrics_path, index=False)

    print("\nSaved artifacts:")
    print(predictions_path)
    print(errors_path)
    print(metrics_path)

    print("\n" + "=" * 65)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 65)

    print(results_df.to_string(index=False))

    print("\nMean fold metrics:")

    for column in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    ]:
        print(
            f"{column}: "
            f"{results_df[column].mean():.4f} "
            f"+/- {results_df[column].std(ddof=1):.4f}"
        )

    print("\n" + "=" * 65)
    print("AGGREGATED OUT-OF-FOLD CLASSIFICATION REPORT")
    print("=" * 65)

    print(
        classification_report(
            all_actual,
            all_predictions,
            labels=LABELS,
            zero_division=0,
        )
    )

    print("Aggregated confusion matrix:")
    print(
        confusion_matrix(
            all_actual,
            all_predictions,
            labels=LABELS,
        )
    )


if __name__ == "__main__":
    evaluate_cross_validation()
