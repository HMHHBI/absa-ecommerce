from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

from src.models.sentiment_baseline import prepare_features
from src.preprocessing.bio import tokenize_with_offsets


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

LABELS = ["positive", "negative", "neutral", "conflict"]

NEGATION_CUES = {
    "not", "no", "never", "n't", "cannot",
    "without", "hardly", "rarely", "barely",
    "neither", "nor",
}


def prepare_experimental_features(df, version):
    """
    V0: Existing baseline features.
    V1: Baseline + three-token local context.
    V2: V1 + local negation indicators.
    """
    base_features = prepare_features(df)

    if version == "V0":
        return base_features

    features = []

    for (_, row), base_text in zip(df.iterrows(), base_features):
        sentence = str(row["Sentence"])
        start = int(row["from"])
        end = int(row["to"])

        tokens = tokenize_with_offsets(sentence)

        left_context = [
            item["token"]
            for item in tokens
            if item["end"] <= start
        ][-3:]

        right_context = [
            item["token"]
            for item in tokens
            if item["start"] >= end
        ][:3]

        local_tokens = left_context + right_context

        local_context = (
            " ".join(left_context) + " "
            + " ".join(right_context)
        ).strip()

        experimental_text = (
            base_text
            + " local_context: "
            + local_context
        )

        if version == "V2":
            cues = [
                token.lower()
                for token in local_tokens
                if token.lower() in NEGATION_CUES
            ]

            experimental_text += (
                " negation_present: "
                + ("yes" if cues else "no")
                + " negation_cues: "
                + " ".join(cues)
            )

        features.append(experimental_text)

    return features


def train_experimental_model(train_df, version):
    X_train = prepare_experimental_features(train_df, version)
    y_train = train_df["polarity"]

    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=2,
                max_features=20000,
                sublinear_tf=True,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                max_features=30000,
                sublinear_tf=True,
            ),
        ),
    ])

    model = Pipeline([
        ("features", features),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    model.fit(X_train, y_train)
    return model


def evaluate_experiments(n_splits=5, random_state=42):
    df = pd.read_csv(PROCESSED_DIR / "train_laptop.csv").reset_index(drop=True)

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    versions = ["V0", "V1", "V2"]

    fold_results = []
    prediction_records = []

    print("=" * 70)
    print("SENTIMENT FEATURE EXPERIMENT")
    print("=" * 70)
    print("Training annotations:", len(df))
    print("Unique sentences:", df["Sentence"].nunique())
    print("Folds:", n_splits)

    # Generate folds once so every version uses identical partitions.
    folds = list(
        splitter.split(
            df,
            df["polarity"],
            groups=df["Sentence"],
        )
    )

    for version in versions:
        print(f"\n{'=' * 70}")
        print(f"EXPERIMENT: {version}")
        print("=" * 70)

        all_actual = []
        all_predictions = []

        for fold, (train_indices, test_indices) in enumerate(folds, start=1):
            train_df = df.iloc[train_indices].copy()
            test_df = df.iloc[test_indices].copy()

            train_groups = set(train_df["Sentence"])
            test_groups = set(test_df["Sentence"])

            if train_groups & test_groups:
                raise ValueError(f"Sentence leakage in fold {fold}")

            model = train_experimental_model(train_df, version)

            X_test = prepare_experimental_features(test_df, version)
            predictions = model.predict(X_test)
            actual = test_df["polarity"].to_numpy()

            precision, recall, f1, _ = precision_recall_fscore_support(
                actual,
                predictions,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )

            accuracy = accuracy_score(actual, predictions)

            fold_results.append({
                "version": version,
                "fold": fold,
                "train_samples": len(train_df),
                "test_samples": len(test_df),
                "conflict_test_samples": int(
                    (test_df["polarity"] == "conflict").sum()
                ),
                "accuracy": accuracy,
                "macro_precision": precision,
                "macro_recall": recall,
                "macro_f1": f1,
            })

            for row_index, prediction in zip(test_indices, predictions):
                row = df.iloc[row_index]

                prediction_records.append({
                    "version": version,
                    "row_index": row_index,
                    "fold": fold,
                    "Sentence": row["Sentence"],
                    "Aspect Term": row["Aspect Term"],
                    "polarity": row["polarity"],
                    "predicted": prediction,
                    "correct": row["polarity"] == prediction,
                })

            all_actual.extend(actual)
            all_predictions.extend(predictions)

            print(
                f"Fold {fold}: "
                f"accuracy={accuracy:.4f}, "
                f"macro_f1={f1:.4f}, "
                f"conflict_support="
                f"{(test_df['polarity'] == 'conflict').sum()}"
            )

        print("\nAggregated out-of-fold report:")
        print(
            classification_report(
                all_actual,
                all_predictions,
                labels=LABELS,
                zero_division=0,
            )
        )

        print("Confusion matrix:")
        print(confusion_matrix(
            all_actual,
            all_predictions,
            labels=LABELS,
        ))

    results_df = pd.DataFrame(fold_results)
    predictions_df = pd.DataFrame(prediction_records)

    # Verify every annotation received one prediction per version.
    expected_predictions = len(df) * len(versions)

    if len(predictions_df) != expected_predictions:
        raise ValueError("Missing or duplicate out-of-fold predictions.")

    if predictions_df.duplicated(["version", "row_index"]).any():
        raise ValueError("Duplicate out-of-fold prediction detected.")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        ARTIFACTS_DIR / "sentiment_feature_experiment_metrics.csv",
        index=False,
    )

    predictions_df.to_csv(
        ARTIFACTS_DIR / "sentiment_feature_experiment_predictions.csv",
        index=False,
    )

    summary = (
        results_df.groupby("version")
        .agg(
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_macro_f1=("macro_f1", "mean"),
            std_macro_f1=("macro_f1", "std"),
            mean_macro_precision=("macro_precision", "mean"),
            mean_macro_recall=("macro_recall", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(
        ARTIFACTS_DIR / "sentiment_feature_experiment_summary.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("FINAL EXPERIMENT COMPARISON")
    print("=" * 70)
    print(summary.to_string(index=False))

    print("\nSaved experiment artifacts in:", ARTIFACTS_DIR)


if __name__ == "__main__":
    evaluate_experiments()
