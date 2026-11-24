import numpy as np

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

from src.data.loader import load_laptop_train
from src.models.sentiment_baseline import prepare_features

LABELS = ["positive", "negative", "neutral", "conflict"]


def create_model():
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=20000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def prepare_original_features(df):
    return (
        "sentence: "
        + df["Sentence"].astype(str)
        + " aspect: "
        + df["Aspect Term"].astype(str)
    ).tolist()


def evaluate_cross_validation():
    df = load_laptop_train()
    y = df["polarity"]

    original_features = prepare_original_features(df)
    target_features = prepare_features(df)

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    results = {
        "Original": [],
        "Target-aware": [],
    }

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(df, y, groups=df["Sentence"]),
        start=1,
    ):
        print(f"\n{'=' * 55}")
        print(f"FOLD {fold}")
        print(f"{'=' * 55}")

        overlap = set(df.iloc[train_idx]["Sentence"]) & set(
            df.iloc[val_idx]["Sentence"]
        )

        print("Sentence leakage:", len(overlap))

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        feature_sets = {
            "Original": original_features,
            "Target-aware": target_features,
        }

        for name, features in feature_sets.items():
            X_train = [features[i] for i in train_idx]
            X_val = [features[i] for i in val_idx]

            model = create_model()
            model.fit(X_train, y_train)

            predictions = model.predict(X_val)

            accuracy = accuracy_score(y_val, predictions)

            macro_f1 = f1_score(
                y_val,
                predictions,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )

            weighted_f1 = f1_score(
                y_val,
                predictions,
                labels=LABELS,
                average="weighted",
                zero_division=0,
            )

            results[name].append(
                {
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                    "weighted_f1": weighted_f1,
                }
            )

            print(f"\n{name}:")
            print("Accuracy:", round(accuracy, 4))
            print("Macro F1:", round(macro_f1, 4))
            print("Weighted F1:", round(weighted_f1, 4))

    print(f"\n{'=' * 55}")
    print("FINAL COMPARISON")
    print(f"{'=' * 55}")

    for name, fold_results in results.items():
        print(f"\n{name}")

        for metric in ["accuracy", "macro_f1", "weighted_f1"]:
            values = [result[metric] for result in fold_results]

            print(f"{metric}: " f"{np.mean(values):.4f} " f"+/- {np.std(values):.4f}")


if __name__ == "__main__":
    evaluate_cross_validation()
