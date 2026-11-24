import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

from src.data.loader import load_laptop_train
from src.models.sentiment_v1 import (
    prepare_features_v1,
    train_sentiment_v1,
)


LABELS = ["positive", "negative", "neutral", "conflict"]


def main():
    df = load_laptop_train().reset_index(drop=True)

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    predictions = []
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(df, df["polarity"], groups=df["Sentence"]),
        start=1,
    ):
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()

        overlap = set(train_df["Sentence"]) & set(test_df["Sentence"])

        if overlap:
            raise RuntimeError(
                f"Sentence leakage detected in fold {fold}"
            )

        model = train_sentiment_v1(train_df)

        X_test = prepare_features_v1(test_df)
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(test_df["polarity"], y_pred)
        macro_f1 = f1_score(
            test_df["polarity"],
            y_pred,
            labels=LABELS,
            average="macro",
            zero_division=0,
        )

        fold_metrics.append({
            "fold": fold,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
        })

        fold_predictions = test_df[
            ["Sentence", "Aspect Term", "polarity"]
        ].copy()

        fold_predictions["row_index"] = test_idx
        fold_predictions["fold"] = fold
        fold_predictions["predicted"] = y_pred
        fold_predictions["correct"] = (
            fold_predictions["polarity"]
            == fold_predictions["predicted"]
        )

        predictions.append(fold_predictions)

        print(
            f"Fold {fold}: "
            f"Accuracy={accuracy:.4f}, "
            f"Macro-F1={macro_f1:.4f}"
        )

    predictions_df = pd.concat(predictions).sort_values("row_index")
    metrics_df = pd.DataFrame(fold_metrics)

    if len(predictions_df) != len(df):
        raise RuntimeError("Some records did not receive OOF predictions")

    if predictions_df["row_index"].duplicated().any():
        raise RuntimeError("Duplicate OOF predictions detected")

    predictions_df.to_csv(
        "artifacts/sentiment_v1_cv_predictions.csv",
        index=False,
    )

    predictions_df.loc[
        ~predictions_df["correct"]
    ].to_csv(
        "artifacts/sentiment_v1_cv_errors.csv",
        index=False,
    )

    metrics_df.to_csv(
        "artifacts/sentiment_v1_cv_metrics.csv",
        index=False,
    )

    print("\nV1 Cross-validation summary:")
    print(
        metrics_df[["accuracy", "macro_f1"]]
        .agg(["mean", "std"])
        .round(4)
    )

    print("\nTotal incorrect predictions:",
          int((~predictions_df["correct"]).sum()))


if __name__ == "__main__":
    main()
