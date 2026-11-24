from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.pipeline import FeatureUnion
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def load_datasets():
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    validation_df = pd.read_csv(PROCESSED_DIR / "validation.csv")

    return train_df, validation_df


def prepare_features(df):
    features = []

    for _, row in df.iterrows():
        sentence = str(row["Sentence"])
        start = int(row["from"])
        end = int(row["to"])

        # Extract the original target aspect using character offsets
        aspect = sentence[start:end]

        # Mark the target aspect inside the sentence
        marked_sentence = (
            sentence[:start] + " [ASP] " + aspect + " [/ASP] " + sentence[end:]
        )

        features.append("sentence: " + marked_sentence + " aspect: " + aspect)

    return features


def train_baseline(train_df):
    X_train = prepare_features(train_df)
    y_train = train_df["polarity"]

    features = FeatureUnion(
        [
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
        ]
    )

    model = Pipeline(
        [
            ("features", features),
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

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, validation_df):
    X_validation = prepare_features(validation_df)
    y_validation = validation_df["polarity"]

    predictions = model.predict(X_validation)

    print("\nAccuracy:")
    print(accuracy_score(y_validation, predictions))

    print("\nClassification Report:")
    print(
        classification_report(
            y_validation,
            predictions,
            labels=["positive", "negative", "neutral", "conflict"],
            zero_division=0,
        )
    )

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_validation,
            predictions,
            labels=["positive", "negative", "neutral", "conflict"],
        )
    )


def inspect_errors(model, validation_df, limit=20):
    X_validation = prepare_features(validation_df)
    predictions = model.predict(X_validation)

    results = validation_df[["Sentence", "Aspect Term", "polarity"]].copy()

    results["predicted"] = predictions

    errors = results[results["polarity"] != results["predicted"]]

    print("\nTotal incorrect predictions:", len(errors))
    print("\nMisclassified examples:\n")

    for _, row in errors.head(limit).iterrows():
        print("-" * 80)
        print("Sentence:", row["Sentence"])
        print("Aspect:", row["Aspect Term"])
        print("Actual:", row["polarity"])
        print("Predicted:", row["predicted"])


if __name__ == "__main__":
    train_df, validation_df = load_datasets()

    print("Training samples:", len(train_df))
    print("Validation samples:", len(validation_df))

    model = train_baseline(train_df)

    print("\nModel training completed.")

    evaluate_model(model, validation_df)

    inspect_errors(model, validation_df)
