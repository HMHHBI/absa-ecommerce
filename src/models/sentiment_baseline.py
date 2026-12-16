from pathlib import Path
import math

import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SUPPORTED_POLARITIES = {
    "positive",
    "negative",
    "neutral",
    "conflict",
}


def load_datasets():
    train_df = pd.read_csv(PROCESSED_DIR / "train_laptop.csv")
    validation_df = pd.read_csv(PROCESSED_DIR / "validation_laptop.csv")

    return train_df, validation_df


def _validate_feature_dataframe(df, require_polarity=False):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Input dataframe cannot be empty.")

    required_columns = {"Sentence", "from", "to"}

    if require_polarity:
        required_columns.add("polarity")

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Dataframe is missing required columns: {sorted(missing)}"
        )

    if require_polarity:
        if df["polarity"].isna().any():
            raise ValueError("Polarity column contains missing values.")

        if not df["polarity"].map(lambda value: isinstance(value, str)).all():
            raise ValueError("Polarity labels must be strings.")

        invalid_labels = set(df["polarity"].unique()) - SUPPORTED_POLARITIES

        if invalid_labels:
            raise ValueError(
                f"Unsupported polarity labels: {sorted(invalid_labels)}"
            )

        if df["polarity"].nunique() < 2:
            raise ValueError(
                "Training requires at least two distinct polarity classes."
            )

    for index, row in df.iterrows():
        sentence = row["Sentence"]

        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError(
                f"Invalid or empty sentence at dataframe index {index}."
            )

        try:
            start_value = float(row["from"])
            end_value = float(row["to"])
        except (TypeError, ValueError):
            raise ValueError(
                f"Aspect offsets must be numeric at dataframe index {index}."
            ) from None

        if (
            not math.isfinite(start_value)
            or not math.isfinite(end_value)
            or not start_value.is_integer()
            or not end_value.is_integer()
        ):
            raise ValueError(
                f"Aspect offsets must be finite integers at dataframe index {index}."
            )

        start = int(start_value)
        end = int(end_value)

        if not 0 <= start < end <= len(sentence):
            raise ValueError(
                f"Invalid aspect offsets ({start}, {end}) "
                f"at dataframe index {index}."
            )

        if "Aspect Term" in df.columns:
            aspect = row["Aspect Term"]

            if not isinstance(aspect, str) or not aspect:
                raise ValueError(
                    f"Invalid aspect term at dataframe index {index}."
                )

            if sentence[start:end] != aspect:
                raise ValueError(
                    f"Aspect term does not match sentence offsets "
                    f"at dataframe index {index}."
                )


def prepare_features(df):
    _validate_feature_dataframe(df)

    features = []

    for _, row in df.iterrows():
        sentence = row["Sentence"]
        start = int(row["from"])
        end = int(row["to"])

        # Extract the original target aspect using character offsets.
        aspect = sentence[start:end]

        # Mark the target aspect inside the sentence.
        marked_sentence = (
            sentence[:start] + " [ASP] " + aspect + " [/ASP] " + sentence[end:]
        )

        features.append("sentence: " + marked_sentence + " aspect: " + aspect)

    return features


def train_baseline(train_df):
    _validate_feature_dataframe(train_df, require_polarity=True)

    X_train = prepare_features(train_df)
    y_train = train_df["polarity"]

    # Original Sentiment V0 feature configuration is preserved.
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


def save_baseline(model, artifact_path):
    """Save a trained Sentiment V0 model."""
    artifact_path = Path(artifact_path)

    if not hasattr(model, "predict"):
        raise TypeError("Model must provide a predict method.")

    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, artifact_path)

    return artifact_path


def load_baseline(artifact_path):
    """Load a previously saved Sentiment V0 model."""
    artifact_path = Path(artifact_path)

    if not artifact_path.is_file():
        raise FileNotFoundError(f"Sentiment model artifact not found: {artifact_path}")

    model = joblib.load(artifact_path)

    if not hasattr(model, "predict"):
        raise ValueError("Loaded artifact is not a valid sentiment model.")

    return model


def evaluate_model(model, validation_df):
    _validate_feature_dataframe(validation_df, require_polarity=True)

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
    _validate_feature_dataframe(validation_df, require_polarity=True)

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
