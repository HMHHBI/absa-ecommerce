import re

import pandas as pd

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline


def token_shape(token: str) -> str:
    """Convert token characters into a simple shape representation."""
    result = []

    for char in token:
        if char.isupper():
            shape = "X"
        elif char.islower():
            shape = "x"
        elif char.isdigit():
            shape = "d"
        else:
            shape = char

        if not result or result[-1] != shape:
            result.append(shape)

    return "".join(result)


def token_features(tokens: list, index: int) -> dict:
    """Baseline features plus neighboring capitalization."""

    token = tokens[index]
    lower = token.lower()

    features = {
        "bias": 1.0,
        "token.lower": lower,
        "token.isupper": token.isupper(),
        "token.istitle": token.istitle(),
        "token.isdigit": token.isdigit(),
        "token.shape": token_shape(token),
        "token.prefix1": lower[:1],
        "token.prefix2": lower[:2],
        "token.prefix3": lower[:3],
        "token.suffix1": lower[-1:],
        "token.suffix2": lower[-2:],
        "token.suffix3": lower[-3:],
    }

    for offset in (-2, -1, 1, 2):
        position = index + offset

        if 0 <= position < len(tokens):
            context_token = tokens[position]
            context_lower = context_token.lower()

            features[f"{offset}.token"] = context_lower
            features[f"{offset}.shape"] = token_shape(context_token)

            # V3: neighboring capitalization
            features[f"{offset}.isupper"] = context_token.isupper()
            features[f"{offset}.istitle"] = context_token.istitle()
            features[f"{offset}.isdigit"] = context_token.isdigit()

        else:
            features[f"{offset}.boundary"] = True

    return features


def create_model(class_weight="balanced"):
    return Pipeline(
        [
            ("vectorizer", DictVectorizer(sparse=True)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight=class_weight,
                    random_state=42,
                ),
            ),
        ]
    )


def prepare_token_data(bio_df: pd.DataFrame):
    """Convert sentence-level BIO records into token-level samples."""
    X = []
    y = []
    groups = []

    for row in bio_df.itertuples():
        tokens = row.tokens
        labels = row.labels

        if len(tokens) != len(labels):
            raise ValueError(f"Token/label mismatch for sentence ID {row.id}")

        for index, label in enumerate(labels):
            X.append(token_features(tokens, index))
            y.append(label)
            groups.append(row.sentence)

    return X, y, groups


def predict_sentences(model, bio_df: pd.DataFrame):
    """Predict BIO labels for each sentence."""
    predictions = []

    for row in bio_df.itertuples():
        features = [
            token_features(row.tokens, index) for index in range(len(row.tokens))
        ]

        predictions.append(model.predict(features).tolist())

    return predictions


def main():
    from src.data.loader import load_laptop_train
    from src.preprocessing.bio import prepare_bio_dataset

    raw_df = load_laptop_train()
    bio_df = prepare_bio_dataset(raw_df)

    X, y, groups = prepare_token_data(bio_df)

    print("Training samples:", len(X))
    print("Unique sentences:", len(set(groups)))

    model = create_model()
    model.fit(X, y)

    predictions = model.predict(X)

    print("\nTraining classification report:")
    print(
        classification_report(
            y,
            predictions,
            labels=["B-ASP", "I-ASP", "O"],
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
