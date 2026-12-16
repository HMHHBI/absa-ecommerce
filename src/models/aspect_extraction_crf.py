import pandas as pd
import sklearn_crfsuite

from src.data.loader import load_laptop_train
from src.models.aspect_extraction import token_features
from src.preprocessing.bio import create_bio_labels


def prepare_sentence_records(df):
    records = []
    excluded = []

    for sentence, group in df.groupby("Sentence", sort=False):
        spans = sorted(
            {(int(row["from"]), int(row["to"])) for _, row in group.iterrows()}
        )

        annotations = [{"start": start, "end": end} for start, end in spans]

        try:
            tokens, labels = create_bio_labels(
                sentence,
                annotations,
            )
        except ValueError as exc:
            excluded.append(
                {
                    "sentence": sentence,
                    "reason": str(exc),
                }
            )
            continue

        records.append(
            {
                "sentence": sentence,
                "tokens": [item["token"] for item in tokens],
                "offsets": [(item["start"], item["end"]) for item in tokens],
                "labels": labels,
            }
        )

    if excluded:
        print(f"Excluded {len(excluded)} unique sentence(s) " "from CRF preprocessing.")

        for item in excluded:
            print(f"  {item['reason']}")

    return pd.DataFrame(records)


def prepare_crf_features(tokens):
    """Convert one sentence into a sequence of token features."""

    return [token_features(tokens, index) for index in range(len(tokens))]


def create_model(c1=0.1, c2=0.1, max_iterations=100):
    """Create a configurable CRF sequence-labeling model."""
    return sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=c1,
        c2=c2,
        max_iterations=max_iterations,
        all_possible_transitions=True,
    )


def train_model(sentence_records):
    """Train CRF using complete sentence sequences."""

    X_train = []
    y_train = []

    for row in sentence_records.itertuples():
        X_train.append(prepare_crf_features(row.tokens))

        y_train.append(row.labels)

    model = create_model()
    model.fit(X_train, y_train)

    return model


def predict_sentence(model, tokens):
    """Predict BIO labels for one complete sentence."""

    features = prepare_crf_features(tokens)

    return model.predict_single(features)


def main():
    raw_df = load_laptop_train()
    sentence_df = prepare_sentence_records(raw_df)

    print("Training sentences:", len(sentence_df))

    model = train_model(sentence_df)

    print("\nCRF training completed.")
    print("Model algorithm:", model.algorithm)
    print("Available labels:", model.classes_)

    # Training-set prediction is only an implementation smoke test.
    # It is NOT a generalization performance evaluation.

    sample = sentence_df.iloc[0]

    predictions = predict_sentence(
        model,
        sample["tokens"],
    )

    print("\nSample sentence:")
    print(sample["sentence"])

    print("\nTokens:")
    print(sample["tokens"])

    print("\nGold labels:")
    print(sample["labels"])

    print("\nPredicted labels:")
    print(predictions)


if __name__ == "__main__":
    main()


def save_crf_model(model, artifact_path):
    """Persist a trained CRF model."""
    from pathlib import Path
    import joblib

    if not hasattr(model, "predict_single"):
        raise TypeError("Expected a trained sklearn_crfsuite CRF model.")

    artifact_path = Path(artifact_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, artifact_path)
    return artifact_path


def load_crf_model(artifact_path):
    """Load a persisted CRF model."""
    from pathlib import Path
    import joblib

    artifact_path = Path(artifact_path)

    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"CRF checkpoint not found: {artifact_path}"
        )

    model = joblib.load(artifact_path)

    if not hasattr(model, "predict_single"):
        raise ValueError("Invalid CRF checkpoint.")

    return model
