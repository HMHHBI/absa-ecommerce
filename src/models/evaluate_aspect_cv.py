from collections import Counter
from xml.parsers.expat import model
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from src.data.loader import load_laptop_train
from src.models.aspect_extraction import (
    create_model,
    token_features,
)
from src.preprocessing.bio import create_bio_labels


def prepare_sentence_records(df):
    records = []

    # Same sentence text ko aik record mein combine karna.
    for sentence, group in df.groupby("Sentence", sort=False):

        # Duplicate annotations remove karke unique spans lena.
        spans = sorted(
            {(int(row["from"]), int(row["to"])) for _, row in group.iterrows()}
        )

        annotations = [{"start": start, "end": end} for start, end in spans]

        tokens, labels = create_bio_labels(sentence, annotations)

        records.append(
            {
                "sentence": sentence,
                "tokens": [item["token"] for item in tokens],
                "offsets": [(item["start"], item["end"]) for item in tokens],
                "labels": labels,
                "aspect_count": len(spans),
            }
        )

    result = pd.DataFrame(records)

    # Aspect count ke basis par stratification categories.
    result["aspect_bin"] = result["aspect_count"].apply(
        lambda count: (
            "1 aspect" if count == 1 else "2 aspects" if count == 2 else "3+ aspects"
        )
    )

    return result


def extract_spans(offsets, labels):
    """
    BIO labels aur character offsets se exact aspect spans reconstruct karta hai.
    Returns: list of (start, end) tuples.
    """
    spans = []
    active_start = None
    active_end = None

    for (start, end), label in zip(offsets, labels):

        if label == "B-ASP":
            if active_start is not None:
                spans.append((active_start, active_end))

            active_start = start
            active_end = end

        elif label == "I-ASP":
            if active_start is None:
                # Invalid I-ASP ko new span ka start treat karna.
                active_start = start

            active_end = end

        else:
            if active_start is not None:
                spans.append((active_start, active_end))

            active_start = None
            active_end = None

    if active_start is not None:
        spans.append((active_start, active_end))

    return spans


def predict_bio_labels(model, features, threshold):
    probabilities = model.predict_proba(features)
    classes = list(model.classes_)

    b_index = classes.index("B-ASP")
    i_index = classes.index("I-ASP")

    predictions = []

    for row in probabilities:
        b_probability = row[b_index]
        i_probability = row[i_index]

        aspect_probability = b_probability + i_probability

        if aspect_probability >= threshold:
            if b_probability >= i_probability:
                predictions.append("B-ASP")
            else:
                predictions.append("I-ASP")
        else:
            predictions.append("O")

    return predictions


def calculate_span_metrics(gold_spans, predicted_spans):
    true_positives = len(gold_spans & predicted_spans)
    false_positives = len(predicted_spans - gold_spans)
    false_negatives = len(gold_spans - predicted_spans)

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives > 0
        else 0.0
    )

    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    )

    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def prepare_training_data(sentence_records):
    X = []
    y = []

    for row in sentence_records.itertuples():
        tokens = row.tokens
        labels = row.labels

        if len(tokens) != len(labels):
            raise ValueError("Token and label lengths do not match.")

        for index, label in enumerate(labels):
            X.append(token_features(tokens, index))
            y.append(label)

    return X, y


def main():
    raw_df = load_laptop_train()
    sentence_df = prepare_sentence_records(raw_df)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    X = sentence_df["sentence"]
    y = sentence_df["aspect_bin"]

    thresholds = [0.30, 0.40, 0.50, 0.60, 0.70]

    results = {
        threshold: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "fold_f1": [],
        }
        for threshold in thresholds
    }

    print("=" * 60)
    print("ASPECT EXTRACTION: PROBABILITY THRESHOLD EXPERIMENT")
    print("=" * 60)

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        train_df = sentence_df.iloc[train_idx]
        val_df = sentence_df.iloc[val_idx]

        X_train, y_train = prepare_training_data(train_df)

        model = create_model(class_weight=None)
        model.fit(X_train, y_train)

        # Har threshold ke liye separate span sets.
        fold_results = {
            threshold: {
                "gold": set(),
                "predicted": set(),
            }
            for threshold in thresholds
        }

        for row in val_df.itertuples():

            tokens = row.tokens
            offsets = row.offsets

            features = [token_features(tokens, index) for index in range(len(tokens))]

            gold = extract_spans(offsets, row.labels)

            for threshold in thresholds:

                predictions = predict_bio_labels(
                    model,
                    features,
                    threshold,
                )

                predicted = extract_spans(offsets, predictions)

                fold_results[threshold]["gold"].update(
                    (row.sentence, start, end) for start, end in gold
                )

                fold_results[threshold]["predicted"].update(
                    (row.sentence, start, end) for start, end in predicted
                )

        print(f"\nFOLD {fold}")
        print("-" * 40)

        for threshold in thresholds:

            gold_spans = fold_results[threshold]["gold"]
            predicted_spans = fold_results[threshold]["predicted"]

            metrics = calculate_span_metrics(
                gold_spans,
                predicted_spans,
            )

            results[threshold]["tp"] += metrics["true_positives"]
            results[threshold]["fp"] += metrics["false_positives"]
            results[threshold]["fn"] += metrics["false_negatives"]

            results[threshold]["fold_f1"].append(metrics["f1"])

            print(
                f"Threshold {threshold:.2f} | "
                f"Precision: {metrics['precision']:.4f} | "
                f"Recall: {metrics['recall']:.4f} | "
                f"F1: {metrics['f1']:.4f}"
            )

    print("\n" + "=" * 60)
    print("FINAL THRESHOLD COMPARISON")
    print("=" * 60)

    for threshold in thresholds:

        result = results[threshold]

        tp = result["tp"]
        fp = result["fp"]
        fn = result["fn"]

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

        print(f"\nThreshold: {threshold:.2f}")
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("Micro Exact-Span F1:", round(f1, 4))
        print(
            "Mean Fold F1:",
            round(np.mean(result["fold_f1"]), 4),
        )
        print(
            "Fold F1 Std:",
            round(np.std(result["fold_f1"]), 4),
        )
        print("TP:", tp, "| FP:", fp, "| FN:", fn)


if __name__ == "__main__":
    main()
