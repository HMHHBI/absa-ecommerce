import argparse
import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.data.loader import load_laptop_train
from src.models.aspect_extraction_crf import (
    prepare_sentence_records,
    prepare_crf_features,
    create_model,
)
from src.models.evaluate_aspect_cv import (
    extract_spans,
    calculate_span_metrics,
)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate CRF aspect extraction using 5-fold CV."
    )

    parser.add_argument("--c1", type=float, default=0.1)
    parser.add_argument("--c2", type=float, default=0.1)
    parser.add_argument("--max-iterations", type=int, default=100)

    args = parser.parse_args()

    raw_df = load_laptop_train()
    sentence_df = prepare_sentence_records(raw_df)

    # Same stratification strategy and seed as Logistic Regression.
    sentence_df["aspect_count"] = sentence_df["labels"].apply(
        lambda labels: labels.count("B-ASP")
    )

    sentence_df["aspect_bin"] = sentence_df["aspect_count"].apply(
        lambda count: (
            "1 aspect" if count == 1 else "2 aspects" if count == 2 else "3+ aspects"
        )
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    X = sentence_df["sentence"]
    y = sentence_df["aspect_bin"]

    fold_results = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    print("=" * 60)
    print("CRF ASPECT EXTRACTION: 5-FOLD EXACT-SPAN EVALUATION")
    print("=" * 60)

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        train_df = sentence_df.iloc[train_idx]
        val_df = sentence_df.iloc[val_idx]

        X_train = [prepare_crf_features(row.tokens) for row in train_df.itertuples()]

        y_train = [row.labels for row in train_df.itertuples()]

        model = create_model(
            c1=args.c1,
            c2=args.c2,
            max_iterations=args.max_iterations,
        )
        model.fit(X_train, y_train)

        gold_spans = set()
        predicted_spans = set()

        for row in val_df.itertuples():

            features = prepare_crf_features(row.tokens)

            predictions = model.predict_single(features)

            gold = extract_spans(row.offsets, row.labels)
            predicted = extract_spans(row.offsets, predictions)

            gold_spans.update((row.sentence, start, end) for start, end in gold)

            predicted_spans.update(
                (row.sentence, start, end) for start, end in predicted
            )

        metrics = calculate_span_metrics(
            gold_spans,
            predicted_spans,
        )

        fold_results.append(metrics)

        total_tp += metrics["true_positives"]
        total_fp += metrics["false_positives"]
        total_fn += metrics["false_negatives"]

        print(f"\nFOLD {fold}")
        print("-" * 40)
        print("Training sentences:", len(train_df))
        print("Validation sentences:", len(val_df))
        print("Gold spans:", len(gold_spans))
        print("Predicted spans:", len(predicted_spans))
        print("True positives:", metrics["true_positives"])
        print("False positives:", metrics["false_positives"])
        print("False negatives:", metrics["false_negatives"])
        print("Precision:", round(metrics["precision"], 4))
        print("Recall:", round(metrics["recall"], 4))
        print("Exact-Span F1:", round(metrics["f1"], 4))

    overall_precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0

    overall_recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0

    overall_f1 = (
        2 * overall_precision * overall_recall / (overall_precision + overall_recall)
        if overall_precision + overall_recall
        else 0.0
    )

    f1_values = [result["f1"] for result in fold_results]

    print("\n" + "=" * 60)
    print("FINAL CRF CROSS-VALIDATION RESULTS")
    print("=" * 60)
    print("CRF configuration:")
    print("c1:", args.c1)
    print("c2:", args.c2)
    print("max_iterations:", args.max_iterations)

    print("\nOverall micro metrics:")
    print("Precision:", round(overall_precision, 4))
    print("Recall:", round(overall_recall, 4))
    print("Exact-Span F1:", round(overall_f1, 4))

    print("\nFold-level Exact-Span F1:")
    print("Mean:", round(np.mean(f1_values), 4))
    print("Std:", round(np.std(f1_values), 4))


if __name__ == "__main__":
    main()
