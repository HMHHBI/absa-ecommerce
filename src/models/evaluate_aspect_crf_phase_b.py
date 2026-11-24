from src.data.loader import (
    load_laptop_train,
    load_laptop_phase_b,
)

from src.models.aspect_extraction_crf import (
    prepare_sentence_records,
    prepare_crf_features,
    create_model,
)

from src.models.evaluate_aspect_cv import (
    extract_spans,
    calculate_span_metrics,
)

from src.preprocessing.bio import (
    tokenize_with_offsets,
    normalize_annotation_spans,
    create_bio_labels,
)

def main():

    # Load training dataset.
    train_df = load_laptop_train()
    train_records = prepare_sentence_records(train_df)

    # Load complete Phase B dataset.
    phase_b_df = load_laptop_phase_b()

    # Remove sentences already present in training data.
    train_texts = set(train_df["Sentence"])

    overlap_mask = phase_b_df["Sentence"].isin(train_texts)
    overlap_count = int(overlap_mask.sum())

    test_df = phase_b_df.loc[~overlap_mask].copy()

    print("=" * 60)
    print("CRF: INDEPENDENT PHASE B EVALUATION")
    print("=" * 60)

    print("Training sentences:", len(train_records))
    print("Original Phase B sentences:", len(phase_b_df))
    print("Training overlap excluded:", overlap_count)
    print("Evaluation candidates:", len(test_df))

    print(
        "No-aspect sentences:",
        test_df["aspects"].apply(len).eq(0).sum(),
    )

    print(
        "Annotated sentences:",
        test_df["aspects"].apply(bool).sum(),
    )

    # Train final CRF model on all unique training sentences.
    X_train = [prepare_crf_features(row.tokens) for row in train_records.itertuples()]

    y_train = [row.labels for row in train_records.itertuples()]

    model = create_model(
        c1=0.1,
        c2=0.1,
        max_iterations=100,
    )
    model.fit(X_train, y_train)

    print("\nCRF training completed.")

    gold_spans = set()
    predicted_spans = set()

    excluded_unrepresentable = 0

    for row in test_df.itertuples():

        sentence = row.Sentence

        annotations = [
            {
                "start": aspect["from"],
                "end": aspect["to"],
            }
            for aspect in row.aspects
        ]

        # Normalize gold annotations without modifying raw data.
        try:
            tokens, _ = create_bio_labels(
                sentence,
                annotations,
            )

            gold = set(
                normalize_annotation_spans(
                    sentence,
                    annotations,
                )
            )

        except ValueError as exc:
            excluded_unrepresentable += 1

            print("\nExcluded Phase B sentence " "due to unrepresentable annotation:")
            print("Sentence:", sentence)
            print("Reason:", exc)

            continue

        # Independently tokenize the sentence.
        # Gold aspect boundaries are NOT used here.
        tokens = tokenize_with_offsets(sentence)

        offsets = [(token["start"], token["end"]) for token in tokens]

        token_list = [token["token"] for token in tokens]

        features = prepare_crf_features(token_list)

        predictions = model.predict_single(features)

        predicted = set(extract_spans(offsets, predictions))

        gold_spans.update((sentence, start, end) for start, end in gold)

        predicted_spans.update((sentence, start, end) for start, end in predicted)

    metrics = calculate_span_metrics(
        gold_spans,
        predicted_spans,
    )

    print("\n" + "=" * 60)
    print("FINAL PHASE B RESULTS")
    print("=" * 60)

    print("Training overlap excluded:", overlap_count)
    print("Unrepresentable sentences excluded:", excluded_unrepresentable)
    print(
        "Evaluated sentences:",
        len(test_df) - excluded_unrepresentable,
    )

    print("Gold aspect spans:", len(gold_spans))
    print("Predicted aspect spans:", len(predicted_spans))

    print("True positives:", metrics["true_positives"])
    print("False positives:", metrics["false_positives"])
    print("False negatives:", metrics["false_negatives"])

    print("\nPrecision:", round(metrics["precision"], 4))
    print("Recall:", round(metrics["recall"], 4))
    print("Exact-Span F1:", round(metrics["f1"], 4))


if __name__ == "__main__":
    main()
