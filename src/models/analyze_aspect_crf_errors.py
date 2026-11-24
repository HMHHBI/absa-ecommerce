import pandas as pd
from pathlib import Path

from src.data.loader import (
    load_laptop_train,
    load_laptop_phase_b,
)

from src.models.aspect_extraction_crf import (
    prepare_sentence_records,
    prepare_crf_features,
    create_model,
)

from src.models.evaluate_aspect_cv import extract_spans

from src.preprocessing.bio import (
    create_bio_labels,
    normalize_annotation_spans,
)


def main():

    # --------------------------------------------------
    # 1. Load training data and prepare CRF records.
    # --------------------------------------------------

    train_df = load_laptop_train()
    train_records = prepare_sentence_records(train_df)

    # --------------------------------------------------
    # 2. Load Phase B and remove training overlap.
    # --------------------------------------------------

    phase_b_df = load_laptop_phase_b()

    train_texts = set(train_df["Sentence"])

    overlap_mask = phase_b_df["Sentence"].isin(train_texts)
    overlap_count = int(overlap_mask.sum())

    test_df = phase_b_df.loc[~overlap_mask].copy()

    # --------------------------------------------------
    # 3. Train CRF on all valid training sentences.
    # --------------------------------------------------

    X_train = [prepare_crf_features(row.tokens) for row in train_records.itertuples()]

    y_train = [row.labels for row in train_records.itertuples()]

    model = create_model()
    model.fit(X_train, y_train)

    print("CRF training completed.")

    # --------------------------------------------------
    # 4. Generate predictions and collect errors.
    # --------------------------------------------------

    error_records = []
    excluded_unrepresentable = 0
    evaluated_sentences = 0

    for row in test_df.itertuples():

        sentence = row.Sentence

        annotations = [
            {
                "start": aspect["from"],
                "end": aspect["to"],
            }
            for aspect in row.aspects
        ]

        # Validate annotation alignment using independent
        # tokenization. Do not use gold boundaries to split tokens.
        try:
            tokens, _ = create_bio_labels(
                sentence,
                annotations,
            )

            gold_spans = set(
                normalize_annotation_spans(
                    sentence,
                    annotations,
                )
            )

        except ValueError as exc:

            excluded_unrepresentable += 1

            print("\nExcluded sentence:")
            print("Sentence ID:", row.id)
            print("Reason:", exc)

            continue

        # Independent tokenization for model prediction.
        offsets = [(token["start"], token["end"]) for token in tokens]

        token_list = [token["token"] for token in tokens]

        features = prepare_crf_features(token_list)

        predictions = model.predict_single(features)

        predicted_spans = set(extract_spans(offsets, predictions))

        evaluated_sentences += 1

        # --------------------------------------------------
        # 5. Identify false positives and false negatives.
        # --------------------------------------------------

        false_positives = predicted_spans - gold_spans
        false_negatives = gold_spans - predicted_spans

        # False-positive predictions.
        for start, end in sorted(false_positives):

            error_records.append(
                {
                    "sentence_id": row.id,
                    "sentence": sentence,
                    "error_type": "false_positive",
                    "predicted_aspect": sentence[start:end],
                    "gold_aspect": "",
                    "predicted_start": start,
                    "predicted_end": end,
                    "gold_start": None,
                    "gold_end": None,
                }
            )

        # Missed gold aspects.
        for start, end in sorted(false_negatives):

            error_records.append(
                {
                    "sentence_id": row.id,
                    "sentence": sentence,
                    "error_type": "false_negative",
                    "predicted_aspect": "",
                    "gold_aspect": sentence[start:end],
                    "predicted_start": None,
                    "predicted_end": None,
                    "gold_start": start,
                    "gold_end": end,
                }
            )

    # --------------------------------------------------
    # 6. Save error analysis.
    # --------------------------------------------------

    errors_df = pd.DataFrame(
        error_records,
        columns=[
            "sentence_id",
            "sentence",
            "error_type",
            "predicted_aspect",
            "gold_aspect",
            "predicted_start",
            "predicted_end",
            "gold_start",
            "gold_end",
        ],
    )

    output_path = Path("artifacts/crf_phase_b_errors.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    errors_df.to_csv(output_path, index=False)

    # --------------------------------------------------
    # 7. Print summary.
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("CRF ERROR ANALYSIS")
    print("=" * 55)

    print("Training sentences:", len(train_records))
    print("Original Phase B sentences:", len(phase_b_df))
    print("Training overlap excluded:", overlap_count)
    print("Unrepresentable sentences excluded:", excluded_unrepresentable)
    print("Evaluated sentences:", evaluated_sentences)

    print("\nTotal errors:", len(errors_df))

    if not errors_df.empty:

        print("\nError distribution:")
        print(errors_df["error_type"].value_counts())

        print("\nUnique affected sentences:")
        print(errors_df["sentence_id"].nunique())

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    main()
