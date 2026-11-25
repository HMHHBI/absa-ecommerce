"""Sentence-level BIO data preparation for BiLSTM aspect extraction."""

import pandas as pd

from src.preprocessing.bio import create_bio_labels
from src.models.bilstm_aspect_extraction import validate_records


REQUIRED_COLUMNS = {"Sentence", "from", "to"}


def prepare_bilstm_records(df: pd.DataFrame):
    """
    Convert aspect annotations into sentence-level BIO records.

    A sentence is excluded entirely if any aspect span cannot be
    represented by the project's existing tokenizer.

    Returns:
        records: Valid sentence-level records.
        excluded: Records containing sentence, spans, and reason.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Input dataframe cannot be empty")

    if df["Sentence"].isna().any():
        raise ValueError("Sentence column contains null values")

    records = []
    excluded = []

    for sentence, group in df.groupby("Sentence", sort=False):
        spans = sorted({
            (int(row["from"]), int(row["to"]))
            for _, row in group.iterrows()
        })

        annotations = [
            {"start": start, "end": end}
            for start, end in spans
        ]

        try:
            tokens, labels = create_bio_labels(sentence, annotations)
        except ValueError as exc:
            excluded.append({
                "sentence": sentence,
                "spans": spans,
                "reason": str(exc),
            })
            continue

        records.append({
            "sentence": sentence,
            "tokens": [item["token"] for item in tokens],
            "offsets": [
                (item["start"], item["end"])
                for item in tokens
            ],
            "labels": labels,
            "aspect_count": len(spans),
        })

    if not records:
        raise ValueError("No valid sentence records remain after alignment")

    validate_records(records)
    return records, excluded
