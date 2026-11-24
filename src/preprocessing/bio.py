import re

import pandas as pd

TOKEN_PATTERN = re.compile(r"\w+(?:['’]\w+)?|[^\w\s]")


def tokenize_with_offsets(sentence: str) -> list[dict]:
    """
    Tokenize a sentence without using gold aspect boundaries.

    Each token retains its original character offsets.
    """
    if not isinstance(sentence, str):
        raise TypeError("Sentence must be a string.")

    tokens = []

    for match in TOKEN_PATTERN.finditer(sentence):
        start, end = match.span()

        tokens.append(
            {
                "token": match.group(),
                "start": start,
                "end": end,
            }
        )

    return tokens


def normalize_annotation_spans(
    sentence: str,
    annotations: list[dict],
) -> list[tuple[int, int]]:
    """
    Validate and normalize annotation spans.

    Trailing whitespace inside an annotation is treated as an
    annotation artifact. The original dataset remains unchanged.
    """
    spans = set()

    for item in annotations:
        start = int(item["start"])
        end = int(item["end"])

        if not (0 <= start < end <= len(sentence)):
            raise ValueError(f"Invalid annotation span: ({start}, {end})")

        annotated_text = sentence[start:end]
        normalized_text = annotated_text.rstrip()

        if not normalized_text:
            raise ValueError("Annotation contains only whitespace.")

        normalized_end = start + len(normalized_text)

        spans.add((start, normalized_end))

    sorted_spans = sorted(spans)

    previous_end = -1

    for start, end in sorted_spans:
        if start < previous_end:
            raise ValueError(f"Overlapping annotation spans: ({start}, {end})")

        previous_end = end

    return sorted_spans


def create_bio_labels(
    sentence: str,
    annotations: list[dict],
):
    """
    Create BIO labels using independently tokenized sentence tokens.

    Gold annotations are never used to modify token boundaries.
    """
    spans = normalize_annotation_spans(sentence, annotations)

    tokens = tokenize_with_offsets(sentence)
    labels = ["O"] * len(tokens)

    for start, end in spans:
        matching_indices = [
            index
            for index, token in enumerate(tokens)
            if token["start"] >= start and token["end"] <= end
        ]

        if not matching_indices:
            raise ValueError(f"Aspect span ({start}, {end}) has no matching tokens.")

        first = tokens[matching_indices[0]]
        last = tokens[matching_indices[-1]]

        if first["start"] != start or last["end"] != end:
            raise ValueError(
                f"Aspect span ({start}, {end}) does not align "
                "with independent token boundaries."
            )

        labels[matching_indices[0]] = "B-ASP"

        for index in matching_indices[1:]:
            labels[index] = "I-ASP"

    return tokens, labels


def prepare_bio_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert annotation rows into sentence-level BIO records.

    Sentences with unrepresentable aspect boundaries are excluded
    entirely to avoid incorrectly labeling those aspects as O.
    """
    required_columns = {"id", "Sentence", "from", "to"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    records = []
    excluded = []

    for (sentence_id, sentence), group in df.groupby(
        ["id", "Sentence"],
        sort=False,
    ):
        annotations = [
            {
                "start": int(row["from"]),
                "end": int(row["to"]),
            }
            for _, row in group.iterrows()
        ]

        try:
            tokens, labels = create_bio_labels(
                sentence,
                annotations,
            )
        except ValueError as exc:
            excluded.append(
                {
                    "id": sentence_id,
                    "reason": str(exc),
                }
            )
            continue

        records.append(
            {
                "id": sentence_id,
                "sentence": sentence,
                "tokens": [item["token"] for item in tokens],
                "offsets": [(item["start"], item["end"]) for item in tokens],
                "labels": labels,
            }
        )

    if excluded:
        print(
            f"Excluded {len(excluded)} sentence(s) "
            "due to unrepresentable annotations:"
        )

        for item in excluded:
            print(f"  ID {item['id']}: {item['reason']}")

    return pd.DataFrame(records)
