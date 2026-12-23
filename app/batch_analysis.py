import pandas as pd


MAX_BATCH_ROWS = 500

REVIEW_COLUMN_ALIASES = {
    "review",
    "review_text",
    "sentence",
    "comment",
    "feedback",
}

REVIEW_COLUMNS = [
    "row_number",
    "review",
    "aspect_count",
    "status",
]

ASPECT_COLUMNS = [
    "row_number",
    "review",
    "aspect",
    "sentiment",
    "start_offset",
    "end_offset",
]


def detect_review_columns(dataframe):
    """Return recognized review-text columns from a DataFrame."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    return [
        column
        for column in dataframe.columns
        if str(column).strip().lower() in REVIEW_COLUMN_ALIASES
        and pd.api.types.is_string_dtype(dataframe[column].dtype)
    ]


def analyze_reviews(pipeline, dataframe, text_column):
    """
    Analyze multiple reviews using an already-trained ABSAPipeline.

    Returns:
        review_results: One record per input review.
        aspect_results: One record per extracted aspect.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("Uploaded CSV contains no review rows.")

    if text_column not in dataframe.columns:
        raise ValueError(f"Review column not found: {text_column}")

    if len(dataframe) > MAX_BATCH_ROWS:
        raise ValueError(
            f"Batch contains {len(dataframe)} rows. "
            f"Maximum supported rows: {MAX_BATCH_ROWS}."
        )

    if not dataframe[text_column].map(
        lambda value: isinstance(value, str) or pd.isna(value)
    ).all():
        raise TypeError("Review column must contain text values.")

    review_records = []
    aspect_records = []

    for row_number, value in enumerate(dataframe[text_column], start=1):

        if pd.isna(value) or not value.strip():
            review_records.append(
                {
                    "row_number": row_number,
                    "review": "",
                    "aspect_count": 0,
                    "status": "Skipped: empty review",
                }
            )
            continue

        review = value.strip()

        try:
            result = pipeline.predict(review)
            aspects = result["aspects"]

            # Build row-level aspects locally. Only commit them if the
            # complete prediction result is valid.
            row_aspect_records = []

            for aspect in aspects:
                row_aspect_records.append(
                    {
                        "row_number": row_number,
                        "review": review,
                        "aspect": aspect["term"],
                        "sentiment": aspect["sentiment"],
                        "start_offset": aspect["from"],
                        "end_offset": aspect["to"],
                    }
                )

            review_records.append(
                {
                    "row_number": row_number,
                    "review": review,
                    "aspect_count": len(aspects),
                    "status": "Processed",
                }
            )

            aspect_records.extend(row_aspect_records)

        except Exception as error:
            review_records.append(
                {
                    "row_number": row_number,
                    "review": review,
                    "aspect_count": 0,
                    "status": f"Failed: {error}",
                }
            )

    return (
        pd.DataFrame(review_records, columns=REVIEW_COLUMNS),
        pd.DataFrame(aspect_records, columns=ASPECT_COLUMNS),
    )
