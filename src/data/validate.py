from pathlib import Path

from src.data.loader import load_dataset


VALID_POLARITIES = {"positive", "negative", "neutral", "conflict"}


def validate_dataset(
    domain: str = "laptop",
    dataset_path: str | Path | None = None,
):
    """Validate ABSA annotations for a selected dataset."""

    df = load_dataset(domain, dataset_path)
    errors = []

    for index, row in df.iterrows():
        sentence = row["Sentence"]
        aspect = row["Aspect Term"]

        if pd_is_missing(sentence) or pd_is_missing(aspect):
            errors.append((index, "Missing sentence or aspect"))
            continue

        sentence = str(sentence)
        aspect = str(aspect)

        try:
            start = int(row["from"])
            end = int(row["to"])
        except (ValueError, TypeError, OverflowError):
            errors.append((index, "Invalid or missing offsets"))
            continue

        if not (0 <= start < end <= len(sentence)):
            errors.append((index, "Invalid aspect positions"))
            continue

        if sentence[start:end] != aspect:
            errors.append((index, "Aspect does not match sentence offsets"))

        polarity = str(row["polarity"]).lower()
        if polarity not in VALID_POLARITIES:
            errors.append((index, f"Invalid polarity: {polarity}"))

    print(f"Domain: {domain}")
    print("Total annotations:", len(df))
    print("Validation errors:", len(errors))

    for error in errors[:10]:
        print(error)

    if not errors:
        print("All annotations passed validation.")

    return errors


def pd_is_missing(value):
    import pandas as pd
    return pd.isna(value)


if __name__ == "__main__":
    validate_dataset()
