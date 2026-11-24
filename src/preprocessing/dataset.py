from pathlib import Path

import pandas as pd

from src.preprocessing.text import normalize_text, normalize_aspect

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def prepare_dataset(
    input_file: str | Path,
    dataset_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Prepare any compatible ABSA CSV dataset.

    Original sentences, annotations and character offsets
    remain unchanged. Normalized text is stored separately.
    """
    file_path = (
        Path(dataset_path)
        if dataset_path is not None
        else PROCESSED_DIR / input_file
    )

    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    required_columns = {
        "id", "Sentence", "Aspect Term",
        "polarity", "from", "to",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Dataset contains no records.")

    df = df.copy()

    df["normalized_sentence"] = df["Sentence"].apply(normalize_text)
    df["normalized_aspect"] = df["Aspect Term"].apply(normalize_aspect)

    for _, row in df.iterrows():
        sentence = row["Sentence"]
        aspect = row["Aspect Term"]

        if not isinstance(sentence, str) or not isinstance(aspect, str):
            raise ValueError(
                f"Invalid sentence or aspect for annotation ID: {row['id']}"
            )

        start = int(row["from"])
        end = int(row["to"])

        if not (0 <= start < end <= len(sentence)):
            raise ValueError(
                f"Invalid aspect offsets for annotation ID: {row['id']}"
            )

        if sentence[start:end] != aspect:
            raise ValueError(
                f"Aspect offset mismatch for annotation ID: {row['id']}"
            )

    return df


if __name__ == "__main__":
    train_df = prepare_dataset("train_laptop.csv")
    validation_df = prepare_dataset("validation_laptop.csv")
    restaurant_df = prepare_dataset("train_restaurant.csv")

    print("Laptop training:", train_df.shape)
    print("Laptop validation:", validation_df.shape)
    print("Restaurant training:", restaurant_df.shape)
    print("\nOriginal aspect offsets preserved.")
