from pathlib import Path

import pandas as pd

from src.preprocessing.text import normalize_text, normalize_aspect

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def prepare_dataset(input_file: str) -> pd.DataFrame:
    """
    Prepare an ABSA dataset while preserving original annotations.
    """

    file_path = PROCESSED_DIR / input_file

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    # Preserve original columns and add normalized versions
    df["normalized_sentence"] = df["Sentence"].apply(normalize_text)
    df["normalized_aspect"] = df["Aspect Term"].apply(normalize_aspect)

    # Verify original aspect character positions
    for _, row in df.iterrows():
        original_aspect = row["Sentence"][int(row["from"]) : int(row["to"])]

        if original_aspect != row["Aspect Term"]:
            raise ValueError(f"Aspect offset mismatch for annotation ID: {row['id']}")

    return df


if __name__ == "__main__":

    train_df = prepare_dataset("train.csv")
    validation_df = prepare_dataset("validation.csv")

    print("Training dataset:", train_df.shape)
    print("Validation dataset:", validation_df.shape)

    print("\nPrepared sample:")
    print(
        train_df[
            [
                "Sentence",
                "Aspect Term",
                "polarity",
                "normalized_sentence",
                "normalized_aspect",
            ]
        ]
        .head(3)
        .to_string(index=False)
    )

    print("\nOriginal aspect offsets preserved.")
