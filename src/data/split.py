from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

from src.data.loader import load_laptop_train


def create_dataset_splits(
    validation_size: float = 0.20,
    random_state: int = 42,
):
    """
    Split training annotations into training and validation sets.

    Identical sentence texts are kept in the same split
    to prevent data leakage.
    """

    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1")

    df = load_laptop_train()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_size,
        random_state=random_state,
    )

    train_indices, validation_indices = next(splitter.split(df, groups=df["Sentence"]))

    train_df = df.iloc[train_indices].copy()
    validation_df = df.iloc[validation_indices].copy()

    return train_df, validation_df


def validate_no_leakage(train_df, validation_df):

    train_sentences = set(train_df["Sentence"])
    validation_sentences = set(validation_df["Sentence"])

    overlap = train_sentences.intersection(validation_sentences)

    if overlap:
        raise ValueError(f"Data leakage detected: {len(overlap)} overlapping sentences")

    print("No sentence-text leakage detected.")


if __name__ == "__main__":

    train_df, validation_df = create_dataset_splits()

    # Verify that no sentence appears in both splits
    validate_no_leakage(train_df, validation_df)

    # Create processed data directory
    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "data" / "processed"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save datasets
    train_path = output_dir / "train.csv"
    validation_path = output_dir / "validation.csv"

    train_df.to_csv(train_path, index=False)
    validation_df.to_csv(validation_path, index=False)

    print("\nDatasets saved successfully!")

    print("Training:", train_df.shape)
    print("Validation:", validation_df.shape)

    print("\nSaved files:")
    print(train_path)
    print(validation_path)
