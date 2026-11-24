from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

from src.data.loader import load_dataset


def create_dataset_splits(
    validation_size: float = 0.20,
    random_state: int = 42,
    domain: str = "laptop",
    dataset_path: str | Path | None = None,
):
    """
    Create reproducible, sentence-grouped train/validation splits.
    """

    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1")

    df = load_dataset(domain, dataset_path).drop(columns="domain")

    if df["Sentence"].isna().any():
        raise ValueError("Dataset contains missing sentence values.")

    if df["Sentence"].nunique() < 2:
        raise ValueError("At least two unique sentences are required.")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_size,
        random_state=random_state,
    )

    train_indices, validation_indices = next(
        splitter.split(df, groups=df["Sentence"])
    )

    train_df = df.iloc[train_indices].copy()
    validation_df = df.iloc[validation_indices].copy()

    validate_no_leakage(train_df, validation_df)

    return train_df, validation_df


def validate_no_leakage(train_df, validation_df):
    """Raise an error if sentence text occurs in both splits."""

    overlap = set(train_df["Sentence"]) & set(validation_df["Sentence"])

    if overlap:
        raise ValueError(
            f"Data leakage detected: {len(overlap)} overlapping sentences"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", default="laptop")
    parser.add_argument("--validation-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    train_df, validation_df = create_dataset_splits(
        validation_size=args.validation_size,
        random_state=args.random_state,
        domain=args.domain,
    )

    output_dir = Path(__file__).resolve().parents[2] / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = "" if args.domain == "laptop" else f"_{args.domain}"

    train_path = output_dir / f"train{suffix}.csv"
    validation_path = output_dir / f"validation{suffix}.csv"

    train_df.to_csv(train_path, index=False)
    validation_df.to_csv(validation_path, index=False)

    print("Domain:", args.domain)
    print("Training:", train_df.shape)
    print("Validation:", validation_df.shape)
    print("Saved:", train_path)
    print("Saved:", validation_path)
