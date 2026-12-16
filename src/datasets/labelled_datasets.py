"""Catalog and validation for existing labelled ABSA datasets."""

from pathlib import Path
from contextlib import redirect_stdout
import io

import pandas as pd

from src.models.aspect_extraction_crf import prepare_sentence_records


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_COLUMNS = {
    "id",
    "Sentence",
    "Aspect Term",
    "polarity",
    "from",
    "to",
}

VALID_POLARITIES = {
    "positive",
    "negative",
    "neutral",
    "conflict",
}

DATASET_CATALOG = {
    domain: {
        "train": PROJECT_ROOT / "data" / "processed" / f"train_{domain}.csv",
        "validation": PROJECT_ROOT / "data" / "processed" / f"validation_{domain}.csv",
    }
    for domain in ("laptop", "restaurant")
}


def get_dataset_pair(domain):
    """Return the registered train/validation paths for a domain."""

    if domain not in DATASET_CATALOG:
        raise ValueError(f"Unsupported dataset domain: {domain}")

    return DATASET_CATALOG[domain].copy()


def validate_dataset_file(path):
    """Validate one labelled dataset without modifying its source file."""

    path = Path(path)
    result = {
        "path": str(path),
        "exists": path.is_file(),
        "valid": False,
        "rows": 0,
        "sentences": 0,
        "missing_values": 0,
        "invalid_polarity_rows": 0,
        "excluded_sentences": 0,
        "errors": [],
    }

    if not result["exists"]:
        result["errors"].append("Dataset file does not exist.")
        return result

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        result["errors"].append(f"Could not read CSV: {exc}")
        return result

    result["rows"] = len(df)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        result["errors"].append(
            f"Missing required columns: {sorted(missing_columns)}"
        )
        return result

    result["missing_values"] = int(
        df[list(REQUIRED_COLUMNS)].isna().sum().sum()
    )

    blank_text = (
        df["Sentence"].astype("string").str.strip().eq("").fillna(False)
        | df["Aspect Term"].astype("string").str.strip().eq("").fillna(False)
    )
    result["missing_values"] += int(blank_text.sum())

    result["invalid_polarity_rows"] = int(
        (~df["polarity"].isin(VALID_POLARITIES)).sum()
    )

    result["sentences"] = int(df["Sentence"].nunique())

    if result["missing_values"]:
        result["errors"].append("Dataset contains missing or blank required values.")

    if result["invalid_polarity_rows"]:
        result["errors"].append("Dataset contains unsupported polarity labels.")

    if not result["errors"]:
        try:
            with redirect_stdout(io.StringIO()):
                sentence_records = prepare_sentence_records(df)

            result["excluded_sentences"] = max(
                0,
                result["sentences"] - len(sentence_records),
            )
        except Exception as exc:
            result["errors"].append(f"BIO alignment validation failed: {exc}")

    result["valid"] = not result["errors"]
    return result


def validate_dataset_pair(domain):
    """Validate both splits and ensure there is no sentence overlap."""

    paths = get_dataset_pair(domain)

    train = validate_dataset_file(paths["train"])
    validation = validate_dataset_file(paths["validation"])

    errors = []

    if train["valid"] and validation["valid"]:
        train_df = pd.read_csv(paths["train"], usecols=["Sentence"])
        validation_df = pd.read_csv(
            paths["validation"],
            usecols=["Sentence"],
        )
        overlap = set(train_df["Sentence"]) & set(validation_df["Sentence"])

        if overlap:
            errors.append(
                f"Train/validation sentence overlap: {len(overlap)} sentence(s)."
            )

    return {
        "domain": domain,
        "train": train,
        "validation": validation,
        "valid": train["valid"] and validation["valid"] and not errors,
        "errors": errors,
    }
