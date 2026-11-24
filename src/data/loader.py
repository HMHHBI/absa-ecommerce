from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

REQUIRED_COLUMNS = {
    "id",
    "Sentence",
    "Aspect Term",
    "polarity",
    "from",
    "to",
}

DATASET_CONFIGS = {
    "laptop": DATA_DIR / "Laptop_Train_v2.csv",
    "restaurant": DATA_DIR / "Restaurants_Train_v2.csv",
}


def load_dataset(
    domain: str,
    dataset_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Load a term-level ABSA CSV dataset.

    A custom path supports future admin-uploaded datasets.
    The returned DataFrame includes a domain column.
    """
    domain = domain.strip().lower()

    if not domain:
        raise ValueError("Domain cannot be empty.")

    if dataset_path is None:
        if domain not in DATASET_CONFIGS:
            raise ValueError(
                f"Unknown domain '{domain}'. Provide dataset_path "
                f"for custom datasets. Supported domains: "
                f"{list(DATASET_CONFIGS)}"
            )
        dataset_path = DATASET_CONFIGS[domain]

    path = Path(dataset_path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Dataset contains no records.")

    df = df.copy()
    df["domain"] = domain

    return df


def load_laptop_train() -> pd.DataFrame:
    """Load Laptop training data with the legacy six-column schema."""
    return load_dataset("laptop").drop(columns="domain")


def load_restaurant_train() -> pd.DataFrame:
    """Load Restaurant training data with the legacy six-column schema."""
    return load_dataset("restaurant").drop(columns="domain")


def load_laptop_phase_b() -> pd.DataFrame:
    """Load SemEval Laptop Phase B XML annotations."""
    dataset_path = DATA_DIR / "Laptops_Test_Data_phaseB.xml"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    root = ET.parse(dataset_path).getroot()
    records = []

    for sentence_element in root.findall("sentence"):
        text_element = sentence_element.find("text")
        sentence = text_element.text if text_element is not None else ""

        aspect_container = sentence_element.find("aspectTerms")
        aspects = []

        if aspect_container is not None:
            for aspect in aspect_container.findall("aspectTerm"):
                aspects.append({
                    "term": aspect.get("term"),
                    "from": int(aspect.get("from")),
                    "to": int(aspect.get("to")),
                })

        records.append({
            "id": sentence_element.get("id"),
            "Sentence": sentence,
            "aspects": aspects,
        })

    return pd.DataFrame(records)


def load_sentence_level_dataset(
    domain: str,
    dataset_path: str | Path | None = None,
) -> pd.DataFrame:
    """Aggregate a domain's aspect annotations by sentence."""
    df = load_dataset(domain, dataset_path)

    sentence_df = (
        df.groupby(["id", "Sentence", "domain"], sort=False)
        .agg(
            aspects=("Aspect Term", list),
            polarities=("polarity", list),
            aspect_positions=(
                "from",
                lambda starts: list(
                    zip(starts, df.loc[starts.index, "to"])
                ),
            ),
        )
        .reset_index()
    )

    return sentence_df


def load_sentence_level_data() -> pd.DataFrame:
    """Legacy Laptop sentence-level loader."""
    return load_sentence_level_dataset("laptop").drop(columns="domain")
