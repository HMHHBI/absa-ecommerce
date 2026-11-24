from pathlib import Path

import pandas as pd

# Resolve the project root directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw"


def load_laptop_train() -> pd.DataFrame:
    """
    Load the SemEval laptop training dataset.

    Returns:
        pd.DataFrame: Laptop aspect-level annotations.
    """

    dataset_path = DATA_DIR / "Laptop_Train_v2.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path)

    required_columns = {
        "id",
        "Sentence",
        "Aspect Term",
        "polarity",
        "from",
        "to",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    return df


def load_laptop_phase_b():
    """
    Load SemEval Laptop Phase B XML.

    Returns:
        pd.DataFrame: Sentence-level aspect annotations.
    """
    import xml.etree.ElementTree as ET

    dataset_path = DATA_DIR / "Laptops_Test_Data_phaseB.xml"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    root = ET.parse(dataset_path).getroot()

    records = []

    for sentence_element in root.findall("sentence"):
        sentence_id = sentence_element.get("id")

        text_element = sentence_element.find("text")
        sentence = text_element.text if text_element is not None else ""

        aspect_container = sentence_element.find("aspectTerms")

        aspects = []

        if aspect_container is not None:
            for aspect in aspect_container.findall("aspectTerm"):
                aspects.append(
                    {
                        "term": aspect.get("term"),
                        "from": int(aspect.get("from")),
                        "to": int(aspect.get("to")),
                    }
                )

        records.append(
            {
                "id": sentence_id,
                "Sentence": sentence,
                "aspects": aspects,
            }
        )

    return pd.DataFrame(records)


def load_sentence_level_data() -> pd.DataFrame:
    """
    Aggregate aspect annotations by sentence ID.

    Each output row represents one sentence with all its
    associated aspect terms and sentiment labels.
    """
    df = load_laptop_train()

    sentence_df = (
        df.groupby(["id", "Sentence"], sort=False)
        .apply(
            lambda group: pd.Series(
                {
                    "aspects": group["Aspect Term"].tolist(),
                    "polarities": group["polarity"].tolist(),
                    "aspect_positions": list(zip(group["from"], group["to"])),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )

    return sentence_df
