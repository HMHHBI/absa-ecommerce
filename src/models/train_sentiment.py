import argparse
import json
import platform
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.models.sentiment_baseline import (
    train_baseline,
    prepare_features,
    save_baseline,
)
from src.experiments.run_manager import (
    create_run,
    finish_run,
    record_domain_result,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LABELS = ["positive", "negative", "neutral", "conflict"]

DEFAULT_CONFIG = {
    "model_version": "V0",
    "feature_extraction": {
        "word_analyzer": "word",
        "word_ngram_range": [1, 2],
        "word_max_features": 20000,
        "char_analyzer": "char_wb",
        "char_ngram_range": [3, 5],
        "char_max_features": 30000,
    },
    "classifier": {
        "name": "LogisticRegression",
        "max_iter": 1000,
        "class_weight": "balanced",
        "random_state": 42,
    },
}


def train_domain(domain, output_dir, train_path=None, validation_path=None):
    """Train and evaluate Sentiment V0 for one domain."""

    if domain not in {"laptop", "restaurant"}:
        raise ValueError("domain must be 'laptop' or 'restaurant'")

    domain_dir = Path(output_dir) / domain

    if domain_dir.exists():
        raise FileExistsError(f"Output directory already exists: {domain_dir}")

    train_path = (
        Path(train_path) if train_path is not None
        else PROJECT_ROOT / "data" / "processed" / f"train_{domain}.csv"
    )
    validation_path = (
        Path(validation_path) if validation_path is not None
        else PROJECT_ROOT / "data" / "processed" / f"validation_{domain}.csv"
    )

    for dataset_path in (train_path, validation_path):
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    if set(train_df["Sentence"]) & set(validation_df["Sentence"]):
        raise ValueError(
            "Training and validation datasets contain overlapping sentences."
        )

    print(f"\nDomain: {domain}")
    print(f"Training annotations: {len(train_df)}")
    print(f"Validation annotations: {len(validation_df)}")
    print(f"Training sentences: {train_df['Sentence'].nunique()}")
    print(f"Validation sentences: {validation_df['Sentence'].nunique()}")

    print("\nTraining polarity distribution:")
    print(train_df["polarity"].value_counts().to_dict())

    model = train_baseline(train_df)

    validation_features = prepare_features(validation_df)
    actual = validation_df["polarity"].to_numpy()
    predictions = model.predict(validation_features)

    accuracy = accuracy_score(actual, predictions)

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        actual,
        predictions,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        actual,
        predictions,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=LABELS,
    )

    domain_dir.mkdir(parents=True, exist_ok=False)

    checkpoint_path = domain_dir / "sentiment_model.joblib"
    save_baseline(model, checkpoint_path)

    prediction_df = validation_df[["Sentence", "Aspect Term", "polarity"]].copy()

    prediction_df["predicted"] = predictions
    prediction_df["correct"] = prediction_df["polarity"] == prediction_df["predicted"]

    predictions_path = domain_dir / "validation_predictions.csv"
    prediction_df.to_csv(predictions_path, index=False)

    metadata = {
        "model_family": "sentiment_v0",
        "task": "sentiment_classification",
        "model_version": "V0",
        "domain": domain,
        "dataset": {
            "train_path": str(train_path),
            "validation_path": str(validation_path),
        },
        "architecture": "TF-IDF Word + Character Features with Logistic Regression",
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "training": {
            "annotation_count": len(train_df),
            "sentence_count": int(train_df["Sentence"].nunique()),
            "polarity_distribution": {
                str(key): int(value)
                for key, value in train_df["polarity"].value_counts().items()
            },
        },
        "validation": {
            "annotation_count": len(validation_df),
            "sentence_count": int(validation_df["Sentence"].nunique()),
            "polarity_distribution": {
                str(key): int(value)
                for key, value in validation_df["polarity"].value_counts().items()
            },
            "accuracy": float(accuracy),
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
            "confusion_matrix_labels": LABELS,
        },
        "checkpoint": str(checkpoint_path),
        "predictions": str(predictions_path),
    }

    metadata_path = domain_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nValidation results")
    print(f"Accuracy:        {accuracy:.4f}")
    print(f"Macro Precision: {macro_precision:.4f}")
    print(f"Macro Recall:    {macro_recall:.4f}")
    print(f"Macro F1:        {macro_f1:.4f}")

    print("\nPer-class results")
    for label in LABELS:
        if label in report:
            values = report[label]
            print(
                f"{label}: "
                f"P={values['precision']:.4f}, "
                f"R={values['recall']:.4f}, "
                f"F1={values['f1-score']:.4f}, "
                f"Support={int(values['support'])}"
            )

    print("\nSaved artifacts:")
    print(f"Checkpoint:  {checkpoint_path}")
    print(f"Metadata:    {metadata_path}")
    print(f"Predictions: {predictions_path}")

    return metadata


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Sentiment V0 independently for one domain."
    )

    parser.add_argument(
        "--domain",
        required=True,
        choices=("laptop", "restaurant"),
    )

    parser.add_argument("--runs-dir", default="artifacts/runs")

    parser.add_argument(
        "--experiment-log",
        default="reports/experiments/experiment_log.jsonl",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    config = DEFAULT_CONFIG.copy()

    train_path = PROJECT_ROOT / "data" / "processed" / f"train_{args.domain}.csv"
    validation_path = (
        PROJECT_ROOT / "data" / "processed" / f"validation_{args.domain}.csv"
    )

    run_dir, run_id = create_run(
        model_family="sentiment_v0",
        task="sentiment_classification",
        config=config,
        domains=[args.domain],
        runs_dir=args.runs_dir,
        experiment_log=args.experiment_log,
        datasets={
            "train": train_path,
            "validation": validation_path,
        },
    )

    try:
        metadata = train_domain(
            domain=args.domain,
            output_dir=run_dir / "models",
            train_path=train_path,
            validation_path=validation_path,
        )

        metadata["run_id"] = run_id
        metadata["run_dir"] = str(run_dir)

        metadata_path = run_dir / "models" / args.domain / "metadata.json"

        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        record_domain_result(
            run_dir,
            domain=args.domain,
            metadata=metadata,
            experiment_log=args.experiment_log,
        )

        finish_run(
            run_dir,
            experiment_log=args.experiment_log,
        )

    except BaseException:
        finish_run(
            run_dir,
            status="failed",
            experiment_log=args.experiment_log,
        )
        raise

    print(f"\nExperiment run ID: {run_id}")
    print(f"Experiment directory: {run_dir}")


if __name__ == "__main__":
    main()
