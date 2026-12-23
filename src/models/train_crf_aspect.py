"""Train and evaluate a domain-specific CRF aspect extractor."""

import argparse
import json
import platform
from pathlib import Path

import pandas as pd
import sklearn

from src.models.aspect_extraction_crf import (
    prepare_sentence_records,
    train_model,
    predict_sentence,
    save_crf_model,
)
from src.experiments.run_manager import (
    create_run,
    record_domain_result,
    finish_run,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CONFIG = {
    "model_family": "crf",
    "task": "aspect_extraction",
    "algorithm": "lbfgs",
    "c1": 0.1,
    "c2": 0.1,
    "max_iterations": 100,
    "all_possible_transitions": True,
    "evaluation": "exact_span",
}


def extract_spans(labels, offsets):
    """Convert BIO labels and token offsets into exact character spans."""
    spans = []
    start = None
    end = None

    for label, (token_start, token_end) in zip(labels, offsets):
        if label == "B-ASP":
            if start is not None:
                spans.append((start, end))

            start = int(token_start)
            end = int(token_end)

        elif label == "I-ASP" and start is not None:
            end = int(token_end)

        else:
            if start is not None:
                spans.append((start, end))

            start = None
            end = None

    if start is not None:
        spans.append((start, end))

    return spans


def evaluate_model(model, validation_records):
    """Evaluate exact aspect spans on aligned validation sentences."""
    true_positive = 0
    false_positive = 0
    false_negative = 0
    prediction_rows = []

    for row in validation_records.itertuples():
        predicted_labels = predict_sentence(model, row.tokens)

        gold_spans = set(
            extract_spans(row.labels, row.offsets)
        )

        predicted_spans = set(
            extract_spans(predicted_labels, row.offsets)
        )

        matched = gold_spans & predicted_spans

        true_positive += len(matched)
        false_positive += len(predicted_spans - gold_spans)
        false_negative += len(gold_spans - predicted_spans)

        for start, end in sorted(predicted_spans):
            prediction_rows.append({
                "Sentence": row.sentence,
                "from": start,
                "to": end,
                "Aspect Term": row.sentence[start:end],
                "matched": (start, end) in gold_spans,
            })

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    metrics = {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "evaluated_sentences": len(validation_records),
    }

    return metrics, pd.DataFrame(prediction_rows)


def train_domain(domain, output_dir, train_path=None, validation_path=None):
    """Train and evaluate CRF for one domain."""

    if domain not in {"laptop", "restaurant"}:
        raise ValueError("domain must be 'laptop' or 'restaurant'")

    domain_dir = Path(output_dir) / domain

    if domain_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {domain_dir}"
        )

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
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}"
            )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    overlap = set(train_df["Sentence"]) & set(validation_df["Sentence"])

    if overlap:
        raise ValueError(
            "Training and validation datasets contain overlapping sentences."
        )

    print(f"\nDomain: {domain}")
    print(f"Training annotations: {len(train_df)}")
    print(f"Validation annotations: {len(validation_df)}")

    train_records = prepare_sentence_records(train_df)
    validation_records = prepare_sentence_records(validation_df)

    if train_records.empty:
        raise ValueError("No valid training sentences after BIO alignment.")

    if validation_records.empty:
        raise ValueError("No valid validation sentences after BIO alignment.")

    print(f"Aligned training sentences: {len(train_records)}")
    print(f"Aligned validation sentences: {len(validation_records)}")

    model = train_model(train_records)

    metrics, predictions_df = evaluate_model(
        model,
        validation_records,
    )

    domain_dir.mkdir(parents=True, exist_ok=False)

    checkpoint_path = domain_dir / "crf_aspect_model.joblib"
    save_crf_model(model, checkpoint_path)

    predictions_path = domain_dir / "validation_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    exclusions = {
        "training": int(train_df["Sentence"].nunique()) - len(train_records),
        "validation": int(validation_df["Sentence"].nunique()) - len(validation_records),
    }

    exclusions_path = domain_dir / "alignment_exclusions.json"
    exclusions_path.write_text(
        json.dumps(exclusions, indent=2),
        encoding="utf-8",
    )

    metadata = {
        "model_family": "crf",
        "task": "aspect_extraction",
        "domain": domain,
        "dataset": {
            "train_path": str(train_path),
            "validation_path": str(validation_path),
        },
        "architecture": "Conditional Random Field (CRF)",
        "algorithm": model.algorithm,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "training": {
            "annotation_count": len(train_df),
            "sentence_count": len(train_records),
            "excluded_sentences": exclusions["training"],
        },
        "validation": {
            "annotation_count": len(validation_df),
            "sentence_count": len(validation_records),
            "excluded_sentences": exclusions["validation"],
            **metrics,
        },
        "checkpoint": str(checkpoint_path),
        "predictions": str(predictions_path),
        "alignment_exclusions": str(exclusions_path),
    }

    metadata_path = domain_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nValidation results")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1:        {metrics['f1']:.4f}")

    print("\nSaved checkpoint:", checkpoint_path)

    return metadata


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a domain-specific CRF aspect extractor."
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

    train_path = PROJECT_ROOT / "data" / "processed" / f"train_{args.domain}.csv"
    validation_path = (
        PROJECT_ROOT / "data" / "processed" / f"validation_{args.domain}.csv"
    )

    run_dir, run_id = create_run(
        model_family="crf",
        task="aspect_extraction",
        config=DEFAULT_CONFIG,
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

        metadata_path = (
            run_dir / "models" / args.domain / "metadata.json"
        )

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
