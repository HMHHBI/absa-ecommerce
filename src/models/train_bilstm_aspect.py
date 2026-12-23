"""Train and evaluate the BiLSTM BIO aspect extractor."""

import argparse
import json
import platform
from pathlib import Path

import pandas as pd
import torch

from src.models.bilstm_aspect_extraction import (
    DEFAULT_CONFIG,
    BiLSTMAspectExtractor,
)
from src.models.bilstm_data import prepare_bilstm_records
from src.models.evaluate_aspect_cv import extract_spans
from src.experiments.run_manager import (
    create_run,
    finish_run,
    record_domain_result,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def evaluate_exact_spans(model, records):
    """Evaluate exact character-offset spans across sentence records."""
    true_positive = 0
    false_positive = 0
    false_negative = 0
    predictions = []

    for record in records:
        gold = set(extract_spans(record["offsets"], record["labels"]))
        predicted_labels = model.predict_sentence(record["tokens"])
        predicted = set(extract_spans(record["offsets"], predicted_labels))

        true_positive += len(gold & predicted)
        false_positive += len(predicted - gold)
        false_negative += len(gold - predicted)

        predictions.append({
            "sentence": record["sentence"],
            "gold_spans": sorted(gold),
            "predicted_spans": sorted(predicted),
            "gold_aspect_count": len(gold),
            "predicted_aspect_count": len(predicted),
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

    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predictions": predictions,
    }


def train_domain(
    domain,
    config,
    output_dir,
    device=None,
    train_path=None,
    validation_path=None,
):
    """Train one domain-specific BiLSTM aspect extractor."""
    if domain not in {"laptop", "restaurant"}:
        raise ValueError("domain must be 'laptop' or 'restaurant'")

    train_path = (
        Path(train_path)
        if train_path is not None
        else PROJECT_ROOT / "data" / "processed" / f"train_{domain}.csv"
    )
    validation_path = (
        Path(validation_path)
        if validation_path is not None
        else PROJECT_ROOT / "data" / "processed" / f"validation_{domain}.csv"
    )

    if not train_path.is_file():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")
    if not validation_path.is_file():
        raise FileNotFoundError(
            f"Validation dataset not found: {validation_path}"
        )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    train_records, train_excluded = prepare_bilstm_records(train_df)
    validation_records, validation_excluded = prepare_bilstm_records(
        validation_df
    )

    domain_dir = Path(output_dir) / domain
    domain_dir.mkdir(parents=True, exist_ok=True)

    exclusion_report = {
        "domain": domain,
        "train_excluded": train_excluded,
        "validation_excluded": validation_excluded,
        "train_excluded_count": len(train_excluded),
        "validation_excluded_count": len(validation_excluded),
    }

    exclusion_path = domain_dir / "alignment_exclusions.json"
    exclusion_path.write_text(
        json.dumps(exclusion_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nDomain: {domain}")
    print(f"Training sentences: {len(train_records)}")
    print(f"Validation sentences: {len(validation_records)}")
    print(f"Training exclusions: {len(train_excluded)}")
    print(f"Validation exclusions: {len(validation_excluded)}")
    print(f"Training aspects: {sum(r['aspect_count'] for r in train_records)}")
    print(
        "Validation aspects:",
        sum(r["aspect_count"] for r in validation_records),
    )

    model = BiLSTMAspectExtractor(config=config, device=device)
    model.fit(train_records, validation_records)

    evaluation = evaluate_exact_spans(model, validation_records)

    checkpoint_path = domain_dir / "bilstm_aspect_extractor.pt"
    model.save(checkpoint_path)

    predictions_path = domain_dir / "validation_predictions.csv"
    pd.DataFrame(evaluation.pop("predictions")).to_csv(
        predictions_path,
        index=False,
    )

    best_epoch = None
    best_validation_loss = None

    valid_history = [
        item for item in model.history
        if item["validation_loss"] is not None
    ]

    if valid_history:
        best_entry = min(
            valid_history,
            key=lambda item: item["validation_loss"],
        )
        best_epoch = best_entry["epoch"]
        best_validation_loss = best_entry["validation_loss"]

    metadata = {
        "model_family": "bilstm",
        "task": "aspect_extraction",
        "domain": domain,
        "architecture": "Embedding-BiLSTM-BIO",
        "config": model.config,
        "seed": model.config["seed"],
        "device": str(model.device),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "training": {
            "sentence_count": len(train_records),
            "aspect_count": sum(
                record["aspect_count"] for record in train_records
            ),
            "excluded_sentence_count": len(train_excluded),
        },
        "validation": {
            "sentence_count": len(validation_records),
            "aspect_count": sum(
                record["aspect_count"] for record in validation_records
            ),
            "excluded_sentence_count": len(validation_excluded),
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "exact_span_metrics": evaluation,
        },
        "vocabulary_size": len(model.vocabulary),
        "epochs_completed": len(model.history),
        "training_history": model.history,
        "checkpoint": str(checkpoint_path),
        "predictions": str(predictions_path),
        "alignment_exclusions": str(exclusion_path),
    }

    metadata_path = domain_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nExact-span validation results")
    print(f"TP:        {evaluation['true_positive']}")
    print(f"FP:        {evaluation['false_positive']}")
    print(f"FN:        {evaluation['false_negative']}")
    print(f"Precision: {evaluation['precision']:.4f}")
    print(f"Recall:    {evaluation['recall']:.4f}")
    print(f"F1:        {evaluation['f1']:.4f}")

    print("\nSaved artifacts:")
    print(f"Checkpoint:   {checkpoint_path}")
    print(f"Metadata:     {metadata_path}")
    print(f"Predictions:  {predictions_path}")
    print(f"Exclusions:   {exclusion_path}")

    return metadata


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a BiLSTM aspect extractor for one domain."
    )
    parser.add_argument(
        "--domain",
        required=True,
        choices=("laptop", "restaurant"),
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_CONFIG["batch_size"],
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=DEFAULT_CONFIG["embedding_dim"],
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=DEFAULT_CONFIG["hidden_dim"],
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=DEFAULT_CONFIG["num_layers"],
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=DEFAULT_CONFIG["dropout"],
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_CONFIG["learning_rate"],
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_CONFIG["weight_decay"],
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_CONFIG["patience"],
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=DEFAULT_CONFIG["min_frequency"],
    )
    parser.add_argument(
        "--gradient-clip",
        type=float,
        default=DEFAULT_CONFIG["gradient_clip"],
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_CONFIG["seed"],
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--runs-dir", default="artifacts/runs")
    parser.add_argument(
        "--experiment-log",
        default="reports/experiments/experiment_log.jsonl",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "embedding_dim": args.embedding_dim,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "min_frequency": args.min_frequency,
        "gradient_clip": args.gradient_clip,
        "seed": args.seed,
    }

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    train_path = PROJECT_ROOT / "data" / "processed" / f"train_{args.domain}.csv"
    validation_path = (
        PROJECT_ROOT / "data" / "processed" / f"validation_{args.domain}.csv"
    )

    run_dir, run_id = create_run(
        model_family="bilstm",
        task="aspect_extraction",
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
            config=config,
            output_dir=run_dir / "models",
            device=args.device,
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
        finish_run(run_dir, experiment_log=args.experiment_log)
    except BaseException:
        finish_run(
            run_dir,
            status="failed",
            experiment_log=args.experiment_log,
        )
        raise

    print(f"Experiment run ID: {run_id}")
    print(f"Experiment directory: {run_dir}")


if __name__ == "__main__":
    main()
