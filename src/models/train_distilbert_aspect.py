"""Train and evaluate a domain-specific DistilBERT BIO aspect extractor."""

import argparse
import json
import math
import platform
import random
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.models.aspect_extraction_distilbert import DistilBERTAspectExtractor
from src.models.bilstm_data import prepare_bilstm_records
from src.models.distilbert_data import (
    LABEL2ID,
    encode_distilbert_records,
    collate_distilbert_batch,
)
from src.models.evaluate_aspect_cv import extract_spans
from src.experiments.run_manager import (
    create_run,
    finish_run,
    record_domain_result,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


DEFAULT_CONFIG = {
    "model_name": "distilbert/distilbert-base-uncased",
    "epochs": 3,
    "batch_size": 8,
    "gradient_accumulation_steps": 2,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "patience": 2,
    "max_length": 512,
    "max_grad_norm": 1.0,
    "seed": 42,
}

ID2LABEL = {value: key for key, value in LABEL2ID.items()}


class DistilBERTDataset(Dataset):
    """PyTorch dataset containing already aligned WordPiece records."""

    def __init__(self, records):
        if not records:
            raise ValueError("Dataset cannot be empty")
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_validation_loss(model, loader, device):
    """Calculate validation loss weighted by supervised tokens."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            token_count = int(batch["labels"].ne(-100).sum().item())
            if token_count == 0:
                continue

            outputs = model(**batch)
            total_loss += outputs.loss.item() * token_count
            total_tokens += token_count

    if total_tokens == 0:
        raise ValueError("Validation loader has no supervised tokens")

    return total_loss / total_tokens


def evaluate_exact_spans(model, records):
    """Evaluate predictions using exact character-offset spans."""
    true_positive = 0
    false_positive = 0
    false_negative = 0
    predictions = []

    for record in records:
        gold = set(
            extract_spans(record["offsets"], record["labels"])
        )

        predicted_labels = model.predict_sentence(record["sentence"])
        predicted = set(
            extract_spans(record["offsets"], predicted_labels)
        )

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


def validate_training_config(config):
    """Validate DistilBERT training hyperparameters before starting."""

    integer_fields = (
        "epochs",
        "batch_size",
        "gradient_accumulation_steps",
        "patience",
        "max_length",
    )
    for key in integer_fields:
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key} must be a positive integer")

    positive_float_fields = ("learning_rate", "max_grad_norm")
    for key in positive_float_fields:
        value = config[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{key} must be a finite positive number")

    weight_decay = config["weight_decay"]
    if (
        isinstance(weight_decay, bool)
        or not isinstance(weight_decay, (int, float))
        or not math.isfinite(weight_decay)
        or weight_decay < 0
    ):
        raise ValueError("weight_decay must be a finite non-negative number")

    warmup_ratio = config["warmup_ratio"]
    if (
        isinstance(warmup_ratio, bool)
        or not isinstance(warmup_ratio, (int, float))
        or not math.isfinite(warmup_ratio)
        or not 0 <= warmup_ratio <= 1
    ):
        raise ValueError("warmup_ratio must be between 0 and 1")

    if config["max_length"] > 512:
        raise ValueError("max_length cannot exceed DistilBERT's 512-token limit")

    if not isinstance(config["model_name"], str) or not config["model_name"].strip():
        raise ValueError("model_name must be a non-empty string")

    if isinstance(config["seed"], bool) or not isinstance(config["seed"], int):
        raise ValueError("seed must be an integer")


def train_domain(
    domain,
    config=None,
    output_dir="artifacts/distilbert_training_v1",
    device=None,
    train_path=None,
    validation_path=None,
):
    """Train one domain-specific DistilBERT aspect extractor."""
    if domain not in {"laptop", "restaurant"}:
        raise ValueError("domain must be 'laptop' or 'restaurant'")

    config = {**DEFAULT_CONFIG, **(config or {})}
    validate_training_config(config)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    device = torch.device(device)
    set_seed(config["seed"])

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

    for dataset_path in (train_path, validation_path):
        if not dataset_path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}"
            )

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    train_records, train_excluded = prepare_bilstm_records(train_df)
    validation_records, validation_excluded = prepare_bilstm_records(
        validation_df
    )

    if not train_records or not validation_records:
        raise ValueError("Training and validation records must not be empty")

    output_domain = Path(output_dir) / domain
    checkpoint_dir = output_domain / "best_model"

    if output_domain.exists():
        raise FileExistsError(
            f"Training output directory already exists: {output_domain}. "
            "Choose a new --output-dir or move the existing directory first."
        )

    output_domain.mkdir(parents=True, exist_ok=False)

    exclusion_report = {
        "domain": domain,
        "train_excluded": train_excluded,
        "validation_excluded": validation_excluded,
        "train_excluded_count": len(train_excluded),
        "validation_excluded_count": len(validation_excluded),
    }

    exclusion_path = output_domain / "alignment_exclusions.json"
    exclusion_path.write_text(
        json.dumps(exclusion_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nDomain: {domain}")
    print(f"Device: {device}")
    print(f"Training sentences: {len(train_records)}")
    print(f"Validation sentences: {len(validation_records)}")
    print(f"Training exclusions: {len(train_excluded)}")
    print(f"Validation exclusions: {len(validation_excluded)}")

    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"],
        use_fast=True,
    )

    if not tokenizer.is_fast:
        raise ValueError("DistilBERT training requires a fast tokenizer")

    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer does not define a PAD token")

    train_encoded = encode_distilbert_records(
        train_records,
        tokenizer,
        max_length=config["max_length"],
    )
    validation_encoded = encode_distilbert_records(
        validation_records,
        tokenizer,
        max_length=config["max_length"],
    )

    train_dataset = DistilBERTDataset(train_encoded)
    validation_dataset = DistilBERTDataset(validation_encoded)

    collator = partial(
        collate_distilbert_batch,
        pad_token_id=tokenizer.pad_token_id,
    )

    generator = torch.Generator()
    generator.manual_seed(config["seed"])

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collator,
        generator=generator,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    model = AutoModelForTokenClassification.from_pretrained(
        config["model_name"],
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    accumulation_steps = config["gradient_accumulation_steps"]
    optimizer_steps_per_epoch = math.ceil(
        len(train_loader) / accumulation_steps
    )
    total_steps = optimizer_steps_per_epoch * config["epochs"]
    warmup_steps = int(total_steps * config["warmup_ratio"])

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_validation_loss = float("inf")
    best_epoch = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(config["epochs"]):
        model.train()
        optimizer.zero_grad()

        epoch_loss = 0.0
        epoch_tokens = 0
        accumulated_tokens = 0

        for batch_index, batch in enumerate(train_loader):
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            token_count = int(batch["labels"].ne(-100).sum().item())
            if token_count == 0:
                raise ValueError(
                    "Training batch has no supervised tokens"
                )

            outputs = model(**batch)
            loss = outputs.loss

            epoch_loss += loss.item() * token_count
            epoch_tokens += token_count

            # Accumulate summed token loss, then normalize per update group.
            (loss * token_count).backward()
            accumulated_tokens += token_count

            is_update_step = (
                (batch_index + 1) % accumulation_steps == 0
                or batch_index + 1 == len(train_loader)
            )

            if is_update_step:
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(accumulated_tokens)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config["max_grad_norm"],
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                accumulated_tokens = 0

        if epoch_tokens == 0:
            raise ValueError("Training loader has no supervised tokens")

        train_loss = epoch_loss / epoch_tokens

        validation_loss = calculate_validation_loss(
            model,
            validation_loader,
            device,
        )

        epoch_result = {
            "epoch": epoch + 1,
            "training_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": scheduler.get_last_lr()[0],
        }
        history.append(epoch_result)

        print(
            f"Epoch {epoch + 1}/{config['epochs']} | "
            f"train_loss={train_loss:.4f} | "
            f"validation_loss={validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            print(f"Saved best checkpoint: {checkpoint_dir}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config["patience"]:
            print("Early stopping triggered.")
            break

    if not checkpoint_dir.is_dir():
        raise RuntimeError("Training did not produce a best checkpoint")

    # Evaluate the saved best model, not the final in-memory epoch.
    best_extractor = DistilBERTAspectExtractor(
        model_dir=checkpoint_dir
    )
    evaluation = evaluate_exact_spans(
        best_extractor,
        validation_records,
    )

    predictions_path = output_domain / "validation_predictions.csv"
    pd.DataFrame(evaluation.pop("predictions")).to_csv(
        predictions_path,
        index=False,
    )

    metadata = {
        "model_family": "distilbert",
        "task": "aspect_extraction",
        "domain": domain,
        "architecture": "DistilBERT-TokenClassification-BIO",
        "config": config,
        "seed": config["seed"],
        "device": str(device),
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
        "epochs_completed": len(history),
        "training_history": history,
        "checkpoint": str(checkpoint_dir),
        "predictions": str(predictions_path),
        "alignment_exclusions": str(exclusion_path),
    }

    metadata_path = output_domain / "metadata.json"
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
    print(f"Checkpoint:  {checkpoint_dir}")
    print(f"Metadata:    {metadata_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Exclusions:  {exclusion_path}")

    return metadata


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a DistilBERT aspect extractor for one domain."
    )
    parser.add_argument(
        "--domain",
        required=True,
        choices=("laptop", "restaurant"),
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_CONFIG["model_name"],
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_CONFIG["batch_size"],
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=DEFAULT_CONFIG["gradient_accumulation_steps"],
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

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    config = {
        **DEFAULT_CONFIG,
        "model_name": args.model_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": (
            args.gradient_accumulation_steps
        ),
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "seed": args.seed,
    }

    train_path = (
        PROJECT_ROOT / "data" / "processed" / f"train_{args.domain}.csv"
    )
    validation_path = (
        PROJECT_ROOT / "data" / "processed" / f"validation_{args.domain}.csv"
    )

    run_dir, run_id = create_run(
        model_family="distilbert",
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
