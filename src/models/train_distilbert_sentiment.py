"""Fine-tune DistilBERT for Aspect-Level Sentiment Classification (4 classes).

Input format (sentence-pair):
    [CLS] <review_sentence> [SEP] <aspect_term> [SEP]

Outputs a checkpoint directory + metrics.json + run.json compatible with
artifacts/runs/ and src/experiments/model_management.py.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

LABELS = ["positive", "negative", "neutral", "conflict"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}
MODEL_NAME = "distilbert-base-uncased"


class ABSASentimentDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = 256):
        self.sentences = df["Sentence"].astype(str).tolist()
        self.aspects = [
            str(s)[int(start):int(end)]
            for s, start, end in zip(df["Sentence"], df["from"], df["to"])
        ]
        self.labels = [LABEL2ID[str(p).lower()] for p in df["polarity"]]
        self.encodings = tokenizer(
            self.sentences,
            self.aspects,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(
            weight=self.class_weights.to(logits.device)
        )
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
    }


def train_domain(
    domain: str,
    train_csv: str,
    val_csv: str,
    output_root: Path,
    epochs: int = 4,
    batch_size: int = 16,
    lr: float = 2e-5,
):
    train_df = pd.read_csv(train_csv).reset_index(drop=True)
    val_df = pd.read_csv(val_csv).reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds = ABSASentimentDataset(train_df, tokenizer)
    val_ds = ABSASentimentDataset(val_df, tokenizer)

    y_train = np.array([LABEL2ID[str(p).lower()] for p in train_df["polarity"]])
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(LABELS)),
        y=y_train,
    )
    class_weights = torch.tensor(weights, dtype=torch.float)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    run_id = uuid4().hex[:12]
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / f"{ts}_distilbert_sentiment_classification_{run_id}"
    model_dir = run_dir / "models" / domain / "best_model"
    model_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        seed=42,
        report_to="none",
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    preds_output = trainer.predict(val_ds)
    preds = np.argmax(preds_output.predictions, axis=-1)
    y_val = preds_output.label_ids

    val_preds_df = pd.DataFrame({
        "polarity": [LABELS[i] for i in y_val],
        "predicted": [LABELS[i] for i in preds],
    })
    val_preds_df.to_csv(model_dir.parent / "validation_predictions.csv", index=False)

    acc = float(accuracy_score(y_val, preds))
    macro_f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_val, preds, average="weighted", zero_division=0))
    per_class = {
        lbl: round(float(f1_score(y_val, preds, labels=[idx], average="macro", zero_division=0)), 4)
        for idx, lbl in enumerate(LABELS)
    }

    rel_checkpoint = f"artifacts/runs/{run_dir.name}/models/{domain}/best_model"

    metrics = {
        "run_id": run_id,
        "domain": domain,
        "model": "distilbert",
        "task": "sentiment_classification",
        "validation_annotations": len(val_df),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class_f1": per_class,
        "model_path": rel_checkpoint,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    completed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    config = {
        "model_name": MODEL_NAME,
        "domain": domain,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "max_length": 256,
        "seed": 42,
    }
    config_text = json.dumps(config, indent=2)
    (run_dir / "config.json").write_text(config_text, encoding="utf-8")
    config_sha256 = hashlib.sha256(config_text.encode("utf-8")).hexdigest()

    run_meta = {
        "run_id": run_id,
        "model_family": "distilbert",
        "task": "sentiment_classification",
        "status": "completed",
        "created_at": ts,
        "completed_at": completed_at,
        "domains": [domain],
        "config_snapshot": f"artifacts/runs/{run_dir.name}/config.json",
        "results": {
            domain: {
                "domain": domain,
                "checkpoint": rel_checkpoint,
                "accuracy": round(acc, 4),
                "macro_f1": round(macro_f1, 4),
                "weighted_f1": round(weighted_f1, 4),
            }
        },
        "provenance": {
            "source": {"environment": "colab_standalone"},
            "environment": {},
            "datasets": {
                "train_csv": str(train_csv),
                "val_csv": str(val_csv),
            },
            "config_sha256": config_sha256,
        },
    }
    (run_dir / "run.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    print(f"\n=== {domain.upper()} (run_id={run_id}) ===")
    print(f"Accuracy:    {acc:.4f}")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(f"Per-class:   {per_class}")
    print(f"Saved to:    {model_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=["laptop", "restaurant"], required=True)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--output-dir", default="artifacts/runs")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    train_domain(
        domain=args.domain,
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        output_root=Path(args.output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
