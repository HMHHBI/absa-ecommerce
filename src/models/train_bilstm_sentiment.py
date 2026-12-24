"""Train an aspect-aware BiLSTM + Attention sentiment classifier."""

import argparse
import hashlib
import json
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2, "conflict": 3}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
PAD_IDX = 0
UNK_IDX = 1


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9']+", str(text).lower())


def build_vocab(texts: list[str], min_freq: int = 2) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocab = {"<pad>": PAD_IDX, "<unk>": UNK_IDX}
    for word, freq in counts.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode_tokens(tokens: list[str], vocab: dict[str, int], max_len: int) -> list[int]:
    ids = [vocab.get(t, UNK_IDX) for t in tokens[:max_len]]
    if len(ids) < max_len:
        ids += [PAD_IDX] * (max_len - len(ids))
    return ids


class SentimentDataset(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: dict[str, int], max_text_len: int = 80, max_aspect_len: int = 12):
        self.text_ids = []
        self.aspect_ids = []
        self.labels = []
        for _, row in df.iterrows():
            text_toks = tokenize(row["text"])
            aspect_toks = tokenize(row["aspect"])
            self.text_ids.append(encode_tokens(text_toks, vocab, max_text_len))
            self.aspect_ids.append(encode_tokens(aspect_toks, vocab, max_aspect_len))
            self.labels.append(LABEL2ID[str(row["sentiment"]).strip().lower()])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(self.text_ids[idx], dtype=torch.long),
            torch.tensor(self.aspect_ids[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class BiLSTMAttentionSentiment(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128, num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attn_proj = nn.Linear(hidden_dim * 2 + embed_dim, hidden_dim)
        self.attn_score = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, text_ids: torch.Tensor, aspect_ids: torch.Tensor) -> torch.Tensor:
        text_emb = self.dropout(self.embedding(text_ids))  # (B, T, E)
        lstm_out, _ = self.lstm(text_emb)  # (B, T, 2H)

        aspect_mask = (aspect_ids != PAD_IDX).unsqueeze(-1).float()  # (B, A, 1)
        aspect_emb = self.embedding(aspect_ids) * aspect_mask  # (B, A, E)
        aspect_vec = aspect_emb.sum(dim=1) / aspect_mask.sum(dim=1).clamp(min=1.0)  # (B, E)
        aspect_exp = aspect_vec.unsqueeze(1).expand(-1, lstm_out.size(1), -1)  # (B, T, E)

        attn_input = torch.tanh(self.attn_proj(torch.cat([lstm_out, aspect_exp], dim=-1)))
        scores = self.attn_score(attn_input).squeeze(-1)  # (B, T)
        text_mask = text_ids == PAD_IDX
        scores = scores.masked_fill(text_mask, -1e9)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # (B, T, 1)

        context = (lstm_out * weights).sum(dim=1)  # (B, 2H)
        return self.classifier(self.dropout(context))


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def train_domain(
    domain: str,
    train_csv: str,
    val_csv: str,
    output_root: Path = Path("artifacts/runs"),
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    embed_dim: int = 128,
    hidden_dim: int = 128,
    dropout: float = 0.3,
) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_df = pd.read_csv(train_csv).rename(columns={"Sentence": "text", "Aspect Term": "aspect", "polarity": "sentiment"}).dropna(subset=["text", "aspect", "sentiment"])
    val_df = pd.read_csv(val_csv).rename(columns={"Sentence": "text", "Aspect Term": "aspect", "polarity": "sentiment"}).dropna(subset=["text", "aspect", "sentiment"])

    train_df = train_df[train_df["sentiment"].str.strip().str.lower().isin(LABEL2ID)]
    val_df = val_df[val_df["sentiment"].str.strip().str.lower().isin(LABEL2ID)]

    vocab = build_vocab(list(train_df["text"]) + list(train_df["aspect"]), min_freq=2)
    train_ds = SentimentDataset(train_df, vocab)
    val_ds = SentimentDataset(val_df, vocab)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = BiLSTMAttentionSentiment(
        vocab_size=len(vocab),
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_classes=len(LABEL2ID),
        dropout=dropout,
    ).to(device)

    classes = np.array([0, 1, 2])
    y_train = np.array(train_ds.labels)
    present_classes = np.unique(y_train)
    weights = np.ones(len(LABEL2ID), dtype=np.float32)
    if len(present_classes) > 0:
        computed = compute_class_weight("balanced", classes=present_classes, y=y_train)
        for cls_idx, w in zip(present_classes, computed):
            weights[cls_idx] = float(w)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_f1 = -1.0
    best_metrics: dict[str, float] = {}
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for text_ids, aspect_ids, labels in train_loader:
            text_ids, aspect_ids, labels = text_ids.to(device), aspect_ids.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(text_ids, aspect_ids)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for text_ids, aspect_ids, labels in val_loader:
                logits = model(text_ids.to(device), aspect_ids.to(device))
                preds = logits.argmax(dim=-1).cpu().tolist()
                y_pred.extend(preds)
                y_true.extend(labels.tolist())

        metrics = compute_metrics(y_true, y_pred)
        print(f"[{domain}] Epoch {epoch}/{epochs} | loss={total_loss/len(train_loader):.4f} | val_macro_f1={metrics['macro_f1']:.4f} | acc={metrics['accuracy']:.4f}")
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_metrics = metrics
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = uuid.uuid4().hex[:8]
    run_dir = output_root / f"{ts}_bilstm_sentiment_classification_{run_id}"
    model_dir = run_dir / "models" / domain
    model_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = model_dir / "model.pt"
    torch.save(best_state, ckpt_path)
    (model_dir / "vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")

    config = {
        "model_family": "bilstm",
        "task": "sentiment_classification",
        "domain": domain,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "embed_dim": embed_dim,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "vocab_size": len(vocab),
    }
    config_str = json.dumps(config, sort_keys=True)
    config_hash = hashlib.sha256(config_str.encode("utf-8")).hexdigest()[:12]
    (run_dir / "config.json").write_text(config_str + "\n", encoding="utf-8")

    run_record = {
        "run_id": run_id,
        "created_at": ts,
        "status": "completed",
        "model_family": "bilstm",
        "task": "sentiment_classification",
        "config_hash": config_hash,
        "domains": [domain],
        "results": {
            domain: {
                "checkpoint": str(ckpt_path),
                "metrics": best_metrics,
                "train_rows": len(train_df),
                "val_rows": len(val_df),
            }
        },
    }
    (run_dir / "run.json").write_text(json.dumps(run_record, indent=2) + "\n", encoding="utf-8")
    print(f"Saved run to: {run_dir} (best macro_f1={best_f1:.4f})")
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=["laptop", "restaurant"], required=True)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--output-dir", default="artifacts/runs")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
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
