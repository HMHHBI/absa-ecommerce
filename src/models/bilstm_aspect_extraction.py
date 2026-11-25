"""
BiLSTM-based BIO aspect extraction.

PyTorch is imported by this module. Use the dedicated
.venv-distilbert environment for local development and testing.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
    pad_sequence,
)
from torch.utils.data import DataLoader, Dataset


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

LABEL_TO_ID = {
    "O": 0,
    "B-ASP": 1,
    "I-ASP": 2,
}

ID_TO_LABEL = {
    index: label
    for label, index in LABEL_TO_ID.items()
}


DEFAULT_CONFIG = {
    "embedding_dim": 100,
    "hidden_dim": 128,
    "num_layers": 1,
    "dropout": 0.30,
    "learning_rate": 0.001,
    "weight_decay": 1e-5,
    "batch_size": 32,
    "epochs": 20,
    "patience": 4,
    "min_frequency": 1,
    "gradient_clip": 1.0,
    "seed": 42,
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_records(records, require_labels=True):
    """Validate sentence-level records used by the BIO model."""

    if records is None or len(records) == 0:
        raise ValueError("Sentence records cannot be empty.")

    validated = []

    for index, record in enumerate(records):
        if hasattr(record, "_asdict"):
            record = record._asdict()

        if not isinstance(record, dict):
            raise TypeError(
                f"Record {index} must be a dictionary-like object."
            )

        required = {"tokens"}
        if require_labels:
            required.add("labels")

        missing = required - set(record)
        if missing:
            raise ValueError(
                f"Record {index} is missing fields: {sorted(missing)}"
            )

        tokens = record["tokens"]

        if not isinstance(tokens, (list, tuple)) or not tokens:
            raise ValueError(
                f"Record {index} must contain a non-empty token sequence."
            )

        if not all(isinstance(token, str) and token for token in tokens):
            raise ValueError(
                f"Record {index} contains invalid tokens."
            )

        item = {"tokens": list(tokens)}

        if require_labels:
            labels = record["labels"]

            if not isinstance(labels, (list, tuple)):
                raise TypeError(
                    f"Record {index} labels must be a list or tuple."
                )

            if len(tokens) != len(labels):
                raise ValueError(
                    f"Token/label length mismatch in record {index}."
                )

            invalid = set(labels) - set(LABEL_TO_ID)

            if invalid:
                raise ValueError(
                    f"Unsupported BIO labels in record {index}: "
                    f"{sorted(invalid)}"
                )

            item["labels"] = list(labels)

        validated.append(item)

    return validated


def build_vocabulary(records, min_frequency=1):
    """Build vocabulary from training records only."""

    counts = Counter(
        token.lower()
        for record in records
        for token in record["tokens"]
    )

    vocabulary = {
        PAD_TOKEN: 0,
        UNK_TOKEN: 1,
    }

    for token, count in sorted(counts.items()):
        if count >= min_frequency and token not in vocabulary:
            vocabulary[token] = len(vocabulary)

    return vocabulary


class _AspectDataset(Dataset):
    def __init__(self, records, vocabulary):
        self.samples = []

        for record in records:
            token_ids = [
                vocabulary.get(token.lower(), vocabulary[UNK_TOKEN])
                for token in record["tokens"]
            ]

            label_ids = [
                LABEL_TO_ID[label]
                for label in record["labels"]
            ]

            self.samples.append(
                (
                    torch.tensor(token_ids, dtype=torch.long),
                    torch.tensor(label_ids, dtype=torch.long),
                )
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def _collate_batch(batch):
    token_sequences, label_sequences = zip(*batch)

    lengths = torch.tensor(
        [len(sequence) for sequence in token_sequences],
        dtype=torch.long,
    )

    tokens = pad_sequence(
        token_sequences,
        batch_first=True,
        padding_value=0,
    )

    labels = pad_sequence(
        label_sequences,
        batch_first=True,
        padding_value=-100,
    )

    return tokens, labels, lengths


class _BiLSTMTagger(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=100,
        hidden_dim=128,
        num_layers=1,
        dropout=0.30,
    ):
        super().__init__()

        if hidden_dim % 2 != 0:
            raise ValueError("hidden_dim must be an even number.")

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0,
        )

        self.encoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, len(LABEL_TO_ID))

    def forward(self, token_ids, lengths):
        embeddings = self.embedding(token_ids)

        packed = pack_padded_sequence(
            embeddings,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        encoded, _ = self.encoder(packed)

        encoded, _ = pad_packed_sequence(
            encoded,
            batch_first=True,
            total_length=token_ids.shape[1],
        )

        encoded = self.dropout(encoded)

        return self.classifier(encoded)


class BiLSTMAspectExtractor:
    """
    Trainable BiLSTM BIO aspect extractor.

    Input records use the existing CRF sentence-record contract:
        {
            "sentence": str,
            "tokens": list[str],
            "offsets": list[tuple[int, int]],
            "labels": list[str],
        }

    predict_sentence() accepts original regex-tokenized tokens and
    returns one BIO label per token.
    """

    def __init__(self, config=None, device=None):
        self.config = {**DEFAULT_CONFIG, **(config or {})}

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.vocabulary = None
        self.model = None
        self.history = []

    def fit(self, train_records, validation_records=None):
        train_records = validate_records(train_records)

        if validation_records is not None:
            validation_records = validate_records(validation_records)

        set_seed(self.config["seed"])

        self.vocabulary = build_vocabulary(
            train_records,
            min_frequency=self.config["min_frequency"],
        )

        train_dataset = _AspectDataset(
            train_records,
            self.vocabulary,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config["batch_size"],
            shuffle=True,
            collate_fn=_collate_batch,
        )

        self.model = _BiLSTMTagger(
            vocab_size=len(self.vocabulary),
            embedding_dim=self.config["embedding_dim"],
            hidden_dim=self.config["hidden_dim"],
            num_layers=self.config["num_layers"],
            dropout=self.config["dropout"],
        ).to(self.device)

        label_counts = Counter(
            label
            for record in train_records
            for label in record["labels"]
        )

        total_labels = sum(label_counts.values())

        class_weights = torch.tensor(
            [
                (
                    total_labels / (len(LABEL_TO_ID) * label_counts[label])
                ) ** 0.5
                if label_counts[label] else 1.0
                for label in LABEL_TO_ID
            ],
            dtype=torch.float32,
            device=self.device,
        )

        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=-100,
        )

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=self.config["weight_decay"],
        )

        validation_dataset = None
        validation_loader = None

        if validation_records is not None:
            validation_dataset = _AspectDataset(
                validation_records,
                self.vocabulary,
            )

            validation_loader = DataLoader(
                validation_dataset,
                batch_size=self.config["batch_size"],
                shuffle=False,
                collate_fn=_collate_batch,
            )

        best_loss = float("inf")
        best_state = None
        epochs_without_improvement = 0

        for epoch in range(self.config["epochs"]):
            self.model.train()
            total_loss = 0.0

            for token_ids, label_ids, lengths in train_loader:
                token_ids = token_ids.to(self.device)
                label_ids = label_ids.to(self.device)
                lengths = lengths.to(self.device)

                optimizer.zero_grad(set_to_none=True)

                logits = self.model(token_ids, lengths)

                loss = criterion(
                    logits.reshape(-1, len(LABEL_TO_ID)),
                    label_ids.reshape(-1),
                )

                loss.backward()

                nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config["gradient_clip"],
                )

                optimizer.step()
                total_loss += loss.item()

            train_loss = total_loss / len(train_loader)

            validation_loss = None

            if validation_loader is not None:
                validation_loss = self._calculate_loss(
                    validation_loader,
                    criterion,
                )

            monitored_loss = (
                validation_loss
                if validation_loss is not None
                else train_loss
            )

            self.history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                }
            )

            print(
                f"Epoch {epoch + 1}/{self.config['epochs']} "
                f"- train_loss: {train_loss:.4f}"
                + (
                    f" - validation_loss: {validation_loss:.4f}"
                    if validation_loss is not None
                    else ""
                )
            )

            if monitored_loss < best_loss:
                best_loss = monitored_loss

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }

                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if (
                validation_loader is not None
                and epochs_without_improvement >= self.config["patience"]
            ):
                print("Early stopping triggered.")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.model.to(self.device)
        self.model.eval()

        return self

    def _calculate_loss(self, loader, criterion):
        self.model.eval()
        total_loss = 0.0

        with torch.inference_mode():
            for token_ids, label_ids, lengths in loader:
                token_ids = token_ids.to(self.device)
                label_ids = label_ids.to(self.device)
                lengths = lengths.to(self.device)

                logits = self.model(token_ids, lengths)

                loss = criterion(
                    logits.reshape(-1, len(LABEL_TO_ID)),
                    label_ids.reshape(-1),
                )

                total_loss += loss.item()

        return total_loss / len(loader)

    def predict_sentence(self, tokens):
        """Predict one BIO label for every supplied original token."""

        if self.model is None or self.vocabulary is None:
            raise RuntimeError(
                "BiLSTM aspect extractor has not been trained or loaded."
            )

        if not isinstance(tokens, (list, tuple)):
            raise TypeError("Tokens must be a list or tuple.")

        if not tokens:
            return []

        if not all(isinstance(token, str) and token for token in tokens):
            raise ValueError("Tokens must contain non-empty strings.")

        token_ids = [
            self.vocabulary.get(
                token.lower(),
                self.vocabulary[UNK_TOKEN],
            )
            for token in tokens
        ]

        input_tensor = torch.tensor(
            [token_ids],
            dtype=torch.long,
            device=self.device,
        )

        lengths = torch.tensor(
            [len(token_ids)],
            dtype=torch.long,
            device=self.device,
        )

        self.model.eval()

        with torch.inference_mode():
            logits = self.model(input_tensor, lengths)
            predictions = logits.argmax(dim=-1)[0].tolist()

        return [ID_TO_LABEL[index] for index in predictions]

    def save(self, path):
        if self.model is None or self.vocabulary is None:
            raise RuntimeError("Cannot save an untrained model.")

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "vocabulary": self.vocabulary,
                "config": self.config,
                "label_to_id": LABEL_TO_ID,
                "history": self.history,
            },
            destination,
        )

    @classmethod
    def load(cls, path, device=None):
        checkpoint_path = Path(path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"BiLSTM checkpoint not found: {checkpoint_path}"
            )

        selected_device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=selected_device,
            weights_only=True,
        )

        if checkpoint["label_to_id"] != LABEL_TO_ID:
            raise ValueError("Checkpoint BIO label mapping is incompatible.")

        instance = cls(
            config=checkpoint["config"],
            device=selected_device,
        )

        instance.vocabulary = checkpoint["vocabulary"]
        instance.history = checkpoint.get("history", [])

        instance.model = _BiLSTMTagger(
            vocab_size=len(instance.vocabulary),
            embedding_dim=instance.config["embedding_dim"],
            hidden_dim=instance.config["hidden_dim"],
            num_layers=instance.config["num_layers"],
            dropout=instance.config["dropout"],
        ).to(instance.device)

        instance.model.load_state_dict(checkpoint["state_dict"])
        instance.model.eval()

        return instance


def train_bilstm_aspect_extractor(
    train_records,
    validation_records=None,
    config=None,
    device=None,
):
    """Convenience function for training the aspect extractor."""

    extractor = BiLSTMAspectExtractor(
        config=config,
        device=device,
    )

    return extractor.fit(
        train_records,
        validation_records=validation_records,
    )
