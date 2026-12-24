"""Single source of truth for pluggable sentiment model adapters."""

from pathlib import Path

import joblib


class BiLSTMSentimentAdapter:
    """Inference wrapper exposing .predict(aspect_df) for BiLSTM+Attention."""

    def __init__(self, model, vocab, id2label, max_text_len=80, max_aspect_len=12):
        self.model = model
        self.vocab = vocab
        self.id2label = id2label
        self.max_text_len = max_text_len
        self.max_aspect_len = max_aspect_len
        self.backend = "bilstm"

    def predict(self, aspect_df):
        import torch
        from src.models.train_bilstm_sentiment import encode_tokens, tokenize

        if len(aspect_df) == 0:
            return []

        text_batch = [
            encode_tokens(tokenize(str(s)), self.vocab, self.max_text_len)
            for s in aspect_df["Sentence"]
        ]
        aspect_batch = [
            encode_tokens(tokenize(str(a)), self.vocab, self.max_aspect_len)
            for a in aspect_df["Aspect Term"]
        ]
        text_tensor = torch.tensor(text_batch, dtype=torch.long)
        aspect_tensor = torch.tensor(aspect_batch, dtype=torch.long)

        with torch.no_grad():
            logits = self.model(text_tensor, aspect_tensor)
            pred_ids = torch.argmax(logits, dim=-1).tolist()

        return [self.id2label[int(idx)] for idx in pred_ids]


class DistilBERTSentimentAdapter:
    """Inference wrapper exposing .predict(aspect_df) for DistilBERT sentence-pair."""

    def __init__(self, model, tokenizer, id2label, max_length=256):
        self.model = model
        self.tokenizer = tokenizer
        self.id2label = id2label
        self.max_length = max_length
        self.backend = "distilbert"

    def predict(self, aspect_df):
        import torch

        if len(aspect_df) == 0:
            return []

        sentences = aspect_df["Sentence"].astype(str).tolist()
        aspects = aspect_df["Aspect Term"].astype(str).tolist()
        inputs = self.tokenizer(
            sentences,
            aspects,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        with torch.no_grad():
            logits = self.model(**inputs).logits
            pred_ids = torch.argmax(logits, dim=-1).tolist()

        return [self.id2label[int(idx)] for idx in pred_ids]


def _load_v0(path):
    from src.pipeline import absa_pipeline

    return absa_pipeline.load_baseline(path)


def _train_v0(train_df):
    from src.pipeline import absa_pipeline

    return absa_pipeline.train_baseline(train_df)


def _prepare_features_v0(aspect_df):
    from src.pipeline import absa_pipeline

    return absa_pipeline.prepare_features(aspect_df)


def _train_sentiment_v1(train_df):
    from src.models.sentiment_v1 import train_sentiment_v1

    return train_sentiment_v1(train_df)


def _prepare_features_v1(aspect_df):
    from src.models.sentiment_v1 import prepare_features_v1

    return prepare_features_v1(aspect_df)


def _load_bilstm(path):
    import json
    import torch
    from src.models.train_bilstm_sentiment import (
        BiLSTMAttentionSentiment,
        ID2LABEL,
    )

    ckpt_path = Path(path)
    vocab = json.loads(
        (ckpt_path.parent / "vocab.json").read_text(encoding="utf-8")
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    config_path = ckpt_path.parents[2] / "config.json"
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.is_file()
        else {}
    )

    embed_dim = int(state["embedding.weight"].shape[1])
    hidden_dim = int(state["lstm.weight_hh_l0"].shape[1])
    num_classes = int(state["classifier.weight"].shape[0])

    if len(vocab) != int(state["embedding.weight"].shape[0]):
        raise ValueError("BiLSTM vocabulary size does not match checkpoint.")

    model = BiLSTMAttentionSentiment(
        vocab_size=len(vocab),
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        dropout=float(config.get("dropout", 0.3)),
    )
    model.load_state_dict(state)
    model.eval()

    return BiLSTMSentimentAdapter(
        model=model,
        vocab=vocab,
        id2label=ID2LABEL,
    )


def _load_distilbert(path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from src.models.train_distilbert_sentiment import ID2LABEL

    model_dir = str(path)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    raw_id2label = getattr(model.config, "id2label", None) or {}
    id2label = (
        {int(k): str(v).lower() for k, v in raw_id2label.items()}
        if raw_id2label
        else dict(ID2LABEL)
    )
    return DistilBERTSentimentAdapter(model=model, tokenizer=tokenizer, id2label=id2label)


def _train_neural_unsupported(train_df):
    raise NotImplementedError(
        "Neural sentiment models (BiLSTM / DistilBERT) are trained via Colab notebooks "
        "and imported with scripts/import_run.py."
    )


def _prepare_features_passthrough(aspect_df):
    return aspect_df


SENTIMENT_ADAPTERS = {
    "sentiment_v0": {
        "load": _load_v0,
        "train": _train_v0,
        "prepare_features": _prepare_features_v0,
    },
    "sentiment_v1": {
        "load": joblib.load,
        "train": _train_sentiment_v1,
        "prepare_features": _prepare_features_v1,
    },
    "bilstm": {
        "load": _load_bilstm,
        "train": _train_neural_unsupported,
        "prepare_features": _prepare_features_passthrough,
    },
    "distilbert": {
        "load": _load_distilbert,
        "train": _train_neural_unsupported,
        "prepare_features": _prepare_features_passthrough,
    },
}

SUPPORTED_SENTIMENT_BACKENDS = frozenset(SENTIMENT_ADAPTERS.keys())


def get_sentiment_adapter(backend):
    """Return the adapter dictionary for a supported sentiment backend."""
    if backend not in SENTIMENT_ADAPTERS:
        raise ValueError(
            f"Unsupported sentiment backend: {backend!r}. "
            f"Choose from {sorted(SENTIMENT_ADAPTERS)}."
        )
    return SENTIMENT_ADAPTERS[backend]
