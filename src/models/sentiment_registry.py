"""Single source of truth for pluggable sentiment model adapters."""

from pathlib import Path

import joblib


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
    from src.models.train_bilstm_sentiment import BiLSTMAttentionSentiment

    ckpt_path = Path(path)
    vocab = json.loads((ckpt_path.parent / "vocab.json").read_text(encoding="utf-8"))
    model = BiLSTMAttentionSentiment(vocab_size=len(vocab))
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return {"model": model, "vocab": vocab, "backend": "bilstm"}


def _load_distilbert(path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = str(path)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return {"model": model, "tokenizer": tokenizer, "backend": "distilbert"}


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
