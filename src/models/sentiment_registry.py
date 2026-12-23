"""Single source of truth for pluggable sentiment model adapters."""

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
