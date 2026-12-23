import pandas as pd
import pytest

from src.models.sentiment_registry import (
    SUPPORTED_SENTIMENT_BACKENDS,
    get_sentiment_adapter,
)
from src.pipeline.absa_pipeline import ABSAPipeline


def test_supported_sentiment_backends_includes_v0_and_v1():
    assert "sentiment_v0" in SUPPORTED_SENTIMENT_BACKENDS
    assert "sentiment_v1" in SUPPORTED_SENTIMENT_BACKENDS


def test_get_sentiment_adapter_rejects_unknown_backend():
    with pytest.raises(ValueError, match="Unsupported sentiment backend"):
        get_sentiment_adapter("nonexistent_model")


def test_pipeline_rejects_unknown_sentiment_backend():
    with pytest.raises(ValueError, match="Unsupported sentiment backend"):
        ABSAPipeline(sentiment_backend="nonexistent_model")


def test_sentiment_v1_adapter_prepare_features_runs():
    adapter = get_sentiment_adapter("sentiment_v1")
    aspect_df = pd.DataFrame(
        {
            "Sentence": ["The display is great but battery life is poor."],
            "from": [4],
            "to": [11],
        }
    )
    features = adapter["prepare_features"](aspect_df)
    assert len(features) == 1
