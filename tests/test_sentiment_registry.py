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


def test_supported_sentiment_backends_includes_all_registered_adapters():
    assert SUPPORTED_SENTIMENT_BACKENDS == {
        "sentiment_v0",
        "sentiment_v1",
        "bilstm",
        "distilbert",
    }


def test_bilstm_loader_reconstructs_non_default_dimensions(tmp_path):
    torch = pytest.importorskip("torch")

    from src.models.sentiment_registry import _load_bilstm
    from src.models.train_bilstm_sentiment import BiLSTMAttentionSentiment

    run_dir = tmp_path / "synthetic_bilstm_run"
    model_dir = run_dir / "models" / "laptop"
    model_dir.mkdir(parents=True)

    vocab = {
        "<pad>": 0,
        "<unk>": 1,
        "the": 2,
        "battery": 3,
        "life": 4,
    }

    model = BiLSTMAttentionSentiment(
        vocab_size=len(vocab),
        embed_dim=16,
        hidden_dim=12,
        num_classes=4,
        dropout=0.2,
    )

    checkpoint_path = model_dir / "model.pt"
    torch.save(model.state_dict(), checkpoint_path)

    (model_dir / "vocab.json").write_text(
        __import__("json").dumps(vocab),
        encoding="utf-8",
    )
    (run_dir / "config.json").write_text(
        '{"dropout": 0.2}',
        encoding="utf-8",
    )

    adapter = _load_bilstm(checkpoint_path)

    assert adapter.model.embedding.embedding_dim == 16
    assert adapter.model.lstm.hidden_size == 12
    assert adapter.model.classifier.out_features == 4
    assert adapter.model.dropout.p == pytest.approx(0.2)
    assert adapter.model.training is False
    assert len(adapter.vocab) == 5


def test_bilstm_loader_rejects_vocabulary_checkpoint_mismatch(tmp_path):
    torch = pytest.importorskip("torch")

    from src.models.sentiment_registry import _load_bilstm
    from src.models.train_bilstm_sentiment import BiLSTMAttentionSentiment

    run_dir = tmp_path / "mismatched_bilstm_run"
    model_dir = run_dir / "models" / "laptop"
    model_dir.mkdir(parents=True)

    model = BiLSTMAttentionSentiment(
        vocab_size=5,
        embed_dim=16,
        hidden_dim=12,
        num_classes=4,
    )

    checkpoint_path = model_dir / "model.pt"
    torch.save(model.state_dict(), checkpoint_path)

    # The vocabulary has four entries, but the checkpoint has five embeddings.
    vocab = {
        "<pad>": 0,
        "<unk>": 1,
        "battery": 2,
        "life": 3,
    }
    (model_dir / "vocab.json").write_text(
        __import__("json").dumps(vocab),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="vocabulary size"):
        _load_bilstm(checkpoint_path)


def test_bilstm_adapter_predicts_supported_four_class_label():
    pytest.importorskip("torch")

    from src.models.sentiment_registry import _load_bilstm
    from src.models.train_bilstm_sentiment import BiLSTMAttentionSentiment

    import json
    import torch

    vocab = {
        "<pad>": 0,
        "<unk>": 1,
        "the": 2,
        "battery": 3,
        "life": 4,
        "is": 5,
        "great": 6,
    }

    model = BiLSTMAttentionSentiment(
        vocab_size=len(vocab),
        embed_dim=16,
        hidden_dim=12,
        num_classes=4,
    )

    # Build a temporary checkpoint in the expected run-directory layout.
    # The loader is exercised independently in the dimension test above;
    # this test focuses on adapter inference.
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as temp_dir:
        run_dir = Path(temp_dir)
        model_dir = run_dir / "models" / "laptop"
        model_dir.mkdir(parents=True)

        checkpoint_path = model_dir / "model.pt"
        torch.save(model.state_dict(), checkpoint_path)
        (model_dir / "vocab.json").write_text(
            json.dumps(vocab),
            encoding="utf-8",
        )
        (run_dir / "config.json").write_text(
            '{"dropout": 0.3}',
            encoding="utf-8",
        )

        adapter = _load_bilstm(checkpoint_path)

        aspect_df = pd.DataFrame(
            [
                {
                    "Sentence": "The battery life is great.",
                    "Aspect Term": "battery life",
                    "from": 4,
                    "to": 16,
                }
            ]
        )

        predictions = adapter.predict(aspect_df)

    assert len(predictions) == 1
    assert predictions[0] in {
        "positive",
        "negative",
        "neutral",
        "conflict",
    }


def test_distilbert_adapter_maps_all_four_class_ids():
    torch = pytest.importorskip("torch")

    from types import SimpleNamespace

    from src.models.sentiment_registry import DistilBERTSentimentAdapter

    class FakeTokenizer:
        def __call__(
            self,
            sentences,
            aspects,
            **kwargs,
        ):
            assert len(sentences) == 4
            assert len(aspects) == 4
            assert kwargs["return_tensors"] == "pt"

            return {
                "input_ids": torch.tensor(
                    [[1], [2], [3], [4]],
                    dtype=torch.long,
                )
            }

    class FakeModel:
        def __call__(self, **inputs):
            assert "input_ids" in inputs

            # Argmax IDs: 0, 1, 2, 3.
            return SimpleNamespace(
                logits=torch.tensor(
                    [
                        [10.0, 0.0, 0.0, 0.0],
                        [0.0, 10.0, 0.0, 0.0],
                        [0.0, 0.0, 10.0, 0.0],
                        [0.0, 0.0, 0.0, 10.0],
                    ]
                )
            )

    adapter = DistilBERTSentimentAdapter(
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        id2label={
            0: "positive",
            1: "negative",
            2: "neutral",
            3: "conflict",
        },
    )

    aspect_df = pd.DataFrame(
        {
            "Sentence": [
                "The battery is great.",
                "The screen is poor.",
                "The keyboard is acceptable.",
                "The display is inconsistent.",
            ],
            "Aspect Term": [
                "battery",
                "screen",
                "keyboard",
                "display",
            ],
        }
    )

    assert adapter.predict(aspect_df) == [
        "positive",
        "negative",
        "neutral",
        "conflict",
    ]


def test_neural_sentiment_adapters_return_empty_for_empty_input():
    pytest.importorskip("torch")

    from src.models.sentiment_registry import (
        BiLSTMSentimentAdapter,
        DistilBERTSentimentAdapter,
    )

    class UnusedModel:
        def __call__(self, *args, **kwargs):
            raise AssertionError("Model should not run for empty input")

    class UnusedTokenizer:
        def __call__(self, *args, **kwargs):
            raise AssertionError("Tokenizer should not run for empty input")

    bilstm = BiLSTMSentimentAdapter(
        model=UnusedModel(),
        vocab={},
        id2label={},
    )
    distilbert = DistilBERTSentimentAdapter(
        model=UnusedModel(),
        tokenizer=UnusedTokenizer(),
        id2label={},
    )

    empty_df = pd.DataFrame(
        columns=["Sentence", "Aspect Term", "from", "to"]
    )

    assert bilstm.predict(empty_df) == []
    assert distilbert.predict(empty_df) == []
