import pandas as pd
import pytest

import src.pipeline.absa_pipeline as pipeline_module
from src.pipeline.absa_pipeline import ABSAPipeline


def test_fit_rejects_missing_columns():
    pipeline = ABSAPipeline()
    df = pd.DataFrame({"Sentence": ["Good screen"]})

    with pytest.raises(ValueError, match="missing columns"):
        pipeline.fit(df)


def test_fit_rejects_empty_dataframe():
    pipeline = ABSAPipeline()
    df = pd.DataFrame(
        columns=["Sentence", "from", "to", "polarity"]
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        pipeline.fit(df)


def test_predict_rejects_non_string_input():
    pipeline = ABSAPipeline()

    with pytest.raises(TypeError, match="must be a string"):
        pipeline.predict(123)


def test_predict_rejects_empty_sentence():
    pipeline = ABSAPipeline()

    with pytest.raises(ValueError, match="cannot be empty"):
        pipeline.predict("   ")


def test_predict_requires_training():
    pipeline = ABSAPipeline()

    with pytest.raises(RuntimeError, match="not been trained"):
        pipeline.predict("The screen is excellent.")


def test_predict_returns_empty_aspects_when_none_found(monkeypatch):
    pipeline = ABSAPipeline()
    pipeline.aspect_model = object()
    pipeline.sentiment_model = object()

    monkeypatch.setattr(
        pipeline_module,
        "tokenize_with_offsets",
        lambda sentence: [
            {"token": "hello", "start": 0, "end": 5}
        ],
    )
    monkeypatch.setattr(
        pipeline_module,
        "predict_sentence",
        lambda model, tokens: ["O"],
    )

    result = pipeline.predict("hello")

    assert result == {
        "sentence": "hello",
        "aspects": [],
    }


def test_predict_reconstructs_aspect_and_sentiment(monkeypatch):
    class FakeSentimentModel:
        def predict(self, features):
            return ["positive"]

    pipeline = ABSAPipeline()
    pipeline.aspect_model = object()
    pipeline.sentiment_model = FakeSentimentModel()

    sentence = "screen works"

    monkeypatch.setattr(
        pipeline_module,
        "tokenize_with_offsets",
        lambda text: [
            {"token": "screen", "start": 0, "end": 6},
            {"token": "works", "start": 7, "end": 12},
        ],
    )
    monkeypatch.setattr(
        pipeline_module,
        "predict_sentence",
        lambda model, tokens: ["B-ASP", "O"],
    )
    monkeypatch.setattr(
        pipeline_module,
        "prepare_features",
        lambda df: ["mock sentiment input"],
    )

    result = pipeline.predict(sentence)

    assert result == {
        "sentence": sentence,
        "aspects": [
            {
                "term": "screen",
                "from": 0,
                "to": 6,
                "sentiment": "positive",
            }
        ],
    }


def test_predict_rejects_bio_token_count_mismatch(monkeypatch):
    pipeline = ABSAPipeline()
    pipeline.aspect_model = object()
    pipeline.sentiment_model = object()

    monkeypatch.setattr(
        pipeline_module,
        "tokenize_with_offsets",
        lambda sentence: [
            {"token": "screen", "start": 0, "end": 6}
        ],
    )
    monkeypatch.setattr(
        pipeline_module,
        "predict_sentence",
        lambda model, tokens: ["B-ASP", "O"],
    )

    with pytest.raises(ValueError, match="length does not match"):
        pipeline.predict("screen")


def test_predict_rejects_incomplete_sentiment_predictions(monkeypatch):
    class FakeSentimentModel:
        def predict(self, features):
            return ["positive"]

    pipeline = ABSAPipeline()
    pipeline.aspect_model = object()
    pipeline.sentiment_model = FakeSentimentModel()

    monkeypatch.setattr(
        pipeline_module,
        "tokenize_with_offsets",
        lambda sentence: [
            {"token": "screen", "start": 0, "end": 6},
            {"token": "and", "start": 7, "end": 10},
            {"token": "battery", "start": 11, "end": 18},
        ],
    )
    monkeypatch.setattr(
        pipeline_module,
        "predict_sentence",
        lambda model, tokens: ["B-ASP", "O", "B-ASP"],
    )
    monkeypatch.setattr(
        pipeline_module,
        "prepare_features",
        lambda df: ["feature-1", "feature-2"],
    )

    with pytest.raises(ValueError, match="Sentiment predictions"):
        pipeline.predict("screen and battery")


def test_fit_trains_and_stores_both_models(monkeypatch):
    fake_records = [{"sentence": "screen is good"}]
    fake_aspect_model = object()
    fake_sentiment_model = object()

    calls = {}

    def fake_prepare_sentence_records(df):
        calls["prepare"] = df
        return fake_records

    def fake_train_aspect(records):
        calls["aspect_train"] = records
        return fake_aspect_model

    def fake_train_sentiment(df):
        calls["sentiment_train"] = df
        return fake_sentiment_model

    monkeypatch.setattr(
        pipeline_module,
        "prepare_sentence_records",
        fake_prepare_sentence_records,
    )
    monkeypatch.setattr(
        pipeline_module,
        "train_model",
        fake_train_aspect,
    )
    monkeypatch.setattr(
        pipeline_module,
        "train_baseline",
        fake_train_sentiment,
    )

    train_df = pd.DataFrame(
        {
            "Sentence": ["screen is good"],
            "from": [0],
            "to": [6],
            "polarity": ["positive"],
        }
    )

    pipeline = ABSAPipeline()
    result = pipeline.fit(train_df)

    assert result is pipeline
    assert pipeline.aspect_model is fake_aspect_model
    assert pipeline.sentiment_model is fake_sentiment_model

    assert calls["prepare"] is train_df
    assert calls["aspect_train"] is fake_records
    assert calls["sentiment_train"] is train_df


def test_distilbert_fit_loads_extractor_without_training_crf(monkeypatch):
    import sys
    from types import ModuleType

    fake_aspect_model = object()
    fake_sentiment_model = object()
    calls = {}

    class FakeDistilBERTAspectExtractor:
        def __init__(self):
            calls["distilbert_initialized"] = True

    fake_module = ModuleType(
        "src.models.aspect_extraction_distilbert"
    )
    fake_module.DistilBERTAspectExtractor = (
        FakeDistilBERTAspectExtractor
    )

    monkeypatch.setitem(
        sys.modules,
        "src.models.aspect_extraction_distilbert",
        fake_module,
    )

    def unexpected_crf_call(*args, **kwargs):
        raise AssertionError(
            "CRF training must not run for the DistilBERT backend."
        )

    def fake_train_sentiment(df):
        calls["sentiment_train"] = df
        return fake_sentiment_model

    monkeypatch.setattr(
        pipeline_module,
        "prepare_sentence_records",
        unexpected_crf_call,
    )
    monkeypatch.setattr(
        pipeline_module,
        "train_model",
        unexpected_crf_call,
    )
    monkeypatch.setattr(
        pipeline_module,
        "train_baseline",
        fake_train_sentiment,
    )

    train_df = pd.DataFrame(
        {
            "Sentence": ["screen is good"],
            "from": [0],
            "to": [6],
            "polarity": ["positive"],
        }
    )

    pipeline = ABSAPipeline(aspect_backend="distilbert")
    result = pipeline.fit(train_df)

    assert result is pipeline
    assert isinstance(
        pipeline.aspect_model,
        FakeDistilBERTAspectExtractor,
    )
    assert calls["distilbert_initialized"] is True
    assert calls["sentiment_train"] is train_df
    assert pipeline.sentiment_model is fake_sentiment_model


def test_distilbert_fit_loads_explicit_checkpoint_path(monkeypatch):
    import sys
    from types import ModuleType

    checkpoint = "artifacts/distilbert/laptop"
    fake_sentiment_model = object()
    calls = {}

    class FakeDistilBERTAspectExtractor:
        def __init__(self, model_dir=None):
            calls["model_dir"] = model_dir

    fake_module = ModuleType(
        "src.models.aspect_extraction_distilbert"
    )
    fake_module.DistilBERTAspectExtractor = (
        FakeDistilBERTAspectExtractor
    )

    monkeypatch.setitem(
        sys.modules,
        "src.models.aspect_extraction_distilbert",
        fake_module,
    )
    monkeypatch.setattr(
        pipeline_module,
        "train_baseline",
        lambda df: fake_sentiment_model,
    )

    train_df = pd.DataFrame({
        "Sentence": ["screen is good"],
        "from": [0],
        "to": [6],
        "polarity": ["positive"],
    })

    pipeline = ABSAPipeline(
        aspect_backend="distilbert",
        aspect_model_path=checkpoint,
    )
    pipeline.fit(train_df)

    assert isinstance(
        pipeline.aspect_model,
        FakeDistilBERTAspectExtractor,
    )
    assert calls["model_dir"] == checkpoint
    assert pipeline.sentiment_model is fake_sentiment_model

def test_distilbert_prediction_uses_extractor_and_sentiment(monkeypatch):
    class FakeDistilBERTAspectExtractor:
        def __init__(self):
            self.received_sentence = None

        def predict_sentence(self, sentence):
            self.received_sentence = sentence
            return ["B-ASP", "O"]

    class FakeSentimentModel:
        def predict(self, features):
            return ["positive"]

    sentence = "screen works"

    aspect_model = FakeDistilBERTAspectExtractor()

    pipeline = ABSAPipeline(aspect_backend="distilbert")
    pipeline.aspect_model = aspect_model
    pipeline.sentiment_model = FakeSentimentModel()

    calls = {}

    monkeypatch.setattr(
        pipeline_module,
        "tokenize_with_offsets",
        lambda text: [
            {"token": "screen", "start": 0, "end": 6},
            {"token": "works", "start": 7, "end": 12},
        ],
    )

    def fake_prepare_features(aspect_df):
        calls["aspect_df"] = aspect_df
        return ["mock sentiment features"]

    monkeypatch.setattr(
        pipeline_module,
        "prepare_features",
        fake_prepare_features,
    )

    result = pipeline.predict(sentence)

    assert aspect_model.received_sentence == sentence

    assert calls["aspect_df"].to_dict("records") == [
        {
            "Sentence": sentence,
            "Aspect Term": "screen",
            "from": 0,
            "to": 6,
        }
    ]

    assert result == {
        "sentence": sentence,
        "aspects": [
            {
                "term": "screen",
                "from": 0,
                "to": 6,
                "sentiment": "positive",
            }
        ],
    }


def test_pipeline_rejects_unsupported_backend():
    with pytest.raises(ValueError, match="Unsupported aspect backend"):
        ABSAPipeline(aspect_backend="unknown")

def test_bilstm_backend_requires_checkpoint_path():
    with pytest.raises(ValueError, match="aspect_model_path is required"):
        ABSAPipeline(aspect_backend="bilstm")


def test_bilstm_fit_loads_checkpoint_without_training_crf(monkeypatch):
    import sys
    from types import ModuleType

    fake_aspect_model = object()
    fake_sentiment_model = object()
    calls = {}

    class FakeBiLSTMAspectExtractor:
        @classmethod
        def load(cls, path, device=None):
            calls["path"] = path
            calls["device"] = device
            return fake_aspect_model

    fake_module = ModuleType("src.models.bilstm_aspect_extraction")
    fake_module.BiLSTMAspectExtractor = FakeBiLSTMAspectExtractor

    monkeypatch.setitem(
        sys.modules,
        "src.models.bilstm_aspect_extraction",
        fake_module,
    )

    def unexpected_crf_call(*args, **kwargs):
        raise AssertionError("CRF must not run for the BiLSTM backend.")

    monkeypatch.setattr(
        pipeline_module,
        "prepare_sentence_records",
        unexpected_crf_call,
    )
    monkeypatch.setattr(
        pipeline_module,
        "train_model",
        unexpected_crf_call,
    )
    monkeypatch.setattr(
        pipeline_module,
        "train_baseline",
        lambda df: fake_sentiment_model,
    )

    train_df = pd.DataFrame(
        {
            "Sentence": ["screen is good"],
            "from": [0],
            "to": [6],
            "polarity": ["positive"],
        }
    )

    checkpoint = "artifacts/bilstm/laptop/bilstm_aspect_extractor.pt"
    pipeline = ABSAPipeline(
        aspect_backend="bilstm",
        aspect_model_path=checkpoint,
        device="cpu",
    )

    result = pipeline.fit(train_df)

    assert result is pipeline
    assert pipeline.aspect_model is fake_aspect_model
    assert pipeline.sentiment_model is fake_sentiment_model
    assert calls == {
        "path": checkpoint,
        "device": "cpu",
    }


def test_bilstm_prediction_uses_token_level_extractor(monkeypatch):
    class FakeBiLSTMAspectExtractor:
        def __init__(self):
            self.received_tokens = None

        def predict_sentence(self, tokens):
            self.received_tokens = tokens
            return ["B-ASP", "O"]

    class FakeSentimentModel:
        def predict(self, features):
            return ["positive"]

    sentence = "screen works"
    aspect_model = FakeBiLSTMAspectExtractor()

    pipeline = ABSAPipeline(
        aspect_backend="bilstm",
        aspect_model_path="fake-checkpoint.pt",
    )
    pipeline.aspect_model = aspect_model
    pipeline.sentiment_model = FakeSentimentModel()

    calls = {}

    monkeypatch.setattr(
        pipeline_module,
        "tokenize_with_offsets",
        lambda text: [
            {"token": "screen", "start": 0, "end": 6},
            {"token": "works", "start": 7, "end": 12},
        ],
    )

    def fake_prepare_features(aspect_df):
        calls["aspect_df"] = aspect_df
        return ["mock sentiment features"]

    monkeypatch.setattr(
        pipeline_module,
        "prepare_features",
        fake_prepare_features,
    )

    result = pipeline.predict(sentence)

    assert aspect_model.received_tokens == ["screen", "works"]

    assert calls["aspect_df"].to_dict("records") == [
        {
            "Sentence": sentence,
            "Aspect Term": "screen",
            "from": 0,
            "to": 6,
        }
    ]

    assert result == {
        "sentence": sentence,
        "aspects": [
            {
                "term": "screen",
                "from": 0,
                "to": 6,
                "sentiment": "positive",
            }
        ],
    }


def test_fit_loads_saved_sentiment_model_without_retraining(
    monkeypatch,
    tmp_path,
):
    fake_aspect_model = object()
    fake_sentiment_model = object()
    calls = {}

    def fake_prepare_sentence_records(df):
        return [{"sentence": "screen is good"}]

    def fake_train_aspect(records):
        return fake_aspect_model

    def fake_load_sentiment(path):
        calls["load_path"] = path
        return fake_sentiment_model

    def unexpected_sentiment_training(df):
        raise AssertionError(
            "Sentiment training must not run when a saved model is supplied."
        )

    monkeypatch.setattr(
        pipeline_module,
        "prepare_sentence_records",
        fake_prepare_sentence_records,
    )
    monkeypatch.setattr(
        pipeline_module,
        "train_model",
        fake_train_aspect,
    )
    monkeypatch.setattr(
        pipeline_module,
        "load_baseline",
        fake_load_sentiment,
    )
    monkeypatch.setattr(
        pipeline_module,
        "train_baseline",
        unexpected_sentiment_training,
    )

    checkpoint = tmp_path / "sentiment_model.joblib"

    train_df = pd.DataFrame(
        {
            "Sentence": ["screen is good"],
            "from": [0],
            "to": [6],
            "polarity": ["positive"],
        }
    )

    pipeline = ABSAPipeline(
        sentiment_model_path=checkpoint,
    )

    result = pipeline.fit(train_df)

    assert result is pipeline
    assert pipeline.aspect_model is fake_aspect_model
    assert pipeline.sentiment_model is fake_sentiment_model
    assert calls["load_path"] == checkpoint


def test_distilbert_fit_loads_saved_sentiment_model(
    monkeypatch,
    tmp_path,
):
    import sys
    from types import ModuleType

    fake_aspect_model = object()
    fake_sentiment_model = object()
    calls = {}

    class FakeDistilBERTAspectExtractor:
        def __init__(self, model_dir=None):
            calls["aspect_path"] = model_dir

    fake_module = ModuleType("src.models.aspect_extraction_distilbert")
    fake_module.DistilBERTAspectExtractor = FakeDistilBERTAspectExtractor

    monkeypatch.setitem(
        sys.modules,
        "src.models.aspect_extraction_distilbert",
        fake_module,
    )

    monkeypatch.setattr(
        pipeline_module,
        "load_baseline",
        lambda path: fake_sentiment_model,
    )

    def unexpected_training(*args, **kwargs):
        raise AssertionError("Training must not run for saved sentiment.")

    monkeypatch.setattr(
        pipeline_module,
        "train_baseline",
        unexpected_training,
    )

    train_df = pd.DataFrame(
        {
            "Sentence": ["screen is good"],
            "from": [0],
            "to": [6],
            "polarity": ["positive"],
        }
    )

    pipeline = ABSAPipeline(
        aspect_backend="distilbert",
        aspect_model_path="fake-distilbert",
        sentiment_model_path=tmp_path / "restaurant-sentiment.joblib",
    )

    pipeline.fit(train_df)

    assert isinstance(
        pipeline.aspect_model,
        FakeDistilBERTAspectExtractor,
    )
    assert pipeline.sentiment_model is fake_sentiment_model
    assert calls["aspect_path"] == "fake-distilbert"


def test_fit_without_sentiment_path_preserves_training_behavior(
    monkeypatch,
):
    fake_aspect_model = object()
    fake_sentiment_model = object()
    calls = {}

    monkeypatch.setattr(
        pipeline_module,
        "prepare_sentence_records",
        lambda df: ["records"],
    )
    monkeypatch.setattr(
        pipeline_module,
        "train_model",
        lambda records: fake_aspect_model,
    )

    def fake_train_sentiment(df):
        calls["train_df"] = df
        return fake_sentiment_model

    monkeypatch.setattr(
        pipeline_module,
        "train_baseline",
        fake_train_sentiment,
    )

    train_df = pd.DataFrame(
        {
            "Sentence": ["screen is good"],
            "from": [0],
            "to": [6],
            "polarity": ["positive"],
        }
    )

    pipeline = ABSAPipeline()
    pipeline.fit(train_df)

    assert pipeline.sentiment_model is fake_sentiment_model
    assert calls["train_df"] is train_df


def test_load_models_does_not_partially_assign_on_sentiment_failure(
    monkeypatch,
):
    aspect_model = object()

    monkeypatch.setattr(
        pipeline_module,
        "load_crf_model",
        lambda path: aspect_model,
    )

    def fail_sentiment_load(path):
        raise ValueError("Corrupt sentiment checkpoint")

    monkeypatch.setattr(
        pipeline_module,
        "load_baseline",
        fail_sentiment_load,
    )

    pipeline = ABSAPipeline(
        aspect_backend="crf",
        aspect_model_path="aspect.joblib",
        sentiment_model_path="sentiment.joblib",
    )

    with pytest.raises(ValueError, match="Corrupt sentiment checkpoint"):
        pipeline.load_models()

    assert pipeline.aspect_model is None
    assert pipeline.sentiment_model is None


def test_load_models_preserves_previous_models_on_reload_failure(
    monkeypatch,
):
    previous_aspect = object()
    previous_sentiment = object()

    pipeline = ABSAPipeline(
        aspect_backend="crf",
        aspect_model_path="aspect.joblib",
        sentiment_model_path="sentiment.joblib",
    )
    pipeline.aspect_model = previous_aspect
    pipeline.sentiment_model = previous_sentiment

    monkeypatch.setattr(
        pipeline_module,
        "load_crf_model",
        lambda path: object(),
    )

    def fail_sentiment_load(path):
        raise ValueError("Corrupt sentiment checkpoint")

    monkeypatch.setattr(
        pipeline_module,
        "load_baseline",
        fail_sentiment_load,
    )

    with pytest.raises(ValueError, match="Corrupt sentiment checkpoint"):
        pipeline.load_models()

    assert pipeline.aspect_model is previous_aspect
    assert pipeline.sentiment_model is previous_sentiment


@pytest.mark.parametrize(
    "loader",
    [
        pipeline_module.load_crf_model,
        pipeline_module.load_baseline,
    ],
)
def test_checkpoint_loaders_reject_corrupt_files(tmp_path, loader):
    corrupt_checkpoint = tmp_path / "corrupt_model.joblib"
    corrupt_checkpoint.write_text(
        "not a valid serialized model",
        encoding="utf-8",
    )

    with pytest.raises(Exception):
        loader(corrupt_checkpoint)
