from pathlib import Path

import pytest

import src.pipeline.model_loader as model_loader


def create_checkpoint_files(tmp_path, aspect_type="file"):
    aspect_path = tmp_path / "aspect_model"

    if aspect_type == "directory":
        aspect_path.mkdir()
    else:
        aspect_path.write_text("test checkpoint", encoding="utf-8")

    sentiment_path = tmp_path / "sentiment_model.joblib"
    sentiment_path.write_text("test checkpoint", encoding="utf-8")

    return aspect_path, sentiment_path


def mock_registry(monkeypatch, config):
    monkeypatch.setattr(
        model_loader,
        "get_domain_config",
        lambda domain, registry_path: config,
    )


def test_resolve_checkpoint_path_returns_absolute_path(tmp_path):
    checkpoint = tmp_path / "model.joblib"
    checkpoint.write_text("test", encoding="utf-8")

    result = model_loader.resolve_checkpoint_path(
        str(checkpoint),
        "aspect_model_path",
    )

    assert result == checkpoint.resolve()


def test_resolve_checkpoint_path_rejects_missing_path():
    with pytest.raises(ValueError, match="aspect_model_path"):
        model_loader.resolve_checkpoint_path(
            None,
            "aspect_model_path",
        )


def test_resolve_checkpoint_path_rejects_nonexistent_file(tmp_path):
    missing_path = tmp_path / "missing.joblib"

    with pytest.raises(FileNotFoundError):
        model_loader.resolve_checkpoint_path(
            str(missing_path),
            "aspect_model_path",
        )


def test_load_active_pipeline_loads_registered_models(
    tmp_path,
    monkeypatch,
):
    aspect_path, sentiment_path = create_checkpoint_files(tmp_path)

    config = {
        "aspect_backend": "crf",
        "aspect_model_path": str(aspect_path),
        "sentiment_model_path": str(sentiment_path),
    }

    mock_registry(monkeypatch, config)

    class FakePipeline:
        SUPPORTED_BACKENDS = {"crf", "bilstm", "distilbert"}
        SUPPORTED_SENTIMENT_BACKENDS = {"sentiment_v0", "sentiment_v1"}
        
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.loaded = False

        def load_models(self):
            self.loaded = True
            return self

    monkeypatch.setattr(model_loader, "ABSAPipeline", FakePipeline)

    result = model_loader.load_active_pipeline(
        "laptop",
        registry_path=tmp_path / "registry.json",
        device="cpu",
    )

    assert result.loaded is True
    assert result.kwargs["aspect_backend"] == "crf"
    assert result.kwargs["aspect_model_path"] == str(aspect_path.resolve())
    assert result.kwargs["sentiment_model_path"] == str(sentiment_path.resolve())
    assert result.kwargs["device"] == "cpu"


def test_load_active_pipeline_rejects_unsupported_domain():
    with pytest.raises(ValueError, match="Unsupported domain"):
        model_loader.load_active_pipeline("mobile")


def test_load_active_pipeline_rejects_missing_active_backend(
    tmp_path,
    monkeypatch,
):
    mock_registry(
        monkeypatch,
        {
            "aspect_backend": None,
            "aspect_model_path": None,
            "sentiment_model_path": None,
        },
    )

    with pytest.raises(ValueError, match="No supported aspect model"):
        model_loader.load_active_pipeline(
            "laptop",
            registry_path=tmp_path / "registry.json",
        )


def test_load_active_pipeline_requires_distilbert_directory(
    tmp_path,
    monkeypatch,
):
    aspect_path, sentiment_path = create_checkpoint_files(tmp_path)

    mock_registry(
        monkeypatch,
        {
            "aspect_backend": "distilbert",
            "aspect_model_path": str(aspect_path),
            "sentiment_model_path": str(sentiment_path),
        },
    )

    with pytest.raises(ValueError, match="DistilBERT checkpoint must be a directory"):
        model_loader.load_active_pipeline(
            "laptop",
            registry_path=tmp_path / "registry.json",
        )


def test_load_active_pipeline_requires_crf_file(
    tmp_path,
    monkeypatch,
):
    aspect_path = tmp_path / "crf_model"
    aspect_path.mkdir()

    sentiment_path = tmp_path / "sentiment_model.joblib"
    sentiment_path.write_text("test", encoding="utf-8")

    mock_registry(
        monkeypatch,
        {
            "aspect_backend": "crf",
            "aspect_model_path": str(aspect_path),
            "sentiment_model_path": str(sentiment_path),
        },
    )

    with pytest.raises(ValueError, match="CRF checkpoint must be a file"):
        model_loader.load_active_pipeline(
            "laptop",
            registry_path=tmp_path / "registry.json",
        )


def test_load_active_pipeline_requires_sentiment_file(
    tmp_path,
    monkeypatch,
):
    aspect_path, _ = create_checkpoint_files(tmp_path)

    sentiment_path = tmp_path / "missing_sentiment.joblib"

    mock_registry(
        monkeypatch,
        {
            "aspect_backend": "crf",
            "aspect_model_path": str(aspect_path),
            "sentiment_model_path": str(sentiment_path),
        },
    )

    with pytest.raises(FileNotFoundError):
        model_loader.load_active_pipeline(
            "laptop",
            registry_path=tmp_path / "registry.json",
        )
