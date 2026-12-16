from pathlib import Path

import pytest

import src.experiments.model_management as management


def create_checkpoints(tmp_path):
    aspect_path = tmp_path / "crf_aspect.joblib"
    sentiment_path = tmp_path / "sentiment.joblib"

    aspect_path.write_bytes(b"test")
    sentiment_path.write_bytes(b"test")

    return aspect_path, sentiment_path


def test_verify_checkpoints_accepts_valid_crf_files(tmp_path):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)

    resolved_aspect, resolved_sentiment = management.verify_checkpoints(
        "crf",
        aspect_path,
        sentiment_path,
    )

    assert resolved_aspect == aspect_path.resolve()
    assert resolved_sentiment == sentiment_path.resolve()


def test_verify_checkpoints_rejects_unsupported_backend(tmp_path):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)

    with pytest.raises(ValueError, match="Unsupported aspect backend"):
        management.verify_checkpoints(
            "unknown",
            aspect_path,
            sentiment_path,
        )


def test_verify_checkpoints_rejects_missing_checkpoint(tmp_path):
    _, sentiment_path = create_checkpoints(tmp_path)

    with pytest.raises(FileNotFoundError):
        management.verify_checkpoints(
            "crf",
            tmp_path / "missing.joblib",
            sentiment_path,
        )


def test_verify_checkpoints_requires_distilbert_directory(tmp_path):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)

    with pytest.raises(ValueError, match="must be a directory"):
        management.verify_checkpoints(
            "distilbert",
            aspect_path,
            sentiment_path,
        )


def test_verify_checkpoints_requires_sentiment_file(tmp_path):
    aspect_path, _ = create_checkpoints(tmp_path)
    sentiment_path = tmp_path / "missing_sentiment.joblib"

    with pytest.raises(FileNotFoundError):
        management.verify_checkpoints(
            "crf",
            aspect_path,
            sentiment_path,
        )


def test_activate_models_updates_registry_after_loading(
    tmp_path,
    monkeypatch,
):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)
    registry_path = tmp_path / "registry.json"

    events = []

    class FakePipeline:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def load_models(self):
            events.append("loaded")
            return self

    def fake_set_domain_config(
        domain,
        *,
        aspect_backend,
        aspect_model_path,
        sentiment_model_path,
        path,
    ):
        events.append("registered")
        assert domain == "laptop"
        assert aspect_backend == "crf"
        assert Path(aspect_model_path) == aspect_path.resolve()
        assert Path(sentiment_model_path) == sentiment_path.resolve()
        assert path == registry_path

    monkeypatch.setattr(management, "ABSAPipeline", FakePipeline)
    monkeypatch.setattr(
        management,
        "set_domain_config",
        fake_set_domain_config,
    )

    pipeline = management.activate_models(
        domain="laptop",
        aspect_backend="crf",
        aspect_model_path=aspect_path,
        sentiment_model_path=sentiment_path,
        registry_path=registry_path,
    )

    assert isinstance(pipeline, FakePipeline)
    assert events == ["loaded", "registered"]


def test_activate_models_does_not_register_when_loading_fails(
    tmp_path,
    monkeypatch,
):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)
    registered = []

    class FakePipeline:
        def __init__(self, **kwargs):
            pass

        def load_models(self):
            raise RuntimeError("Checkpoint loading failed")

    monkeypatch.setattr(management, "ABSAPipeline", FakePipeline)
    monkeypatch.setattr(
        management,
        "set_domain_config",
        lambda **kwargs: registered.append(kwargs),
    )

    with pytest.raises(RuntimeError, match="Checkpoint loading failed"):
        management.activate_models(
            domain="laptop",
            aspect_backend="crf",
            aspect_model_path=aspect_path,
            sentiment_model_path=sentiment_path,
            registry_path=tmp_path / "registry.json",
        )

    assert registered == []


def test_activate_models_rejects_invalid_domain(tmp_path):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)

    with pytest.raises(ValueError, match="Unsupported domain"):
        management.activate_models(
            domain="mobile",
            aspect_backend="crf",
            aspect_model_path=aspect_path,
            sentiment_model_path=sentiment_path,
            registry_path=tmp_path / "registry.json",
        )
