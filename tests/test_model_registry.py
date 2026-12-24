import json

import pytest

from src.experiments.model_registry import (
    DOMAINS,
    get_domain_config,
    load_registry,
    save_registry,
    set_domain_config,
)


def test_load_missing_registry_returns_defaults_without_creating_file(tmp_path):
    path = tmp_path / "active_models.json"

    registry = load_registry(path)

    assert registry["version"] == 1
    assert set(registry["domains"]) == DOMAINS

    for config in registry["domains"].values():
        assert config == {
            "aspect_backend": None,
            "aspect_model_path": None,
            "sentiment_backend": "sentiment_v0",
            "sentiment_model_path": None,
        }

    assert not path.exists()


def test_save_and_load_registry_round_trip(tmp_path):
    path = tmp_path / "active_models.json"
    registry = load_registry(path)

    registry["domains"]["laptop"] = {
        "aspect_backend": "distilbert",
        "aspect_model_path": "artifacts/laptop/best_model",
        "sentiment_model_path": "artifacts/laptop/sentiment_model.joblib",
    }

    save_registry(registry, path)

    loaded = load_registry(path)

    assert loaded["domains"]["laptop"]["sentiment_backend"] == "sentiment_v0"
    assert loaded["domains"]["laptop"]["aspect_backend"] == "distilbert"
    assert loaded["domains"]["laptop"]["aspect_model_path"] == "artifacts/laptop/best_model"
    assert loaded["domains"]["laptop"]["sentiment_model_path"] == "artifacts/laptop/sentiment_model.joblib"
    assert loaded["domains"]["restaurant"] == registry["domains"]["restaurant"]
    assert get_domain_config("laptop", path) == loaded["domains"]["laptop"]


def test_crf_configuration_requires_aspect_checkpoint(tmp_path):
    path = tmp_path / "active_models.json"
    registry = load_registry(path)

    registry["domains"]["laptop"] = {
        "aspect_backend": "crf",
        "aspect_model_path": None,
        "sentiment_model_path": "artifacts/laptop/sentiment_model.joblib",
    }

    with pytest.raises(ValueError, match="aspect checkpoint"):
        save_registry(registry, path)


def test_neural_backend_requires_aspect_checkpoint(tmp_path):
    path = tmp_path / "active_models.json"
    registry = load_registry(path)

    registry["domains"]["laptop"] = {
        "aspect_backend": "bilstm",
        "aspect_model_path": None,
        "sentiment_model_path": "artifacts/laptop/sentiment_model.joblib",
    }

    with pytest.raises(ValueError, match="aspect checkpoint"):
        save_registry(registry, path)


def test_registry_requires_sentiment_checkpoint(tmp_path):
    path = tmp_path / "active_models.json"
    registry = load_registry(path)

    registry["domains"]["laptop"] = {
        "aspect_backend": "crf",
        "aspect_model_path": "artifacts/laptop/crf_model.joblib",
        "sentiment_model_path": None,
    }

    with pytest.raises(ValueError, match="sentiment checkpoint"):
        save_registry(registry, path)


def test_registry_rejects_unsupported_backend(tmp_path):
    path = tmp_path / "active_models.json"
    registry = load_registry(path)

    registry["domains"]["laptop"] = {
        "aspect_backend": "unknown",
        "aspect_model_path": None,
        "sentiment_model_path": "sentiment.joblib",
    }

    with pytest.raises(ValueError, match="Unsupported aspect backend"):
        save_registry(registry, path)


def test_set_domain_config_persists_active_models(tmp_path):
    path = tmp_path / "active_models.json"

    result = set_domain_config(
        "restaurant",
        aspect_backend="bilstm",
        aspect_model_path="artifacts/restaurant/bilstm.pt",
        sentiment_model_path="artifacts/restaurant/sentiment.joblib",
        path=path,
    )

    assert result["aspect_backend"] == "bilstm"
    assert result["aspect_model_path"] == "artifacts/restaurant/bilstm.pt"
    assert result["sentiment_model_path"] == (
        "artifacts/restaurant/sentiment.joblib"
    )
    assert get_domain_config("restaurant", path) == result


def test_set_domain_config_does_not_convert_missing_path_to_string_none(tmp_path):
    path = tmp_path / "active_models.json"

    with pytest.raises(ValueError, match="sentiment checkpoint"):
        set_domain_config(
            "laptop",
            aspect_backend="crf",
            aspect_model_path="artifacts/laptop/crf_model.joblib",
            sentiment_model_path=None,
            path=path,
        )

    assert not path.exists()


def test_registry_rejects_unknown_domain(tmp_path):
    with pytest.raises(ValueError, match="Unsupported domain"):
        get_domain_config("mobile", tmp_path / "active_models.json")


def test_registry_rejects_unsupported_version(tmp_path):
    path = tmp_path / "active_models.json"
    path.write_text(
        json.dumps({"version": 2, "domains": {}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported model registry version"):
        load_registry(path)


def test_save_registry_preserves_existing_file_when_replace_fails(
    tmp_path,
    monkeypatch,
):
    import src.experiments.model_registry as model_registry

    path = tmp_path / "active_models.json"

    original = load_registry(path)
    save_registry(original, path)

    original_content = path.read_text(encoding="utf-8")

    updated = load_registry(path)
    updated["domains"]["laptop"] = {
        "aspect_backend": "crf",
        "aspect_model_path": "new/laptop/crf.joblib",
        "sentiment_model_path": "new/laptop/sentiment.joblib",
    }

    def fail_replace(source, destination):
        raise OSError("Simulated registry replacement failure")

    monkeypatch.setattr(model_registry.os, "replace", fail_replace)

    with pytest.raises(OSError, match="Simulated registry replacement failure"):
        save_registry(updated, path)

    assert path.read_text(encoding="utf-8") == original_content
    assert load_registry(path) == original
    assert not path.with_suffix(".tmp").exists()
