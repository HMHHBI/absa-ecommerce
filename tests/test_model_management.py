import json
from pathlib import Path

import pytest

import src.experiments.model_management as management


def create_run_checkpoint(
    tmp_path,
    *,
    run_id,
    domain,
    model_family,
    task,
    checkpoint_name,
    is_directory=False,
):
    run_directory = tmp_path / run_id
    checkpoint_path = run_directory / "models" / domain / checkpoint_name

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if is_directory:
        checkpoint_path.mkdir()
        (checkpoint_path / "config.json").write_text(
            "{}",
            encoding="utf-8",
        )
    else:
        checkpoint_path.write_bytes(b"test")

    metadata = {
        "status": "completed",
        "model_family": model_family,
        "task": task,
        "domains": [domain],
        "results": {
            domain: {
                "domain": domain,
                "checkpoint": str(checkpoint_path.resolve()),
            }
        },
    }

    (run_directory / "run.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    return checkpoint_path


def create_checkpoints(tmp_path, domain="laptop", backend="crf"):
    aspect_names = {
        "crf": "crf_aspect_model.joblib",
        "bilstm": "bilstm_aspect_extractor.pt",
        "distilbert": "best_model",
    }

    aspect_path = create_run_checkpoint(
        tmp_path,
        run_id="aspect_run",
        domain=domain,
        model_family=backend,
        task="aspect_extraction",
        checkpoint_name=aspect_names[backend],
        is_directory=(backend == "distilbert"),
    )

    sentiment_path = create_run_checkpoint(
        tmp_path,
        run_id="sentiment_run",
        domain=domain,
        model_family="sentiment_v0",
        task="sentiment_classification",
        checkpoint_name="sentiment_model.joblib",
    )

    return aspect_path, sentiment_path


def test_verify_checkpoints_accepts_valid_crf_files(tmp_path):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)

    resolved_aspect, resolved_sentiment = management.verify_checkpoints(
        "crf",
        aspect_path,
        sentiment_path,
        domain="laptop",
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
            domain="laptop",
        )


def test_verify_checkpoints_rejects_missing_checkpoint(tmp_path):
    _, sentiment_path = create_checkpoints(tmp_path)

    with pytest.raises(FileNotFoundError):
        management.verify_checkpoints(
            "crf",
            tmp_path / "missing.joblib",
            sentiment_path,
            domain="laptop",
        )


def test_verify_checkpoints_requires_distilbert_directory(tmp_path):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)

    with pytest.raises(ValueError, match="must be a directory"):
        management.verify_checkpoints(
            "distilbert",
            aspect_path,
            sentiment_path,
            domain="laptop",
        )


def test_verify_checkpoints_requires_sentiment_file(tmp_path):
    aspect_path, _ = create_checkpoints(tmp_path)
    sentiment_path = tmp_path / "missing_sentiment.joblib"

    with pytest.raises(FileNotFoundError):
        management.verify_checkpoints(
            "crf",
            aspect_path,
            sentiment_path,
            domain="laptop",
        )


def test_activate_models_updates_registry_after_loading(
    tmp_path,
    monkeypatch,
):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)
    registry_path = tmp_path / "registry.json"

    events = []

    class FakeSentiment:
        def predict(self, features):
            assert list(features.columns) == [
                "Sentence",
                "Aspect Term",
                "from",
                "to",
            ]
            assert features.iloc[0]["Aspect Term"] == "battery life"
            events.append("sentiment_predicted")
            return ["positive"]

    class FakePipeline:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.sentiment_model = None

        def load_models(self):
            events.append("loaded")
            self.sentiment_model = FakeSentiment()
            return self

        def predict(self, sentence):
            events.append("pipeline_smoke_tested")
            return {"sentence": sentence, "aspects": []}

    def fake_set_domain_config(
        domain,
        *,
        aspect_backend,
        aspect_model_path,
        sentiment_model_path,
        sentiment_backend="sentiment_v0",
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
        "get_sentiment_adapter",
        lambda backend: {"prepare_features": lambda frame: frame},
    )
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
    assert events == [
        "loaded",
        "pipeline_smoke_tested",
        "sentiment_predicted",
        "registered",
    ]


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


def test_verify_checkpoints_rejects_wrong_aspect_domain(tmp_path):
    aspect_path, sentiment_path = create_checkpoints(
        tmp_path,
        domain="restaurant",
    )

    with pytest.raises(ValueError, match="selected domain"):
        management.verify_checkpoints(
            "crf",
            aspect_path,
            sentiment_path,
            domain="laptop",
        )


def test_verify_checkpoints_rejects_wrong_sentiment_domain(tmp_path):
    aspect_path = create_run_checkpoint(
        tmp_path,
        run_id="aspect_run",
        domain="laptop",
        model_family="crf",
        task="aspect_extraction",
        checkpoint_name="crf_aspect_model.joblib",
    )

    sentiment_path = create_run_checkpoint(
        tmp_path,
        run_id="sentiment_run",
        domain="restaurant",
        model_family="sentiment_v0",
        task="sentiment_classification",
        checkpoint_name="sentiment_model.joblib",
    )

    with pytest.raises(ValueError, match="selected domain"):
        management.verify_checkpoints(
            "crf",
            aspect_path,
            sentiment_path,
            domain="laptop",
        )


def test_verify_checkpoints_rejects_wrong_aspect_model_family(tmp_path):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)

    metadata_path = aspect_path.parents[2] / "run.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["model_family"] = "bilstm"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="model family mismatch"):
        management.verify_checkpoints(
            "crf",
            aspect_path,
            sentiment_path,
            domain="laptop",
        )


def test_verify_checkpoints_rejects_missing_provenance(tmp_path):
    aspect_path = tmp_path / "crf_aspect_model.joblib"
    sentiment_path = tmp_path / "sentiment_model.joblib"

    aspect_path.write_bytes(b"test")
    sentiment_path.write_bytes(b"test")

    with pytest.raises(ValueError, match="no associated run.json"):
        management.verify_checkpoints(
            "crf",
            aspect_path,
            sentiment_path,
            domain="laptop",
        )


def test_verify_checkpoints_rejects_checkpoint_path_mismatch(tmp_path):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)

    metadata_path = aspect_path.parents[2] / "run.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["results"]["laptop"]["checkpoint"] = str(
        tmp_path / "another_checkpoint.joblib"
    )
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match"):
        management.verify_checkpoints(
            "crf",
            aspect_path,
            sentiment_path,
            domain="laptop",
        )


def test_verify_checkpoints_rejects_wrong_aspect_task(tmp_path):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)

    metadata_path = aspect_path.parents[2] / "run.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["task"] = "sentiment_classification"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="task mismatch"):
        management.verify_checkpoints(
            "crf",
            aspect_path,
            sentiment_path,
            domain="laptop",
        )


def test_verify_checkpoints_rejects_incomplete_training_run(tmp_path):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)

    metadata_path = aspect_path.parents[2] / "run.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["status"] = "running"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="completed training run"):
        management.verify_checkpoints(
            "crf",
            aspect_path,
            sentiment_path,
            domain="laptop",
        )


def test_activate_models_preserves_both_domains_when_loading_fails(
    tmp_path,
    monkeypatch,
):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)
    registry_path = tmp_path / "active_models.json"

    from src.experiments.model_registry import (
        get_domain_config,
        set_domain_config,
    )

    # Establish existing configurations for both domains.
    set_domain_config(
        "laptop",
        aspect_backend="crf",
        aspect_model_path="old/laptop/crf.joblib",
        sentiment_model_path="old/laptop/sentiment.joblib",
        path=registry_path,
    )
    set_domain_config(
        "restaurant",
        aspect_backend="bilstm",
        aspect_model_path="old/restaurant/bilstm.pt",
        sentiment_model_path="old/restaurant/sentiment.joblib",
        path=registry_path,
    )

    before_laptop = get_domain_config("laptop", registry_path)
    before_restaurant = get_domain_config("restaurant", registry_path)

    class FakePipeline:
        def __init__(self, **kwargs):
            pass

        def load_models(self):
            raise RuntimeError("Simulated model-loading failure")

    monkeypatch.setattr(management, "ABSAPipeline", FakePipeline)

    with pytest.raises(RuntimeError, match="Simulated model-loading failure"):
        management.activate_models(
            domain="laptop",
            aspect_backend="crf",
            aspect_model_path=aspect_path,
            sentiment_model_path=sentiment_path,
            registry_path=registry_path,
        )

    assert get_domain_config("laptop", registry_path) == before_laptop
    assert get_domain_config("restaurant", registry_path) == before_restaurant


def test_activate_models_updates_only_selected_domain(
    tmp_path,
    monkeypatch,
):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)
    registry_path = tmp_path / "active_models.json"

    from src.experiments.model_registry import (
        get_domain_config,
        set_domain_config,
    )

    set_domain_config(
        "restaurant",
        aspect_backend="bilstm",
        aspect_model_path="old/restaurant/bilstm.pt",
        sentiment_model_path="old/restaurant/sentiment.joblib",
        path=registry_path,
    )

    before_restaurant = get_domain_config("restaurant", registry_path)

    class FakeSentiment:
        def predict(self, features):
            assert list(features.columns) == [
                "Sentence",
                "Aspect Term",
                "from",
                "to",
            ]
            return ["positive"]

    class FakePipeline:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.sentiment_model = None

        def load_models(self):
            self.sentiment_model = FakeSentiment()
            return self

        def predict(self, sentence):
            return {"sentence": sentence, "aspects": []}

    monkeypatch.setattr(management, "ABSAPipeline", FakePipeline)
    monkeypatch.setattr(
        management,
        "get_sentiment_adapter",
        lambda backend: {"prepare_features": lambda frame: frame},
    )

    management.activate_models(
        domain="laptop",
        aspect_backend="crf",
        aspect_model_path=aspect_path,
        sentiment_model_path=sentiment_path,
        registry_path=registry_path,
    )

    laptop_config = get_domain_config("laptop", registry_path)
    restaurant_config = get_domain_config("restaurant", registry_path)

    assert laptop_config["aspect_backend"] == "crf"
    assert laptop_config["aspect_model_path"] == str(aspect_path.resolve())
    assert laptop_config["sentiment_model_path"] == str(sentiment_path.resolve())

    assert restaurant_config == before_restaurant


def test_activate_models_preserves_registry_when_checkpoint_validation_fails(
    tmp_path,
):
    from src.experiments.model_registry import (
        load_registry,
        set_domain_config,
    )

    registry_path = tmp_path / "active_models.json"

    set_domain_config(
        "laptop",
        aspect_backend="crf",
        aspect_model_path="old/laptop/crf.joblib",
        sentiment_model_path="old/laptop/sentiment.joblib",
        path=registry_path,
    )

    before = load_registry(registry_path)

    with pytest.raises(FileNotFoundError):
        management.activate_models(
            domain="laptop",
            aspect_backend="crf",
            aspect_model_path=tmp_path / "missing_aspect.joblib",
            sentiment_model_path=tmp_path / "missing_sentiment.joblib",
            registry_path=registry_path,
        )

    assert load_registry(registry_path) == before


def test_activate_models_does_not_register_when_sentiment_inference_fails(
    tmp_path,
    monkeypatch,
):
    aspect_path, sentiment_path = create_checkpoints(tmp_path)
    registered = []

    class FakeSentiment:
        def predict(self, features):
            raise RuntimeError("Sentiment inference failed")

    class FakePipeline:
        def __init__(self, **kwargs):
            self.sentiment_model = None

        def load_models(self):
            self.sentiment_model = FakeSentiment()
            return self

        def predict(self, sentence):
            return {"sentence": sentence, "aspects": []}

    monkeypatch.setattr(management, "ABSAPipeline", FakePipeline)
    monkeypatch.setattr(
        management,
        "get_sentiment_adapter",
        lambda backend: {"prepare_features": lambda frame: frame},
    )
    monkeypatch.setattr(
        management,
        "set_domain_config",
        lambda **kwargs: registered.append(kwargs),
    )

    with pytest.raises(RuntimeError, match="Sentiment inference failed"):
        management.activate_models(
            domain="laptop",
            aspect_backend="crf",
            aspect_model_path=aspect_path,
            sentiment_model_path=sentiment_path,
            registry_path=tmp_path / "registry.json",
        )

    assert registered == []
