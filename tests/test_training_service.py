import pytest

import src.experiments.training_service as service


def test_rejects_unsupported_domain():
    with pytest.raises(ValueError, match="Unsupported domain"):
        service.run_admin_training("aspect_extraction", "mobile")


def test_rejects_unsupported_task():
    with pytest.raises(ValueError, match="Unsupported training task"):
        service.run_admin_training("bilstm_training", "laptop")


def test_successful_training_records_and_finishes_run(tmp_path, monkeypatch):
    events = []
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    metadata = {
        "checkpoint": str(run_dir / "model.joblib"),
        "validation": {"f1": 0.75},
    }

    class FakeTrainer:
        DEFAULT_CONFIG = {"epochs": 10}

        @staticmethod
        def train_domain(domain, output_dir, train_path=None, validation_path=None):
            events.append(("train", domain, output_dir))
            return metadata

    monkeypatch.setattr(
        service,
        "create_run",
        lambda **kwargs: (run_dir, "test-run-id"),
    )
    monkeypatch.setattr(
        service,
        "record_domain_result",
        lambda *args, **kwargs: events.append(("record", kwargs["domain"])),
    )
    monkeypatch.setattr(
        service,
        "finish_run",
        lambda *args, **kwargs: events.append(("finish", kwargs["status"])),
    )
    monkeypatch.setattr(
        "src.models.train_crf_aspect.train_domain",
        FakeTrainer.train_domain,
    )
    monkeypatch.setattr(
        "src.models.train_crf_aspect.DEFAULT_CONFIG",
        FakeTrainer.DEFAULT_CONFIG,
    )

    result = service.run_admin_training(
        task="aspect_extraction",
        domain="laptop",
        runs_dir=tmp_path / "runs",
        experiment_log=tmp_path / "events.jsonl",
        configs_dir=tmp_path / "configs",
    )

    assert result["run_id"] == "test-run-id"
    assert result["status"] == "completed"
    assert result["metadata"] == metadata
    assert events[0][0] == "train"
    assert events[1] == ("record", "laptop")
    assert events[2] == ("finish", "completed")


def test_failed_training_marks_run_failed(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    events = []

    class FakeTrainer:
        DEFAULT_CONFIG = {}

        @staticmethod
        def train_domain(domain, output_dir, train_path=None, validation_path=None):
            raise RuntimeError("Training failed")

    monkeypatch.setattr(
        service,
        "create_run",
        lambda **kwargs: (run_dir, "failed-run-id"),
    )
    monkeypatch.setattr(
        service,
        "finish_run",
        lambda *args, **kwargs: events.append(kwargs["status"]),
    )
    monkeypatch.setattr(
        "src.models.train_sentiment.train_domain",
        FakeTrainer.train_domain,
    )
    monkeypatch.setattr(
        "src.models.train_sentiment.DEFAULT_CONFIG",
        FakeTrainer.DEFAULT_CONFIG,
    )

    with pytest.raises(RuntimeError, match="Training failed"):
        service.run_admin_training(
            task="sentiment_classification",
            domain="restaurant",
            runs_dir=tmp_path / "runs",
            experiment_log=tmp_path / "events.jsonl",
            configs_dir=tmp_path / "configs",
        )

    assert events == ["failed"]
