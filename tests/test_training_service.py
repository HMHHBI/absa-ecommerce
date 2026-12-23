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


def test_result_recording_failure_marks_run_failed(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    events = []

    class FakeTrainer:
        DEFAULT_CONFIG = {}

        @staticmethod
        def train_domain(domain, output_dir, train_path=None, validation_path=None):
            return {"checkpoint": "model.joblib"}

    monkeypatch.setattr(
        service,
        "create_run",
        lambda **kwargs: (run_dir, "record-failure-id"),
    )
    monkeypatch.setattr(
        service,
        "record_domain_result",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("Result recording failed")
        ),
    )
    monkeypatch.setattr(
        service,
        "finish_run",
        lambda *args, **kwargs: events.append(kwargs["status"]),
    )
    monkeypatch.setattr(
        "src.models.train_crf_aspect.train_domain",
        FakeTrainer.train_domain,
    )
    monkeypatch.setattr(
        "src.models.train_crf_aspect.DEFAULT_CONFIG",
        FakeTrainer.DEFAULT_CONFIG,
    )

    with pytest.raises(RuntimeError, match="Result recording failed"):
        service.run_admin_training(
            task="aspect_extraction",
            domain="laptop",
            runs_dir=tmp_path / "runs",
            experiment_log=tmp_path / "events.jsonl",
            configs_dir=tmp_path / "configs",
        )

    assert events == ["failed"]


def test_completion_failure_marks_run_failed(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    events = []

    class FakeTrainer:
        DEFAULT_CONFIG = {}

        @staticmethod
        def train_domain(domain, output_dir, train_path=None, validation_path=None):
            return {"checkpoint": "model.joblib"}

    def fake_finish_run(*args, **kwargs):
        status = kwargs["status"]
        events.append(status)
        if status == "completed":
            raise RuntimeError("Completion recording failed")

    monkeypatch.setattr(
        service,
        "create_run",
        lambda **kwargs: (run_dir, "completion-failure-id"),
    )
    monkeypatch.setattr(
        service,
        "record_domain_result",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(service, "finish_run", fake_finish_run)
    monkeypatch.setattr(
        "src.models.train_crf_aspect.train_domain",
        FakeTrainer.train_domain,
    )
    monkeypatch.setattr(
        "src.models.train_crf_aspect.DEFAULT_CONFIG",
        FakeTrainer.DEFAULT_CONFIG,
    )

    with pytest.raises(RuntimeError, match="Completion recording failed"):
        service.run_admin_training(
            task="aspect_extraction",
            domain="laptop",
            runs_dir=tmp_path / "runs",
            experiment_log=tmp_path / "events.jsonl",
            configs_dir=tmp_path / "configs",
        )

    assert events == ["completed", "failed"]


def test_failure_to_mark_run_failed_preserves_original_error(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    class FakeTrainer:
        DEFAULT_CONFIG = {}

        @staticmethod
        def train_domain(domain, output_dir, train_path=None, validation_path=None):
            raise RuntimeError("Original training failure")

    def fake_finish_run(*args, **kwargs):
        raise OSError("Could not persist failed status")

    monkeypatch.setattr(
        service,
        "create_run",
        lambda **kwargs: (run_dir, "status-failure-id"),
    )
    monkeypatch.setattr(service, "finish_run", fake_finish_run)
    monkeypatch.setattr(
        "src.models.train_crf_aspect.train_domain",
        FakeTrainer.train_domain,
    )
    monkeypatch.setattr(
        "src.models.train_crf_aspect.DEFAULT_CONFIG",
        FakeTrainer.DEFAULT_CONFIG,
    )

    with pytest.raises(RuntimeError, match="Original training failure") as exc:
        service.run_admin_training(
            task="aspect_extraction",
            domain="laptop",
            runs_dir=tmp_path / "runs",
            experiment_log=tmp_path / "events.jsonl",
            configs_dir=tmp_path / "configs",
        )

    assert any(
        "Could not persist failed status" in note for note in exc.value.__notes__
    )


def test_admin_training_records_hashes_of_actual_datasets(tmp_path, monkeypatch):
    import hashlib

    train_path = tmp_path / "train.csv"
    validation_path = tmp_path / "validation.csv"

    train_path.write_text(
        "Sentence,Aspect Term\nGood food,food\n",
        encoding="utf-8",
    )
    validation_path.write_text(
        "Sentence,Aspect Term\nBad service,service\n",
        encoding="utf-8",
    )

    captured = {}
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    class FakeTrainer:
        DEFAULT_CONFIG = {"epochs": 10}

        @staticmethod
        def train_domain(
            domain,
            output_dir,
            train_path=None,
            validation_path=None,
        ):
            captured["trainer_paths"] = (train_path, validation_path)
            return {"validation": {"f1": 0.75}}

    def fake_create_run(**kwargs):
        captured["create_run"] = kwargs
        return run_dir, "provenance-test-run"

    monkeypatch.setattr(
        service,
        "get_dataset_pair",
        lambda domain: {
            "train": train_path,
            "validation": validation_path,
        },
    )
    monkeypatch.setattr(service, "create_run", fake_create_run)
    monkeypatch.setattr(
        service,
        "record_domain_result",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        service,
        "finish_run",
        lambda *args, **kwargs: None,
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

    datasets = captured["create_run"]["datasets"]

    assert datasets == {
        "train": train_path,
        "validation": validation_path,
    }

    assert captured["trainer_paths"] == (train_path, validation_path)

    assert hashlib.sha256(train_path.read_bytes()).hexdigest()
    assert hashlib.sha256(validation_path.read_bytes()).hexdigest()

    assert result["status"] == "completed"
