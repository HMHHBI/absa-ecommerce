import pytest


@pytest.fixture(autouse=True)
def _isolate_default_configs_dir(monkeypatch, tmp_path):
    """Redirect create_run() default configs_dir to tmp_path during tests."""
    import sys
    mod = sys.modules[__name__]
    orig = mod.create_run

    def _wrapped(*args, **kwargs):
        kwargs.setdefault("configs_dir", tmp_path / "configs" / "training")
        return orig(*args, **kwargs)

    monkeypatch.setattr(mod, "create_run", _wrapped)

import json

import pytest

from src.experiments.run_manager import (
    create_run,
    finish_run,
    record_domain_result,
)


def test_create_run_writes_unique_run_and_config(tmp_path):
    runs_dir = tmp_path / "runs"
    log_path = tmp_path / "experiments.jsonl"
    config = {"epochs": 3, "seed": 42}

    run_dir, run_id = create_run(
        model_family="bilstm",
        task="aspect_extraction",
        config=config,
        domains=["laptop"],
        runs_dir=runs_dir,
        experiment_log=log_path,
    )

    assert run_dir.is_dir()
    assert run_id
    assert json.loads((run_dir / "config.json").read_text()) == config

    run = json.loads((run_dir / "run.json").read_text())
    assert run["run_id"] == run_id
    assert run["status"] == "running"
    assert run["domains"] == ["laptop"]
    assert run["results"] == {}

    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(events) == 1
    assert events[0]["event"] == "run_started"


def test_separate_runs_never_share_output_directory(tmp_path):
    kwargs = {
        "model_family": "bilstm",
        "task": "aspect_extraction",
        "config": {"seed": 42},
        "domains": ["laptop"],
        "runs_dir": tmp_path / "runs",
        "experiment_log": tmp_path / "experiments.jsonl",
    }

    first_dir, first_id = create_run(**kwargs)
    second_dir, second_id = create_run(**kwargs)

    assert first_id != second_id
    assert first_dir != second_dir
    assert first_dir.is_dir()
    assert second_dir.is_dir()


def test_record_domain_result_and_finish_run(tmp_path):
    log_path = tmp_path / "experiments.jsonl"
    run_dir, run_id = create_run(
        model_family="distilbert",
        task="aspect_extraction",
        config={"epochs": 2},
        domains=["restaurant"],
        runs_dir=tmp_path / "runs",
        experiment_log=log_path,
    )

    metadata = {"validation": {"f1": 0.75}}
    record_domain_result(
        run_dir,
        domain="restaurant",
        metadata=metadata,
        experiment_log=log_path,
    )
    finish_run(run_dir, experiment_log=log_path)

    run = json.loads((run_dir / "run.json").read_text())
    assert run["run_id"] == run_id
    assert run["results"]["restaurant"] == metadata
    assert run["status"] == "completed"
    assert run["completed_at"] is not None

    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert [event["event"] for event in events] == [
        "run_started",
        "domain_completed",
        "run_finished",
    ]


def test_rejects_unregistered_domain(tmp_path):
    run_dir, _ = create_run(
        model_family="bilstm",
        task="aspect_extraction",
        config={},
        domains=["laptop"],
        runs_dir=tmp_path / "runs",
        experiment_log=tmp_path / "experiments.jsonl",
    )

    with pytest.raises(ValueError, match="not registered"):
        record_domain_result(
            run_dir,
            domain="restaurant",
            metadata={},
            experiment_log=tmp_path / "experiments.jsonl",
        )


def test_rejects_invalid_run_inputs(tmp_path):
    with pytest.raises(ValueError, match="model_family"):
        create_run(
            model_family="",
            task="aspect_extraction",
            config={},
            domains=["laptop"],
            runs_dir=tmp_path / "runs",
            experiment_log=tmp_path / "experiments.jsonl",
        )

def test_config_snapshot_is_saved_in_training_configs(tmp_path):
    configs_dir = tmp_path / "configs" / "training"
    config = {"epochs": 5, "learning_rate": 0.001}

    run_dir, run_id = create_run(
        model_family="bilstm",
        task="aspect_extraction",
        config=config,
        domains=["laptop"],
        runs_dir=tmp_path / "runs",
        experiment_log=tmp_path / "experiments.jsonl",
        configs_dir=configs_dir,
    )

    snapshot = configs_dir / f"{run_id}.json"
    assert snapshot.is_file()
    assert json.loads(snapshot.read_text()) == config

    run = json.loads((run_dir / "run.json").read_text())
    assert run["config_snapshot"] == str(snapshot)


def test_failed_run_is_recorded(tmp_path):
    log_path = tmp_path / "experiments.jsonl"
    run_dir, run_id = create_run(
        model_family="distilbert",
        task="aspect_extraction",
        config={"epochs": 2},
        domains=["laptop"],
        runs_dir=tmp_path / "runs",
        experiment_log=log_path,
    )

    finish_run(
        run_dir,
        status="failed",
        experiment_log=log_path,
    )

    run = json.loads((run_dir / "run.json").read_text())
    assert run["run_id"] == run_id
    assert run["status"] == "failed"
    assert run["completed_at"] is not None

    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert events[-1]["event"] == "run_finished"
    assert events[-1]["status"] == "failed"


def test_create_run_records_dataset_hashes_and_provenance(tmp_path):
    import hashlib
    import json

    from src.experiments.run_manager import create_run

    train_path = tmp_path / "train.csv"
    validation_path = tmp_path / "validation.csv"

    train_path.write_text("Sentence,Aspect Term\nGood food,food\n", encoding="utf-8")
    validation_path.write_text(
        "Sentence,Aspect Term\nBad service,service\n",
        encoding="utf-8",
    )

    run_dir, _ = create_run(
        model_family="test",
        task="provenance",
        config={"seed": 42},
        domains=["laptop"],
        runs_dir=tmp_path / "runs",
        configs_dir=tmp_path / "configs",
        experiment_log=tmp_path / "experiment_log.jsonl",
        datasets={
            "train": train_path,
            "validation": validation_path,
        },
    )

    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    provenance = record["provenance"]

    assert provenance["datasets"]["train"]["status"] == "available"
    assert provenance["datasets"]["validation"]["status"] == "available"

    assert (
        provenance["datasets"]["train"]["sha256"]
        == hashlib.sha256(train_path.read_bytes()).hexdigest()
    )

    assert (
        provenance["datasets"]["validation"]["sha256"]
        == hashlib.sha256(validation_path.read_bytes()).hexdigest()
    )

    assert len(provenance["config_sha256"]) == 64
    assert provenance["environment"]["python"]
    assert "packages" in provenance["environment"]
    assert provenance["source"]["status"] in {"available", "unavailable"}


def test_create_run_without_datasets_remains_supported(tmp_path):
    import json

    from src.experiments.run_manager import create_run

    run_dir, _ = create_run(
        model_family="test",
        task="backward_compatibility",
        config={"seed": 42},
        domains=["laptop"],
        runs_dir=tmp_path / "runs",
        configs_dir=tmp_path / "configs",
        experiment_log=tmp_path / "experiment_log.jsonl",
    )

    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))

    assert record["provenance"]["datasets"] == {}
    assert len(record["provenance"]["config_sha256"]) == 64


def test_describe_path_hashes_directory_deterministically(tmp_path):
    from src.experiments.run_manager import describe_path

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "weights.bin").write_bytes(b"model-weights")
    (checkpoint / "config.json").write_text(
        '{"hidden_size": 128}',
        encoding="utf-8",
    )

    first = describe_path(checkpoint)
    second = describe_path(checkpoint)

    assert first["status"] == "available"
    assert first["sha256"] == second["sha256"]
    assert first["file_count"] == 2
    assert first["size_bytes"] == (len(b"model-weights") + len(b'{"hidden_size": 128}'))


def test_describe_path_reports_missing_path_without_raising(tmp_path):
    from src.experiments.run_manager import describe_path

    result = describe_path(tmp_path / "missing.csv")

    assert result["status"] == "unavailable"
    assert result["sha256"] is None
    assert result["reason"] == "path_not_found"
