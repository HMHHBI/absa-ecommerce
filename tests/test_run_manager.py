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

