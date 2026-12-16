"""Create and track reproducible, non-overwriting experiment runs."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def _append_event(log_path: Path, event: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


def create_run(
    *,
    model_family: str,
    task: str,
    config: dict,
    domains: list[str],
    runs_dir: str | Path = "artifacts/runs",
    experiment_log: str | Path = "reports/experiments/experiment_log.jsonl",
    configs_dir: str | Path = "configs/training",
) -> tuple[Path, str]:
    """Create a unique run directory and persist its configuration."""
    if not model_family or not model_family.strip():
        raise ValueError("model_family must be a non-empty string")
    if not task or not task.strip():
        raise ValueError("task must be a non-empty string")
    if not isinstance(config, dict):
        raise TypeError("config must be a dictionary")
    if not domains or any(not isinstance(item, str) or not item for item in domains):
        raise ValueError("domains must contain at least one non-empty string")

    created_at = datetime.now(timezone.utc).isoformat()
    run_id = uuid.uuid4().hex[:12]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(runs_dir) / f"{timestamp}_{model_family}_{task}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)

    config_path = Path(configs_dir) / f"{run_id}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.exists():
        raise FileExistsError(f"Configuration snapshot already exists: {config_path}")
    _write_json(config_path, config)

    record = {
        "run_id": run_id,
        "model_family": model_family,
        "task": task,
        "status": "running",
        "created_at": created_at,
        "completed_at": None,
        "domains": domains,
        "config_snapshot": str(config_path),
        "results": {},
    }

    _write_json(run_dir / "config.json", config)
    _write_json(run_dir / "run.json", record)

    _append_event(Path(experiment_log), {
        "event": "run_started",
        **record,
        "run_dir": str(run_dir),
    })
    return run_dir, run_id


def record_domain_result(
    run_dir: str | Path,
    *,
    domain: str,
    metadata: dict,
    experiment_log: str | Path = "reports/experiments/experiment_log.jsonl",
) -> None:
    """Persist one domain's metadata and append a completion event."""
    run_dir = Path(run_dir)
    run_path = run_dir / "run.json"
    if not run_path.is_file():
        raise FileNotFoundError(f"Run metadata not found: {run_path}")

    record = json.loads(run_path.read_text(encoding="utf-8"))
    if domain not in record["domains"]:
        raise ValueError(f"Domain {domain!r} is not registered in this run")

    record["results"][domain] = metadata
    _write_json(run_path, record)

    _append_event(Path(experiment_log), {
        "event": "domain_completed",
        "run_id": record["run_id"],
        "model_family": record["model_family"],
        "task": record["task"],
        "domain": domain,
        "metadata": metadata,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
    })


def finish_run(
    run_dir: str | Path,
    *,
    status: str = "completed",
    experiment_log: str | Path = "reports/experiments/experiment_log.jsonl",
) -> None:
    """Mark a run completed or failed without deleting its records."""
    if status not in {"completed", "failed"}:
        raise ValueError("status must be 'completed' or 'failed'")

    run_dir = Path(run_dir)
    run_path = run_dir / "run.json"
    if not run_path.is_file():
        raise FileNotFoundError(f"Run metadata not found: {run_path}")

    record = json.loads(run_path.read_text(encoding="utf-8"))
    record["status"] = status
    record["completed_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(run_path, record)

    _append_event(Path(experiment_log), {
        "event": "run_finished",
        "run_id": record["run_id"],
        "status": status,
        "timestamp": record["completed_at"],
        "run_dir": str(run_dir),
    })
