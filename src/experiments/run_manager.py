"""Create and track reproducible, non-overwriting experiment runs."""

import hashlib
import json
import platform
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from importlib import metadata as package_metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "joblib",
    "sklearn-crfsuite",
    "torch",
    "transformers",
    "streamlit",
    "pytest",
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def _append_event(log_path: Path, event: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _display_path(path: Path) -> dict:
    """Avoid recording absolute machine-specific paths."""
    try:
        return {
            "path": path.resolve().relative_to(PROJECT_ROOT).as_posix(),
            "location": "project",
        }
    except ValueError:
        return {
            "path": path.name,
            "location": "external",
        }


def describe_path(path: str | Path) -> dict:
    """Describe and fingerprint a file or directory without failing a run."""
    path = Path(path)

    result = {
        **_display_path(path),
        "status": "unavailable",
        "sha256": None,
        "size_bytes": None,
        "file_count": None,
    }

    try:
        if path.is_file():
            result.update(
                status="available",
                sha256=sha256_file(path),
                size_bytes=path.stat().st_size,
                file_count=1,
            )
            return result

        if path.is_dir():
            digest = hashlib.sha256()
            total_bytes = 0
            file_count = 0

            for file_path in sorted(p for p in path.rglob("*") if p.is_file()):
                relative_path = file_path.relative_to(path).as_posix()
                digest.update(relative_path.encode("utf-8"))
                digest.update(b"\0")

                file_digest = sha256_file(file_path)
                digest.update(file_digest.encode("ascii"))
                digest.update(b"\n")

                total_bytes += file_path.stat().st_size
                file_count += 1

            result.update(
                status="available",
                sha256=digest.hexdigest(),
                size_bytes=total_bytes,
                file_count=file_count,
            )
            return result

        result["reason"] = "path_not_found"
    except OSError as error:
        result["reason"] = type(error).__name__

    return result


def collect_source_revision() -> dict:
    """Capture Git revision and working-tree state when Git is available."""
    result = {
        "status": "unavailable",
        "commit": None,
        "branch": None,
        "dirty": None,
    }

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()

        branch = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout

        result.update(
            status="available",
            commit=commit,
            branch=branch or None,
            dirty=bool(status.strip()),
        )
    except (OSError, subprocess.SubprocessError):
        pass

    return result


def collect_environment() -> dict:
    """Capture Python, platform, and relevant installed package versions."""
    packages = {}

    for package in TRACKED_PACKAGES:
        try:
            packages[package] = package_metadata.version(package)
        except package_metadata.PackageNotFoundError:
            packages[package] = None

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }


def create_run(
    *,
    model_family: str,
    task: str,
    config: dict,
    domains: list[str],
    runs_dir: str | Path = "artifacts/runs",
    experiment_log: str | Path = "reports/experiments/experiment_log.jsonl",
    configs_dir: str | Path = "configs/training",
    datasets: dict[str, str | Path] | None = None,
) -> tuple[Path, str]:
    """Create a unique run with configuration and provenance snapshots."""
    if not isinstance(model_family, str) or not model_family.strip():
        raise ValueError("model_family must be a non-empty string")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string")
    if not isinstance(config, dict):
        raise TypeError("config must be a dictionary")
    if not domains or any(
        not isinstance(item, str) or not item.strip() for item in domains
    ):
        raise ValueError("domains must contain at least one non-empty string")
    if datasets is not None and not isinstance(datasets, dict):
        raise TypeError("datasets must be a dictionary or None")

    created_at = datetime.now(timezone.utc).isoformat()
    run_id = uuid.uuid4().hex[:12]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    run_dir = Path(runs_dir) / (f"{timestamp}_{model_family}_{task}_{run_id}")
    run_dir.mkdir(parents=True, exist_ok=False)

    config_path = Path(configs_dir) / f"{run_id}.json"
    if config_path.exists():
        raise FileExistsError(f"Configuration snapshot already exists: {config_path}")

    _write_json(config_path, config)
    config_hash = sha256_file(config_path)

    dataset_provenance = {
        name: describe_path(path) for name, path in (datasets or {}).items()
    }

    provenance = {
        "source": collect_source_revision(),
        "environment": collect_environment(),
        "datasets": dataset_provenance,
        "config_sha256": config_hash,
    }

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
        "provenance": provenance,
    }

    _write_json(run_dir / "config.json", config)
    _write_json(run_dir / "run.json", record)

    _append_event(
        Path(experiment_log),
        {
            "event": "run_started",
            **record,
            "run_dir": str(run_dir),
        },
    )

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

    _append_event(
        Path(experiment_log),
        {
            "event": "domain_completed",
            "run_id": record["run_id"],
            "model_family": record["model_family"],
            "task": record["task"],
            "domain": domain,
            "metadata": metadata,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_dir": str(run_dir),
        },
    )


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

    _append_event(
        Path(experiment_log),
        {
            "event": "run_finished",
            "run_id": record["run_id"],
            "status": status,
            "timestamp": record["completed_at"],
            "run_dir": str(run_dir),
        },
    )
