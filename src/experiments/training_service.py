"""Admin-only training orchestration using existing training workflows."""

from pathlib import Path

from src.datasets.labelled_datasets import get_dataset_pair
from src.experiments.run_manager import (
    create_run,
    finish_run,
    record_domain_result,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SUPPORTED_DOMAINS = {"laptop", "restaurant"}

TRAINING_TASKS = {
    "aspect_extraction": {
        "model_family": "crf",
        "module": "src.models.train_crf_aspect",
    },
    "sentiment_classification": {
        "model_family": "sentiment_v0",
        "module": "src.models.train_sentiment",
    },
}


def run_admin_training(
    task,
    domain,
    runs_dir="artifacts/runs",
    experiment_log="reports/experiments/experiment_log.jsonl",
    configs_dir="configs/training",
    train_path=None,
    validation_path=None,
):
    """
    Run an existing local training workflow and track its results.

    Supported tasks:
        aspect_extraction: CRF
        sentiment_classification: Sentiment V0

    Neural model training remains in the existing Colab workflows.
    """
    if domain not in SUPPORTED_DOMAINS:
        raise ValueError(f"Unsupported domain: {domain}")

    if task not in TRAINING_TASKS:
        raise ValueError(f"Unsupported training task: {task}")

    task_config = TRAINING_TASKS[task]
    registered_paths = get_dataset_pair(domain)

    train_path = (
        Path(train_path) if train_path is not None
        else registered_paths["train"]
    )
    validation_path = (
        Path(validation_path) if validation_path is not None
        else registered_paths["validation"]
    )

    for dataset_path in (train_path, validation_path):
        if not dataset_path.is_file():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    # Import only the trainer needed for the requested task.
    if task == "aspect_extraction":
        from src.models import train_crf_aspect as trainer
    else:
        from src.models import train_sentiment as trainer

    config = {
        "domain": domain,
        "task": task,
        "model_family": task_config["model_family"],
        "dataset": {
            "train_path": str(train_path),
            "validation_path": str(validation_path),
        },
        "training_config": trainer.DEFAULT_CONFIG,
    }

    run_dir, run_id = create_run(
        model_family=task_config["model_family"],
        task=task,
        config=config,
        domains=[domain],
        runs_dir=runs_dir,
        experiment_log=experiment_log,
        configs_dir=configs_dir,
        datasets={
            "train": train_path,
            "validation": validation_path,
        },
    )

    try:
        metadata = trainer.train_domain(
            domain=domain,
            output_dir=run_dir / "models",
            train_path=train_path,
            validation_path=validation_path,
        )

        record_domain_result(
            run_dir,
            domain=domain,
            metadata=metadata,
            experiment_log=experiment_log,
        )

        finish_run(
            run_dir,
            status="completed",
            experiment_log=experiment_log,
        )

        return {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "domain": domain,
            "task": task,
            "status": "completed",
            "metadata": metadata,
        }

    except BaseException as original_error:
        try:
            finish_run(
                run_dir,
                status="failed",
                experiment_log=experiment_log,
            )
        except BaseException as status_error:
            original_error.add_note(
                "Additionally, marking the experiment run as failed "
                f"also failed: {status_error!r}"
            )
        raise
