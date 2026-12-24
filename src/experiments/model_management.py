"""Admin services for verifying and activating domain-specific ABSA models."""

import json
from pathlib import Path

import pandas as pd

from src.experiments.model_registry import (
    DOMAINS,
    REGISTRY_PATH,
    set_domain_config,
)
from src.models.sentiment_registry import (
    SUPPORTED_SENTIMENT_BACKENDS,
    get_sentiment_adapter,
)
from src.pipeline.absa_pipeline import ABSAPipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SUPPORTED_BACKENDS = {"crf", "bilstm", "distilbert"}


def resolve_checkpoint(path, field):
    """Resolve and validate a checkpoint path."""
    if not path:
        raise ValueError(f"{field} is required.")

    resolved = Path(path)

    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved

    resolved = resolved.resolve()

    if not resolved.exists():
        raise FileNotFoundError(f"{field} does not exist: {resolved}")

    return resolved


def _load_checkpoint_run(checkpoint_path, field):
    """Find and load the run.json associated with a checkpoint."""
    for run_directory in checkpoint_path.parents:
        metadata_path = run_directory / "run.json"

        if metadata_path.is_file():
            try:
                with metadata_path.open("r", encoding="utf-8") as file:
                    metadata = json.load(file)
            except (OSError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"{field} has unreadable run metadata: {metadata_path}"
                ) from error

            return run_directory.resolve(), metadata

    raise ValueError(f"{field} has no associated run.json provenance metadata.")


def _verify_checkpoint_provenance(
    checkpoint_path,
    *,
    domain,
    model_family,
    task,
    field,
):
    """Verify checkpoint domain, model family, task and recorded path."""
    run_directory, metadata = _load_checkpoint_run(
        checkpoint_path,
        field,
    )

    if metadata.get("status") != "completed":
        raise ValueError(f"{field} must belong to a completed training run.")

    if domain not in metadata.get("domains", []):
        raise ValueError(f"{field} was not trained for the selected domain '{domain}'.")

    if metadata.get("model_family") != model_family:
        raise ValueError(
            f"{field} model family mismatch: expected "
            f"'{model_family}', found '{metadata.get('model_family')}'."
        )

    if metadata.get("task") != task:
        raise ValueError(
            f"{field} task mismatch: expected '{task}', "
            f"found '{metadata.get('task')}'."
        )

    result = metadata.get("results", {}).get(domain)

    if not isinstance(result, dict):
        raise ValueError(f"{field} has no recorded results for domain '{domain}'.")

    if result.get("domain") != domain:
        raise ValueError(f"{field} run result domain does not match '{domain}'.")

    recorded_checkpoint = result.get("checkpoint")

    if not recorded_checkpoint:
        raise ValueError(f"{field} run metadata does not record its checkpoint path.")

    recorded_path = Path(recorded_checkpoint)

    if not recorded_path.is_absolute():
        project_relative_path = (PROJECT_ROOT / recorded_path).resolve()
        run_relative_path = (run_directory / recorded_path).resolve()

        if project_relative_path == checkpoint_path:
            recorded_path = project_relative_path
        else:
            recorded_path = run_relative_path

    else:
        recorded_path = recorded_path.resolve()

    if recorded_path != checkpoint_path:
        raise ValueError(
            f"{field} does not match the checkpoint path recorded "
            "in its run metadata."
        )


def verify_checkpoints(
    aspect_backend,
    aspect_model_path,
    sentiment_model_path,
    domain,
    sentiment_backend="sentiment_v0",
):
    """Validate checkpoint types and training provenance."""
    if domain not in DOMAINS:
        raise ValueError(f"Unsupported domain: {domain}")

    if aspect_backend not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported aspect backend: {aspect_backend}")

    if sentiment_backend not in SUPPORTED_SENTIMENT_BACKENDS:
        raise ValueError(
            f"Unsupported sentiment backend: {sentiment_backend}"
        )

    aspect_path = resolve_checkpoint(
        aspect_model_path,
        "aspect_model_path",
    )
    sentiment_path = resolve_checkpoint(
        sentiment_model_path,
        "sentiment_model_path",
    )

    if aspect_backend == "distilbert":
        if not aspect_path.is_dir():
            raise ValueError("DistilBERT checkpoint must be a directory.")
    elif not aspect_path.is_file():
        raise ValueError(f"{aspect_backend.upper()} checkpoint must be a file.")

    if sentiment_backend == "distilbert":
        if not sentiment_path.is_dir():
            raise ValueError("DistilBERT sentiment checkpoint must be a directory.")
    elif not sentiment_path.is_file():
        raise ValueError("Sentiment checkpoint must be a file.")

    _verify_checkpoint_provenance(
        aspect_path,
        domain=domain,
        model_family=aspect_backend,
        task="aspect_extraction",
        field="aspect_model_path",
    )

    _verify_checkpoint_provenance(
        sentiment_path,
        domain=domain,
        model_family=sentiment_backend,
        task="sentiment_classification",
        field="sentiment_model_path",
    )

    return aspect_path, sentiment_path


def activate_models(
    domain,
    aspect_backend,
    aspect_model_path,
    sentiment_model_path,
    registry_path=REGISTRY_PATH,
    device=None,
    sentiment_backend="sentiment_v0",
):
    """
    Load and verify both models before updating the active domain registry.

    Registry is updated only after successful verification and loading.
    """
    if domain not in DOMAINS:
        raise ValueError(f"Unsupported domain: {domain}")

    aspect_path, sentiment_path = verify_checkpoints(
        aspect_backend=aspect_backend,
        aspect_model_path=aspect_model_path,
        sentiment_model_path=sentiment_model_path,
        domain=domain,
        sentiment_backend=sentiment_backend,
    )

    pipeline = ABSAPipeline(
        aspect_backend=aspect_backend,
        aspect_model_path=str(aspect_path),
        sentiment_backend=sentiment_backend,
        sentiment_model_path=str(sentiment_path),
        device=device,
    )
    pipeline.load_models()
    if not callable(getattr(pipeline.sentiment_model, "predict", None)):
        raise TypeError(
            f"Sentiment backend {sentiment_backend!r} does not implement "
            "a callable .predict() interface."
        )

    # Smoke-test the complete pipeline.
    pipeline.predict("The battery life is great.")

    # Independently exercise sentiment inference, even if the aspect
    # extractor returns no aspects for the smoke-test sentence.
    sentiment_probe = pd.DataFrame(
        [
            {
                "Sentence": "The battery life is great.",
                "Aspect Term": "battery life",
                "from": 4,
                "to": 16,
            }
        ]
    )

    sentiment_adapter = get_sentiment_adapter(sentiment_backend)
    sentiment_features = sentiment_adapter["prepare_features"](
        sentiment_probe
    )
    sentiment_predictions = pipeline.sentiment_model.predict(
        sentiment_features
    )

    if len(sentiment_predictions) != 1:
        raise ValueError(
            f"Sentiment backend {sentiment_backend!r} failed activation "
            "validation: expected one prediction."
        )

    valid_sentiments = {"positive", "negative", "neutral", "conflict"}
    if str(sentiment_predictions[0]).lower() not in valid_sentiments:
        raise ValueError(
            f"Sentiment backend {sentiment_backend!r} returned an "
            f"unsupported label: {sentiment_predictions[0]!r}."
        )

    set_domain_config(
        domain=domain,
        aspect_backend=aspect_backend,
        aspect_model_path=str(aspect_path),
        sentiment_backend=sentiment_backend,
        sentiment_model_path=str(sentiment_path),
        path=registry_path,
    )

    return pipeline
