"""Admin services for verifying and activating domain-specific ABSA models."""

from pathlib import Path

from src.experiments.model_registry import (
    DOMAINS,
    REGISTRY_PATH,
    set_domain_config,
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
        raise FileNotFoundError(
            f"{field} does not exist: {resolved}"
        )

    return resolved


def verify_checkpoints(
    aspect_backend,
    aspect_model_path,
    sentiment_model_path,
):
    """Validate checkpoint paths and expected file/directory types."""
    if aspect_backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unsupported aspect backend: {aspect_backend}"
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
            raise ValueError(
                "DistilBERT checkpoint must be a directory."
            )
    elif not aspect_path.is_file():
        raise ValueError(
            f"{aspect_backend.upper()} checkpoint must be a file."
        )

    if not sentiment_path.is_file():
        raise ValueError(
            "Sentiment checkpoint must be a file."
        )

    return aspect_path, sentiment_path


def activate_models(
    domain,
    aspect_backend,
    aspect_model_path,
    sentiment_model_path,
    registry_path=REGISTRY_PATH,
    device=None,
):
    """
    Load and verify both models before updating the active domain registry.

    Registry is updated only after successful model loading.
    """
    if domain not in DOMAINS:
        raise ValueError(f"Unsupported domain: {domain}")

    aspect_path, sentiment_path = verify_checkpoints(
        aspect_backend=aspect_backend,
        aspect_model_path=aspect_model_path,
        sentiment_model_path=sentiment_model_path,
    )

    # Verify that both checkpoints can actually be loaded.
    pipeline = ABSAPipeline(
        aspect_backend=aspect_backend,
        aspect_model_path=str(aspect_path),
        sentiment_model_path=str(sentiment_path),
        device=device,
    )
    pipeline.load_models()

    # Activate only after successful loading.
    set_domain_config(
        domain=domain,
        aspect_backend=aspect_backend,
        aspect_model_path=str(aspect_path),
        sentiment_model_path=str(sentiment_path),
        path=registry_path,
    )

    return pipeline
