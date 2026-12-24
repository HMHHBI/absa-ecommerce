"""Load domain-specific active ABSA models without training."""

from pathlib import Path

from src.experiments.model_registry import (
    DOMAINS,
    REGISTRY_PATH,
    get_domain_config,
)
from src.pipeline.absa_pipeline import ABSAPipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_checkpoint_path(value, field):
    """Resolve and validate a registered checkpoint path."""
    if not value:
        raise ValueError(f"Active model configuration is missing {field}.")

    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    path = path.resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"Registered {field} does not exist: {path}"
        )

    return path


def load_active_pipeline(domain, registry_path=REGISTRY_PATH, device=None):
    """Load the active aspect and sentiment models for a domain."""
    if domain not in DOMAINS:
        raise ValueError(f"Unsupported domain: {domain}")

    config = get_domain_config(domain, registry_path)
    backend = config.get("aspect_backend")
    sentiment_backend = config.get("sentiment_backend") or "sentiment_v0"

    if backend not in ABSAPipeline.SUPPORTED_BACKENDS:
        raise ValueError(
            f"No supported aspect model is active for {domain}."
        )

    if sentiment_backend not in ABSAPipeline.SUPPORTED_SENTIMENT_BACKENDS:
        raise ValueError(
            f"Unsupported sentiment backend for {domain}: {sentiment_backend}"
        )

    aspect_path = resolve_checkpoint_path(
        config.get("aspect_model_path"),
        "aspect_model_path",
    )
    sentiment_path = resolve_checkpoint_path(
        config.get("sentiment_model_path"),
        "sentiment_model_path",
    )

    if backend == "distilbert" and not aspect_path.is_dir():
        raise ValueError("DistilBERT checkpoint must be a directory.")

    if backend in {"crf", "bilstm"} and not aspect_path.is_file():
        raise ValueError(
            f"{backend.upper()} checkpoint must be a file."
        )

    if sentiment_backend == "distilbert":
        if not sentiment_path.is_dir():
            raise ValueError("DistilBERT sentiment checkpoint must be a directory.")
    elif not sentiment_path.is_file():
        raise ValueError("Sentiment checkpoint must be a file.")

    pipeline = ABSAPipeline(
        aspect_backend=backend,
        aspect_model_path=str(aspect_path),
        sentiment_backend=sentiment_backend,
        sentiment_model_path=str(sentiment_path),
        device=device,
    )

    return pipeline.load_models()
