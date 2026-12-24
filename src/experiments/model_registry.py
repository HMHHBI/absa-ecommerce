"""Persistent registry for domain-specific active ABSA models."""

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = PROJECT_ROOT / "artifacts" / "model_registry" / "active_models.json"

DOMAINS = {"laptop", "restaurant"}
ASPECT_BACKENDS = {"crf", "bilstm", "distilbert"}
from src.models.sentiment_registry import SUPPORTED_SENTIMENT_BACKENDS as SENTIMENT_BACKENDS


def _default_registry():
    return {
        "version": 1,
        "domains": {
            domain: {
                "aspect_backend": None,
                "aspect_model_path": None,
                "sentiment_backend": "sentiment_v0",
                "sentiment_model_path": None,
            }
            for domain in sorted(DOMAINS)
        },
    }


def load_registry(path=REGISTRY_PATH):
    """Load registry without overwriting existing configuration."""
    path = Path(path)

    if not path.exists():
        return _default_registry()

    with path.open("r", encoding="utf-8") as file:
        registry = json.load(file)

    if registry.get("version") != 1:
        raise ValueError("Unsupported model registry version.")

    if not isinstance(registry.get("domains"), dict):
        raise ValueError("Invalid model registry: domains must be an object.")

    for domain in DOMAINS:
        if domain not in registry["domains"]:
            raise ValueError(f"Missing registry configuration for {domain}.")
        if not registry["domains"][domain].get("sentiment_backend"):
            registry["domains"][domain]["sentiment_backend"] = "sentiment_v0"

    return registry


def save_registry(registry, path=REGISTRY_PATH):
    """Atomically persist registry configuration."""
    path = Path(path)

    if registry.get("version") != 1:
        raise ValueError("Unsupported model registry version.")

    if set(registry.get("domains", {})) != DOMAINS:
        raise ValueError("Registry must contain laptop and restaurant domains.")

    for domain, config in registry["domains"].items():
        backend = config.get("aspect_backend")
        sentiment_backend = config.get("sentiment_backend") or "sentiment_v0"

        if backend is not None and backend not in ASPECT_BACKENDS:
            raise ValueError(f"Unsupported aspect backend for {domain}: {backend}")

        if sentiment_backend not in SENTIMENT_BACKENDS:
            raise ValueError(
                f"Unsupported sentiment backend for {domain}: {sentiment_backend}"
            )

        for field in ("aspect_model_path", "sentiment_model_path"):
            value = config.get(field)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{domain}.{field} must be a string or null.")

        if backend is not None and not config.get("aspect_model_path"):
            raise ValueError(
                f"{domain} requires an aspect checkpoint for {backend}."
            )

        if backend is not None and not config.get("sentiment_model_path"):
            raise ValueError(
                f"{domain} requires an active sentiment checkpoint."
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")

    try:
        temporary_path.write_text(
            json.dumps(registry, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def get_domain_config(domain, path=REGISTRY_PATH):
    """Return active model configuration for one domain."""
    if domain not in DOMAINS:
        raise ValueError(f"Unsupported domain: {domain}")

    return load_registry(path)["domains"][domain]


def set_domain_config(
    domain,
    *,
    aspect_backend,
    aspect_model_path,
    sentiment_model_path,
    sentiment_backend="sentiment_v0",
    path=REGISTRY_PATH,
):
    """Activate verified model checkpoints for one domain."""
    if domain not in DOMAINS:
        raise ValueError(f"Unsupported domain: {domain}")

    registry = load_registry(path)

    registry["domains"][domain] = {
        "aspect_backend": aspect_backend,
        "aspect_model_path": (
            str(aspect_model_path) if aspect_model_path else None
        ),
        "sentiment_backend": sentiment_backend or "sentiment_v0",
        "sentiment_model_path": (
            str(sentiment_model_path) if sentiment_model_path else None
        ),
    }

    save_registry(registry, path)
    return registry["domains"][domain]
