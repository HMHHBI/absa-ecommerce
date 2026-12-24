from src.models.sentiment_registry import SUPPORTED_SENTIMENT_BACKENDS
"""Streamlit interface for administrator model management."""

import json
from pathlib import Path

import streamlit as st

from src.experiments.model_management import activate_models
from src.experiments.model_registry import (
    DOMAINS,
    REGISTRY_PATH,
    get_domain_config,
)
from src.experiments.training_service import run_admin_training



PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_ROOT / "artifacts" / "runs"


def discover_aspect_checkpoints(domain, backend):
    """Discover existing aspect checkpoints for the selected domain and backend via run.json provenance."""
    discovered = []
    if not RUNS_DIR.is_dir():
        return discovered

    for run_dir in RUNS_DIR.iterdir():
        if not run_dir.is_dir():
            continue
        run_meta_path = run_dir / "run.json"
        if not run_meta_path.is_file():
            continue
        try:
            meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("task") != "aspect_extraction":
            continue
        if meta.get("model_family") != backend:
            continue

        if backend == "distilbert":
            ckpt = run_dir / "models" / domain / "best_model"
            if ckpt.is_dir() and (ckpt / "config.json").is_file():
                discovered.append(str(ckpt.relative_to(PROJECT_ROOT)))
        elif backend == "bilstm":
            ckpt = run_dir / "models" / domain / "bilstm_aspect_extractor.pt"
            if ckpt.is_file():
                discovered.append(str(ckpt.relative_to(PROJECT_ROOT)))
        elif backend == "crf":
            ckpt = run_dir / "models" / domain / "crf_aspect_model.joblib"
            if ckpt.is_file():
                discovered.append(str(ckpt.relative_to(PROJECT_ROOT)))

    return sorted(discovered)


def discover_sentiment_checkpoints(domain, sentiment_backend="sentiment_v0"):
    """Discover sentiment checkpoints for a domain and backend via run.json provenance."""
    import json

    if not RUNS_DIR.exists():
        return []

    discovered = []
    for run_dir in RUNS_DIR.iterdir():
        if not run_dir.is_dir():
            continue
        run_meta_path = run_dir / "run.json"
        if not run_meta_path.is_file():
            continue
        try:
            meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("task") != "sentiment_classification":
            continue
        if meta.get("model_family") != sentiment_backend:
            continue

        joblib_ckpt = run_dir / "models" / domain / "sentiment_model.joblib"
        pt_ckpt = run_dir / "models" / domain / "model.pt"
        dir_ckpt = run_dir / "models" / domain / "best_model"
        if joblib_ckpt.is_file():
            discovered.append(str(joblib_ckpt.relative_to(PROJECT_ROOT)))
        elif pt_ckpt.is_file():
            discovered.append(str(pt_ckpt.relative_to(PROJECT_ROOT)))
        elif dir_ckpt.is_dir():
            discovered.append(str(dir_ckpt.relative_to(PROJECT_ROOT)))

    return sorted(discovered)


def render_admin_panel():
    """Render active model configuration and checkpoint management."""

    st.title("Model Management")
    st.caption(
        "Inspect active models, select existing checkpoints and manage activation."
    )

    domain = st.selectbox(
        "Review Domain",
        options=list(DOMAINS),
        key="admin_domain",
    )

    try:
        active_config = get_domain_config(domain, REGISTRY_PATH)
    except Exception as error:
        active_config = {}
        st.error(f"Unable to read model configuration: {error}")

    with st.container(border=True):
        st.subheader("Active Model Configuration")

        backend = active_config.get("aspect_backend")
        sentiment_backend = active_config.get("sentiment_backend")
        aspect_path = active_config.get("aspect_model_path")
        sentiment_path = active_config.get("sentiment_model_path")

        overview_columns = st.columns(4)

        overview_columns[0].metric(
            "Aspect Backend",
            backend.upper() if backend else "Not configured",
        )
        overview_columns[1].metric(
            "Aspect Checkpoint",
            "Available" if aspect_path and (PROJECT_ROOT / aspect_path).exists()
            else "Missing",
        )
        overview_columns[2].metric(
            "Sentiment Backend",
            sentiment_backend.upper() if sentiment_backend else "Not configured",
        )
        overview_columns[3].metric(
            "Sentiment Checkpoint",
            "Available"
            if sentiment_path and (PROJECT_ROOT / sentiment_path).exists()
            else "Missing",
        )

        with st.expander("View Active Configuration Details"):
            if active_config:
                st.json(active_config)
            else:
                st.info("No active configuration details available.")

    st.divider()
    st.subheader("Checkpoint Selection")
    st.caption(
        f"Choose existing model checkpoints for the {domain.title()} domain."
    )

    with st.container(border=True):
        st.markdown("#### Aspect Extraction Model")

        aspect_backend_options = ["crf", "bilstm", "distilbert"]
        active_backend = active_config.get("aspect_backend")

        default_backend_index = (
            aspect_backend_options.index(active_backend)
            if active_backend in aspect_backend_options
            else 0
        )

        aspect_backend = st.selectbox(
            "Model Backend",
            options=aspect_backend_options,
            index=default_backend_index,
            key=f"admin_aspect_backend_{domain}",
        )

        aspect_checkpoints = discover_aspect_checkpoints(
            domain,
            aspect_backend,
        )

        active_aspect_path = active_config.get("aspect_model_path")
        if aspect_checkpoints:
            default_aspect_ckpt_index = (
                aspect_checkpoints.index(active_aspect_path)
                if active_aspect_path in aspect_checkpoints
                else 0
            )
            aspect_model_path = st.selectbox(
                "Aspect Checkpoint",
                options=aspect_checkpoints,
                index=default_aspect_ckpt_index,
                key=f"admin_aspect_path_{domain}_{aspect_backend}",
            )
            st.caption(
                f"{len(aspect_checkpoints)} existing checkpoint(s) discovered."
            )
        else:
            aspect_model_path = st.text_input(
                "Aspect Checkpoint Path",
                placeholder=(
                    f"No discovered {aspect_backend} checkpoint for {domain}"
                ),
                key=f"admin_aspect_path_manual_{domain}_{aspect_backend}",
            )
            st.warning(
                f"No existing {aspect_backend} checkpoint was discovered "
                f"for {domain}."
            )

    with st.container(border=True):
        st.markdown("#### Sentiment Classification Model")

        sentiment_backend_options = sorted(SUPPORTED_SENTIMENT_BACKENDS)
        active_sentiment_backend = active_config.get("sentiment_backend")
        default_sentiment_backend_index = (
            sentiment_backend_options.index(active_sentiment_backend)
            if active_sentiment_backend in sentiment_backend_options
            else 0
        )

        sentiment_backend = st.selectbox(
            "Sentiment Backend",
            options=sentiment_backend_options,
            index=default_sentiment_backend_index,
            key=f"admin_sentiment_backend_{domain}",
        )

        sentiment_checkpoints = discover_sentiment_checkpoints(
            domain,
            sentiment_backend=sentiment_backend,
        )

        active_sentiment_path = active_config.get("sentiment_model_path")
        if sentiment_checkpoints:
            default_sentiment_ckpt_index = (
                sentiment_checkpoints.index(active_sentiment_path)
                if active_sentiment_path in sentiment_checkpoints
                else 0
            )
            sentiment_model_path = st.selectbox(
                "Sentiment Checkpoint",
                options=sentiment_checkpoints,
                index=default_sentiment_ckpt_index,
                key=f"admin_sentiment_path_{domain}_{sentiment_backend}",
            )
            st.caption(
                f"{len(sentiment_checkpoints)} existing checkpoint(s) discovered."
            )
        else:
            sentiment_model_path = st.text_input(
                "Sentiment Checkpoint Path",
                placeholder=f"No sentiment checkpoint found for {domain}",
                key=f"admin_sentiment_path_manual_{domain}_{sentiment_backend}",
            )
            st.warning(
                f"No existing sentiment checkpoint was discovered for {domain}."
            )

    st.divider()

    with st.container(border=True):
        st.subheader("Verify and Activate")
        st.caption(
            "Both checkpoints are verified and loaded before the active "
            "configuration is changed. Failed verification leaves the "
            "existing active configuration unchanged."
        )

        if st.button(
            "Verify and Activate Models",
            type="primary",
            width="stretch",
        ):
            try:
                with st.spinner("Verifying and loading model checkpoints..."):
                    activate_models(
                        domain=domain,
                        aspect_backend=aspect_backend,
                        aspect_model_path=aspect_model_path,
                        sentiment_backend=sentiment_backend,
                        sentiment_model_path=sentiment_model_path,
                    )

                st.success(
                    f"Active models updated successfully for {domain}."
                )
                st.rerun()

            except Exception as error:
                st.error(f"Activation failed: {error}")


def render_training_experiments():
    """Render local training controls and historical experiment records."""

    st.title("Training & Experiments")
    st.caption(
        "Manage supported local training tasks and inspect recorded experiments."
    )

    st.subheader("Training Environment")

    with st.container(border=True):
        st.markdown("**Local Training**")
        st.write(
            "Local training supports CRF aspect extraction and Sentiment V0 classification (BiLSTM & DistilBERT are trained on Colab/GPU and imported). "
            "can be executed through this application."
        )

        st.markdown("**Colab Training**")
        st.write(
            "BiLSTM and DistilBERT neural model training remains in the "
            "existing Google Colab notebooks. Completed checkpoints can "
            "be managed through Model Management."
        )

    st.divider()
    st.subheader("Local Model Training")

    with st.container(border=True):
        domain = st.selectbox(
            "Review Domain",
            options=list(DOMAINS),
            key="admin_domain",
        )

        training_task_options = {
            "CRF Aspect Extraction": "aspect_extraction",
            "Sentiment V0 Classification": "sentiment_classification",
        }

        selected_training_label = st.selectbox(
            "Training Task",
            options=list(training_task_options),
            key="admin_training_task",
        )
        training_task = training_task_options[selected_training_label]

        if training_task == "aspect_extraction":
            st.caption(
                "Train the traditional CRF-based aspect extraction model "
                "using the selected domain's training data."
            )
        else:
            st.caption(
                "Train the Sentiment V0 classification model "
                "using the selected domain's training data."
            )

        selected_dataset = st.session_state.get("selected_training_dataset")
        selection_valid = (
            selected_dataset is not None
            and selected_dataset.get("domain") == domain
            and Path(selected_dataset.get("train_path", "")).is_file()
            and Path(selected_dataset.get("validation_path", "")).is_file()
        )

        if selection_valid:
            st.success("Selected labelled dataset pair is ready.")
            st.caption(
                f"Train: {selected_dataset['train_path']}\n\n"
                f"Validation: {selected_dataset['validation_path']}"
            )
        elif selected_dataset is None:
            st.warning(
                "Select and validate a dataset pair from Dataset Management first."
            )
        else:
            st.warning(
                "The selected dataset domain does not match this training domain, "
                "or one of its files is unavailable. Select the correct pair "
                "from Dataset Management."
            )

        st.warning(
            "Starting training creates a new experiment run and model artifacts."
        )

        if st.button(
            "Start Training",
            type="primary",
            width="stretch",
            disabled=not selection_valid,
        ):
            try:
                with st.spinner("Training in progress..."):
                    result = run_admin_training(
                        task=training_task,
                        domain=domain,
                        train_path=selected_dataset["train_path"],
                        validation_path=selected_dataset["validation_path"],
                    )

                st.success(
                    f"Training completed. Run ID: {result['run_id']}"
                )
                st.json(result["metadata"])

            except Exception as error:
                st.error(f"Training failed: {error}")

    st.divider()
    st.subheader("Experiment History")
    st.caption("Latest 20 recorded experiment runs, newest first.")

    run_files = sorted(
        RUNS_DIR.glob("*/run.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ) if RUNS_DIR.is_dir() else []

    if not run_files:
        st.info("No experiment runs found yet.")
        return

    records = []
    readable_runs = []

    for run_file in run_files[:20]:
        try:
            record = json.loads(run_file.read_text(encoding="utf-8"))
            readable_runs.append((run_file, record))

            records.append({
                "Run ID": record.get("run_id", "N/A"),
                "Model": record.get("model_family", "N/A"),
                "Task": record.get("task", "N/A"),
                "Status": record.get("status", "unknown"),
                "Created": record.get("created_at", "N/A"),
            })

        except (OSError, json.JSONDecodeError) as error:
            st.warning(f"Could not read {run_file}: {error}")

    if records:
        with st.container(border=True):
            st.markdown("#### Recent Run Summary")
            st.dataframe(
                records,
                width="stretch",
                hide_index=True,
            )

        st.markdown("#### Run Details")

        for run_file, record in readable_runs:
            with st.expander(
                f"{record.get('model_family', 'Model')} | "
                f"{record.get('task', 'Task')} | "
                f"{record.get('status', 'unknown')} | "
                f"{record.get('run_id', '')}"
            ):
                st.json(record)
    else:
        st.info("No readable experiment run records found.")


def render_admin_dashboard():
    """Render a read-only overview of active models and experiment runs."""

    st.title("Admin Dashboard")
    st.caption(
        "System overview, active model configuration and recent experiment activity."
    )

    domain_status = []

    for domain in sorted(DOMAINS):
        try:
            config = get_domain_config(domain, REGISTRY_PATH)

            backend = config.get("aspect_backend")
            sentiment_backend = config.get("sentiment_backend")
            aspect_path = config.get("aspect_model_path")
            sentiment_path = config.get("sentiment_model_path")

            configured = bool(backend and sentiment_backend and aspect_path and sentiment_path)

            aspect_exists = bool(
                aspect_path
                and (
                    (PROJECT_ROOT / aspect_path).exists()
                    if not Path(aspect_path).is_absolute()
                    else Path(aspect_path).exists()
                )
            )

            sentiment_exists = bool(
                sentiment_path
                and (
                    (PROJECT_ROOT / sentiment_path).exists()
                    if not Path(sentiment_path).is_absolute()
                    else Path(sentiment_path).exists()
                )
            )

            available = bool(
                configured and aspect_exists and sentiment_exists
            )

            domain_status.append({
                "domain": domain,
                "backend": backend,
                "sentiment_backend": sentiment_backend,
                "configured": configured,
                "aspect_exists": aspect_exists,
                "sentiment_exists": sentiment_exists,
                "available": available,
                "error": None,
            })

        except Exception as error:
            domain_status.append({
                "domain": domain,
                "backend": None,
                "sentiment_backend": None,
                "configured": False,
                "aspect_exists": False,
                "sentiment_exists": False,
                "available": False,
                "error": str(error),
            })

    configured_count = sum(item["configured"] for item in domain_status)
    available_count = sum(item["available"] for item in domain_status)

    run_files = sorted(
        RUNS_DIR.glob("*/run.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    ) if RUNS_DIR.is_dir() else []

    st.subheader("System Overview")

    overview_columns = st.columns(4)

    overview_columns[0].metric("Total Domains", len(DOMAINS))
    overview_columns[1].metric("Configured Domains", configured_count)
    overview_columns[2].metric("Available Configurations", available_count)
    overview_columns[3].metric("Experiment Runs", len(run_files))

    st.divider()
    st.subheader("Domain Model Status")

    domain_columns = st.columns(len(domain_status))

    for column, item in zip(domain_columns, domain_status):
        with column:
            with st.container(border=True):
                st.markdown(f"#### {item['domain'].title()} Reviews")

                if item["error"]:
                    st.error(f"Registry error: {item['error']}")
                elif item["available"]:
                    st.success("Configuration available")
                elif item["configured"]:
                    st.warning("Checkpoint missing")
                else:
                    st.info("Not configured")

                m_col1, m_col2 = st.columns(2)
                with m_col1:
                    st.metric(
                        "Aspect Backend",
                        item["backend"].upper() if item["backend"] else "Not configured",
                    )
                    st.caption(
                        f"{'Available' if item['aspect_exists'] else 'Missing'} "
                        "· Aspect checkpoint"
                    )
                with m_col2:
                    sb = item.get("sentiment_backend")
                    st.metric(
                        "Sentiment Backend",
                        sb.upper() if sb else "Not configured",
                    )
                    st.caption(
                        f"{'Available' if item['sentiment_exists'] else 'Missing'} "
                        "· Sentiment checkpoint"
                    )

    st.divider()
    st.subheader("Recent Experiment Runs")
    st.caption("Latest five recorded experiment runs.")

    if not run_files:
        st.info("No experiment runs found.")
        return

    records = []

    for run_file in run_files[:5]:
        try:
            record = json.loads(run_file.read_text(encoding="utf-8"))

            domains = record.get("domains") or []
            domain = domains[0] if domains else "N/A"

            result = (record.get("results") or {}).get(domain, {})
            validation = result.get("validation") or {}

            task = record.get("task", "N/A")

            if task == "aspect_extraction":
                metrics = validation.get("exact_span_metrics") or validation
                precision = metrics.get("precision")
                recall = metrics.get("recall")
                f1 = metrics.get("f1")

            elif task == "sentiment_classification":
                metrics = validation or result.get("metrics") or result
                precision = metrics.get("macro_precision")
                recall = metrics.get("macro_recall")
                f1 = metrics.get("macro_f1")

            else:
                precision = None
                recall = None
                f1 = None

            def format_metric(value):
                return (
                    f"{value:.3f}"
                    if isinstance(value, (int, float))
                    else "N/A"
                )

            created_at = record.get("created_at", "N/A")
            if not (isinstance(created_at, str) and created_at != "N/A"):
                created_at = run_file.parent.name.split("_", 1)[0]

            if isinstance(created_at, str) and len(created_at) == 16 and created_at.endswith("Z") and "T" in created_at:
                created_at = f"{created_at[0:4]}-{created_at[4:6]}-{created_at[6:8]} {created_at[9:11]}:{created_at[11:13]}:{created_at[13:15]}"
            elif isinstance(created_at, str) and created_at != "N/A":
                created_at = created_at.replace("T", " ")[:19]

            records.append({
                "Run ID": record.get("run_id", "N/A"),
                "Domain": domain.title(),
                "Model": record.get("model_family", "N/A"),
                "Task": task.replace("_", " ").title(),
                "Status": record.get("status", "unknown").title(),
                "Precision": format_metric(precision),
                "Recall": format_metric(recall),
                "F1": format_metric(f1),
                "Created": created_at,
            })

        except (OSError, json.JSONDecodeError, AttributeError, TypeError):
            continue

    if records:
        records.sort(key=lambda r: r["Created"], reverse=True)
        st.dataframe(records, width="stretch", hide_index=True)
    else:
        st.info("No readable experiment run records found.")
