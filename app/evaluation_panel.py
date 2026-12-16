from collections import Counter
from html import escape

import pandas as pd
import streamlit as st

from app.evaluation_data import (
    load_experiment_summary,
    load_experiment_metrics,
    calculate_sentiment_diagnostics,
    calculate_active_sentiment_diagnostics,
    load_historical_end_to_end_class_metrics,
    load_historical_end_to_end_confusion_matrix,
    load_historical_distilbert_hybrid_metrics,
    load_historical_distilbert_class_metrics,
    load_historical_distilbert_confusion_matrix,
    load_active_model_metadata,
)


def render_aspect_word_cloud(aspect_series, max_terms=40):
    """Render a frequency-based word cloud from extracted aspect terms."""
    terms = [
        str(term).strip().lower()
        for term in aspect_series
        if pd.notna(term) and str(term).strip()
    ]

    counts = Counter(terms)

    if not counts:
        return "<p>No aspect terms available for the word cloud.</p>"

    max_count = max(counts.values())
    palette = ["#2563eb", "#059669", "#7c3aed", "#d97706", "#0891b2"]

    elements = []

    for index, (term, count) in enumerate(counts.most_common(max_terms)):
        font_size = 14 + int(34 * count / max_count)
        color = palette[index % len(palette)]
        safe_term = escape(term)

        elements.append(
            f'<span title="{safe_term}: {count} occurrences" '
            f'style="font-size:{font_size}px; color:{color}; '
            f'font-weight:650; line-height:1.5; '
            f'margin:4px 9px;">{safe_term}</span>'
        )

    return (
        '<div style="display:flex; flex-wrap:wrap; '
        'align-items:center; justify-content:center; '
        'gap:8px; padding:20px; border:1px solid #ddd; '
        'border-radius:10px;">'
        + "".join(elements)
        + "</div>"
    )


def render_model_evaluation():

    st.title("Model Evaluation")
    st.caption(
        "Active model performance, historical experiments and "
        "domain-specific validation diagnostics."
    )

    domain_options = {
        "Laptop Reviews": "laptop",
        "Restaurant Reviews": "restaurant",
    }

    selected_domain_label = st.selectbox(
        "Evaluation Domain",
        options=list(domain_options),
        key="admin_evaluation_domain",
    )
    domain = domain_options[selected_domain_label]

    # ACTIVE MODEL PERFORMANCE
    st.subheader("Active Model Performance")

    try:
        active = load_active_model_metadata(domain)

        aspect_validation = active["aspect_validation"]
        aspect_scores = aspect_validation.get("exact_span_metrics", {})
        sentiment_validation = active["sentiment_validation"]

        with st.container(border=True):
            st.markdown("#### Aspect Extraction")

            aspect_columns = st.columns(3)
            aspect_columns[0].metric(
                "Backend", active["aspect_backend"].upper()
            )
            aspect_columns[1].metric(
                "Exact-Span F1",
                f"{aspect_scores.get('f1', 0):.4f}",
            )
            aspect_columns[2].metric(
                "Validation Aspects",
                aspect_validation.get("aspect_count", 0),
            )

            st.caption(
                f"Validation sentences: "
                f"{aspect_validation.get('sentence_count', 0)}"
            )
            st.caption(f"Run ID: {active['aspect_run_id']}")

        with st.container(border=True):
            st.markdown("#### Sentiment Classification")

            sentiment_columns = st.columns(3)
            sentiment_columns[0].metric(
                "Model",
                f"{active['sentiment_model_family']} "
                f"{active['sentiment_model_version']}",
            )
            sentiment_columns[1].metric(
                "Validation Macro F1",
                f"{sentiment_validation.get('macro_f1', 0):.4f}",
            )
            sentiment_columns[2].metric(
                "Annotations",
                sentiment_validation.get("annotation_count", 0),
            )

            st.caption(
                f"Validation sentences: "
                f"{sentiment_validation.get('sentence_count', 0)}"
            )
            st.caption(f"Run ID: {active['sentiment_run_id']}")

        st.info(
            "These are separate component-level validation metrics. "
            "They are not a joint end-to-end evaluation of the active model pair."
        )

    except Exception as error:
        st.error(f"Unable to load active model metadata: {error}")

    st.divider()

    # HISTORICAL CRF RESULTS
    with st.expander(
        "Historical End-to-End Evaluation — CRF + Sentiment V0"
    ):
        st.caption(
            f"Recorded historical validation results for {selected_domain_label}. "
            "These are not current active-model metrics."
        )

        try:
            historical_class_metrics = load_historical_end_to_end_class_metrics(domain)
            historical_matrix = load_historical_end_to_end_confusion_matrix(domain)

            st.markdown("**Per-Class Joint Metrics**")
            st.dataframe(
                historical_class_metrics[
                    ["class", "support", "TP", "FP", "FN", "precision", "recall", "f1"]
                ].round(4),
                width="stretch",
                hide_index=True,
            )

            st.markdown("**Per-Class Joint F1**")
            st.bar_chart(
                historical_class_metrics.set_index("class")["f1"]
            )

            st.markdown("**Matched-Aspect Sentiment Confusion Matrix**")
            st.caption(
                "Rows = actual sentiment; columns = predicted sentiment. "
                "Only exact-span matched aspects are included."
            )
            st.dataframe(historical_matrix, width="stretch")

        except Exception as error:
            st.error(f"Unable to load historical end-to-end results: {error}")

    # HISTORICAL DISTILBERT RESULTS
    with st.expander(
        "Historical DistilBERT + Sentiment V0 Evaluation"
    ):
        st.caption(
            "Saved hybrid evaluation from the November 2026 experiment. "
            "Separate from the currently registered model configuration."
        )

        try:
            hybrid = load_historical_distilbert_hybrid_metrics(domain)

            aspect_metrics = hybrid["aspect_metrics"]
            joint_metrics = hybrid["joint_metrics"]

            aspect_col, joint_col = st.columns(2)

            with aspect_col:
                st.markdown("**Aspect Extraction — Exact Span**")
                metric_columns = st.columns(3)
                metric_columns[0].metric(
                    "Precision", f"{aspect_metrics['Precision']:.4f}"
                )
                metric_columns[1].metric(
                    "Recall", f"{aspect_metrics['Recall']:.4f}"
                )
                metric_columns[2].metric(
                    "F1", f"{aspect_metrics['F1']:.4f}"
                )

            with joint_col:
                st.markdown("**Joint Aspect + Sentiment**")
                metric_columns = st.columns(3)
                metric_columns[0].metric(
                    "Precision", f"{joint_metrics['Precision']:.4f}"
                )
                metric_columns[1].metric(
                    "Recall", f"{joint_metrics['Recall']:.4f}"
                )
                metric_columns[2].metric(
                    "F1", f"{joint_metrics['F1']:.4f}"
                )

            st.caption(
                f"Validation sentences: {hybrid['validation_sentences']} | "
                f"Gold aspects: {hybrid['gold_aspects']} | "
                f"Predicted aspects: {hybrid['predicted_aspects']} | "
                f"Matched aspects: {hybrid['matched_aspects']}"
            )

            st.metric(
                "Matched-Aspect Sentiment Accuracy",
                f"{hybrid['matched_sentiment_accuracy']:.4f}",
            )

            st.markdown("**Per-Class Joint Metrics**")
            distilbert_class_metrics = load_historical_distilbert_class_metrics(domain)

            st.dataframe(
                distilbert_class_metrics[
                    ["class", "support", "TP", "FP", "FN", "precision", "recall", "f1"]
                ].round(4),
                width="stretch",
                hide_index=True,
            )

            st.markdown("**Matched-Aspect Sentiment Confusion Matrix**")
            distilbert_confusion = load_historical_distilbert_confusion_matrix(domain)

            st.caption(
                "Rows = actual sentiment; columns = predicted sentiment. "
                "Only exact-span matched aspects are included."
            )
            st.dataframe(distilbert_confusion, width="stretch")

        except Exception as error:
            st.error(f"Unable to load historical DistilBERT results: {error}")

    st.divider()

    # SENTIMENT DIAGNOSTICS
    st.subheader("Sentiment Diagnostics")

    if domain == "laptop":
        st.caption(
            "Laptop diagnostics use out-of-fold predictions from grouped "
            "5-fold cross-validation on the training split."
        )
    else:
        st.caption(
            "Restaurant diagnostics use held-out validation predictions "
            "from the active Sentiment V0 model. This is not cross-validation."
        )

    try:
        if domain == "laptop":
            selected_diagnostic_version = st.selectbox(
                "Diagnostic Model Version",
                ["V0", "V1", "V2"],
                key="laptop_diagnostic_version",
            )

            diagnostics = calculate_sentiment_diagnostics(
                selected_diagnostic_version
            )

        else:
            diagnostics = calculate_active_sentiment_diagnostics(domain)
            st.caption(
                f"Validation samples: {len(diagnostics['predictions'])}"
            )

        diagnostic_columns = st.columns(2)

        with diagnostic_columns[0]:
            st.markdown("**Confusion Matrix**")
            st.caption("Rows = Actual labels | Columns = Predicted labels")
            st.dataframe(
                diagnostics["confusion_matrix"],
                width="stretch",
            )

        with diagnostic_columns[1]:
            st.markdown("**Classification Report**")
            st.dataframe(
                diagnostics["classification_report"].round(4),
                width="stretch",
            )

    except Exception as error:
        st.error(f"Unable to calculate sentiment diagnostics: {error}")

    if domain == "restaurant":
        st.info(
            "Historical feature experiments and grouped 5-fold "
            "cross-validation reports are currently available only "
            "for Laptop. Restaurant diagnostics above use its own "
            "held-out validation predictions."
        )

    # LAPTOP HISTORICAL EXPERIMENTS
    if domain == "laptop":
        st.divider()

        with st.expander("Historical Laptop Sentiment Experiments"):
            try:
                summary = load_experiment_summary()

                st.markdown("**Model Version Comparison**")
                st.dataframe(
                    summary.round(4),
                    width="stretch",
                    hide_index=True,
                )

                st.markdown("**Mean Macro F1 Comparison**")
                chart_data = summary.set_index("version")["mean_macro_f1"]
                st.bar_chart(chart_data)

                st.caption(
                    "Mean fold scores from grouped 5-fold cross-validation "
                    "on Laptop training data. These are not held-out "
                    "end-to-end validation scores."
                )

            except Exception as error:
                st.error(f"Unable to load Laptop experiment summary: {error}")

        with st.expander("Laptop Training Data — Fold-wise Performance"):
            try:
                fold_metrics = load_experiment_metrics()

                selected_version = st.selectbox(
                    "Sentiment Model Version",
                    ["V0", "V1", "V2"],
                    key="laptop_fold_version",
                )

                selected_folds = fold_metrics[
                    fold_metrics["version"] == selected_version
                ].sort_values("fold")

                st.line_chart(
                    selected_folds.set_index("fold")[["accuracy", "macro_f1"]]
                )

                st.dataframe(
                    selected_folds[
                        [
                            "fold",
                            "train_samples",
                            "test_samples",
                            "accuracy",
                            "macro_precision",
                            "macro_recall",
                            "macro_f1",
                        ]
                    ].round(4),
                    width="stretch",
                    hide_index=True,
                )

            except Exception as error:
                st.error(f"Unable to load Laptop fold metrics: {error}")

    st.divider()

    st.warning(
        "Conflict sentiment has limited representation in the evaluation "
        "data. Its class-specific metrics may therefore be less stable."
    )
