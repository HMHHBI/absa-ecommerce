import hashlib
import sys
from pathlib import Path
from collections import Counter
from html import escape

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.pipeline.absa_pipeline import ABSAPipeline

from app.batch_analysis import analyze_reviews

from app.evaluation_data import (
    BASELINE_METRICS,
    DISTILBERT_METRICS,
    load_distilbert_class_metrics,
    load_distilbert_confusion_matrix,
    load_experiment_summary,
    load_experiment_metrics,
    calculate_sentiment_diagnostics,
    load_end_to_end_class_metrics,
    load_end_to_end_confusion_matrix,
)

TRAIN_DATA = PROJECT_ROOT / "data" / "processed" / "train_laptop.csv"

LABELS = ["positive", "negative", "neutral", "conflict"]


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


st.set_page_config(
    page_title="ABSA Research Dashboard",
    page_icon="🔍",
    layout="wide",
)

st.title("Aspect-Based Sentiment Analysis")
st.caption(
    "CS619 | E-commerce Laptop Reviews | "
    "Aspect Extraction + Sentiment Classification"
)


# --------------------------------------------------
# MODEL SELECTION AND LOADING
# --------------------------------------------------

MODEL_OPTIONS = {
    "CRF V3 + Sentiment V0 (Baseline)": "crf",
    "DistilBERT + Sentiment V0 (Experimental)": "distilbert",
}

selected_model = st.selectbox(
    "Aspect Extraction Backend",
    options=list(MODEL_OPTIONS),
    index=0,
    help=(
        "CRF V3 is the evaluated project baseline. "
        "DistilBERT is an experimental alternative."
    ),
)

aspect_backend = MODEL_OPTIONS[selected_model]


@st.cache_resource(show_spinner="Loading and preparing selected ABSA models...")
def load_pipeline(aspect_backend):
    if not TRAIN_DATA.exists():
        raise FileNotFoundError(f"Training dataset not found: {TRAIN_DATA}")

    train_df = pd.read_csv(TRAIN_DATA)

    pipeline = ABSAPipeline(aspect_backend=aspect_backend)
    pipeline.fit(train_df)

    return pipeline


try:
    pipeline = load_pipeline(aspect_backend)
except Exception as error:
    st.error(f"Unable to load the selected ABSA pipeline: {error}")
    st.stop()


st.success(f"{selected_model} pipeline is ready.")

if aspect_backend == "distilbert":
    st.warning(
        "Experimental backend: DistilBERT performs aspect extraction, "
        "while Sentiment V0 performs sentiment classification. "
        "Its results are not represented by the recorded baseline metrics."
    )

analyzer_tab, batch_tab, evaluation_tab = st.tabs(
    ["Single Review", "CSV Batch Analysis", "Model Evaluation"]
)


# ==================================================
# TAB 1: REVIEW ANALYZER
# ==================================================

with analyzer_tab:

    st.subheader("Analyze a Product Review")

    review = st.text_area(
        "Enter a laptop product review",
        placeholder=(
            "The screen is excellent, " "but the battery life is disappointing."
        ),
        height=130,
        key="review_input",
    )

    if st.button("Analyze Review", type="primary"):

        if not review.strip():
            st.warning("Please enter a review before analysis.")

        else:
            try:
                with st.spinner("Analyzing review..."):
                    result = pipeline.predict(review.strip())

                aspects = result["aspects"]

                if not aspects:
                    st.info("No aspect terms were detected in this review.")

                else:
                    st.subheader("Analysis Results")

                    counts = pd.Series(
                        [item["sentiment"] for item in aspects]
                    ).value_counts()

                    columns = st.columns(4)

                    for column, label in zip(columns, LABELS):
                        column.metric(
                            label.capitalize(),
                            int(counts.get(label, 0)),
                        )

                    results_df = pd.DataFrame(aspects).rename(
                        columns={
                            "term": "Aspect",
                            "from": "Start Offset",
                            "to": "End Offset",
                            "sentiment": "Sentiment",
                        }
                    )

                    st.dataframe(
                        results_df,
                        width="stretch",
                        hide_index=True,
                    )

                    st.subheader("Aspect-Level Review")

                    for aspect in aspects:
                        with st.container(border=True):
                            st.markdown(f"**{aspect['term']}**")
                            st.write(
                                f"Sentiment: " f"{aspect['sentiment'].capitalize()}"
                            )
                            st.caption(
                                f"Character offsets: "
                                f"{aspect['from']}–{aspect['to']}"
                            )

            except Exception as error:
                st.error(f"Analysis failed: {error}")


# ==================================================
# TAB 2: CSV BATCH ANALYSIS
# ==================================================

with batch_tab:

    st.subheader("Analyze Multiple Product Reviews")

    st.caption(
        "Upload a CSV containing laptop reviews. "
        "The existing trained ABSA pipeline will process each review."
    )

    uploaded_file = st.file_uploader(
        "Upload reviews CSV",
        type=["csv"],
        help="Maximum supported batch size: 500 review rows.",
        key="batch_csv_upload",
    )

    if uploaded_file is not None:
        upload_fingerprint = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        if (
            st.session_state.get("batch_upload_fingerprint")
            != upload_fingerprint
        ):
            st.session_state.pop("batch_review_results", None)
            st.session_state.pop("batch_aspect_results", None)
            st.session_state.pop("batch_results_text_column", None)

            st.session_state["batch_upload_fingerprint"] = (
                upload_fingerprint
            )
    else:
        st.session_state.pop("batch_upload_fingerprint", None)
        st.session_state.pop("batch_review_results", None)
        st.session_state.pop("batch_aspect_results", None)
        st.session_state.pop("batch_results_text_column", None)

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)

            if uploaded_df.empty:
                st.error("The uploaded CSV contains no review rows.")
            else:
                text_columns = [
                    column
                    for column in uploaded_df.columns
                    if pd.api.types.is_string_dtype(uploaded_df[column].dtype)
                ]

                if not text_columns:
                    st.error("No text columns were detected in the CSV.")
                else:
                    selected_column = st.selectbox(
                        "Select the review-text column",
                        text_columns,
                        key="batch_text_column",
                    )

                    if (
                        "batch_results_text_column" in st.session_state
                        and st.session_state["batch_results_text_column"]
                        != selected_column
                    ):
                        st.session_state.pop("batch_review_results", None)
                        st.session_state.pop("batch_aspect_results", None)
                        st.session_state.pop("batch_results_text_column", None)

                    st.write(
                        f"Uploaded rows: **{len(uploaded_df)}** | "
                        f"Columns: **{len(uploaded_df.columns)}**"
                    )

                    st.dataframe(
                        uploaded_df.head(5),
                        width="stretch",
                        hide_index=True,
                    )

                    if st.button(
                        "Analyze CSV",
                        type="primary",
                        key="analyze_csv",
                    ):
                        try:
                            with st.spinner(
                                f"Analyzing {len(uploaded_df)} reviews..."
                            ):
                                review_results, aspect_results = analyze_reviews(
                                    pipeline,
                                    uploaded_df,
                                    selected_column,
                                )

                            st.session_state["batch_review_results"] = review_results
                            st.session_state["batch_aspect_results"] = aspect_results
                            st.session_state["batch_results_text_column"] = (
                                selected_column
                            )

                        except Exception as error:
                            st.error(f"Batch analysis failed: {error}")

        except Exception as error:
            st.error(f"Unable to read uploaded CSV: {error}")

    if "batch_review_results" in st.session_state:
        review_results = st.session_state["batch_review_results"]
        aspect_results = st.session_state["batch_aspect_results"]

        st.divider()
        st.subheader("Batch Analysis Results")

        processed = int(review_results["status"].eq("Processed").sum())
        skipped = int(review_results["status"].str.startswith("Skipped:").sum())
        failed = int(review_results["status"].str.startswith("Failed:").sum())

        columns = st.columns(4)
        columns[0].metric("Total Reviews", len(review_results))
        columns[1].metric("Processed", processed)
        columns[2].metric("Skipped", skipped)
        columns[3].metric("Failed", failed)

        st.metric("Total Extracted Aspects", len(aspect_results))

        st.markdown("**Review Processing Results**")
        st.dataframe(review_results, width="stretch", hide_index=True)

        st.download_button(
            "Download Review Results",
            data=review_results.to_csv(index=False).encode("utf-8"),
            file_name="batch_review_results.csv",
            mime="text/csv",
        )

        st.markdown("**Aspect-Level Predictions**")

        if aspect_results.empty:
            st.info("No aspects were extracted from the uploaded reviews.")
        else:
            st.dataframe(aspect_results, width="stretch", hide_index=True)

            st.download_button(
                "Download Aspect Predictions",
                data=aspect_results.to_csv(index=False).encode("utf-8"),
                file_name="batch_aspect_predictions.csv",
                mime="text/csv",
            )

            st.divider()
            st.subheader("Aspect-Level Sentiment Analytics")

            sentiment_counts = (
                aspect_results["sentiment"]
                .value_counts()
                .reindex(LABELS, fill_value=0)
            )

            sentiment_chart = (
                sentiment_counts
                .rename_axis("sentiment")
                .reset_index(name="count")
            )

            st.markdown("**Sentiment Distribution**")
            st.bar_chart(
                sentiment_chart,
                x="sentiment",
                y="count",
            )

            st.markdown("**Aspect Frequency**")

            top_aspects = (
                aspect_results["aspect"]
                .str.lower()
                .value_counts()
                .head(15)
                .sort_values()
            )
            st.bar_chart(top_aspects)

            st.markdown("**Aspect Word Cloud**")
            st.markdown(
                render_aspect_word_cloud(aspect_results["aspect"]),
                unsafe_allow_html=True,
            )
            st.caption(
                "Word size represents aspect frequency in the uploaded reviews. "
                "Only the 40 most frequent aspect terms are displayed."
            )

            st.markdown("**Aspect-by-Sentiment Distribution**")

            aspect_sentiment = pd.crosstab(
                aspect_results["aspect"].str.lower(),
                aspect_results["sentiment"],
            ).reindex(columns=LABELS, fill_value=0)

            st.dataframe(aspect_sentiment, width="stretch")


# ==================================================
# TAB 2: MODEL EVALUATION
# ==================================================

with evaluation_tab:

    st.header("Model Evaluation")

    st.caption(
        "This tab presents the recorded CRF baseline and the separate "
        "DistilBERT experimental evaluation. These are fixed validation "
        "results; switching the inference backend does not recalculate them."
    )

    # ----------------------------------------------
    # END-TO-END BASELINE
    # ----------------------------------------------

    st.subheader("Selected End-to-End Baseline")

    aspect_metrics = BASELINE_METRICS["aspect"]
    joint_metrics = BASELINE_METRICS["joint"]

    st.markdown("**Aspect Extraction — Exact Span**")

    col1, col2, col3 = st.columns(3)

    col1.metric("Precision", f"{aspect_metrics['precision']:.4f}")
    col2.metric("Recall", f"{aspect_metrics['recall']:.4f}")
    col3.metric("F1 Score", f"{aspect_metrics['f1']:.4f}")

    st.markdown("**Joint Aspect + Sentiment — Exact Match**")

    col1, col2, col3 = st.columns(3)

    col1.metric("Precision", f"{joint_metrics['precision']:.4f}")
    col2.metric("Recall", f"{joint_metrics['recall']:.4f}")
    col3.metric("F1 Score", f"{joint_metrics['f1']:.4f}")

    st.caption(
        f"Validation sentences: "
        f"{BASELINE_METRICS['validation_sentences']} | "
        f"Gold aspects: {BASELINE_METRICS['gold_aspects']} | "
        f"Predicted aspects: {BASELINE_METRICS['predicted_aspects']} | "
        f"Correct joint predictions: "
        f"{BASELINE_METRICS['correct_joint_predictions']}"
    )

    st.info(
        "V0 is the selected integrated baseline. "
        "Joint exact match requires both the aspect boundaries "
        "and sentiment label to be correct."
    )

    # ----------------------------------------------
    # CRF VS DISTILBERT BACKEND COMPARISON
    # ----------------------------------------------

    st.divider()
    st.subheader("End-to-End Backend Comparison")

    comparison_rows = []

    for metric_group, metric_label in (
        ("aspect", "Aspect Extraction"),
        ("joint", "Joint Aspect + Sentiment"),
    ):
        for metric_name in ("precision", "recall", "f1"):
            crf_value = BASELINE_METRICS[metric_group][metric_name]
            distilbert_value = DISTILBERT_METRICS[metric_group][metric_name]

            comparison_rows.append({
                "Evaluation": metric_label,
                "Metric": metric_name.capitalize(),
                "CRF V3 + Sentiment V0": crf_value,
                "DistilBERT + Sentiment V0": distilbert_value,
                "Difference": round(distilbert_value - crf_value, 4),
            })

    comparison_df = pd.DataFrame(comparison_rows)

    st.dataframe(
        comparison_df,
        width="stretch",
        hide_index=True,
        column_config={
            "CRF V3 + Sentiment V0": st.column_config.NumberColumn(format="%.4f"),
            "DistilBERT + Sentiment V0": st.column_config.NumberColumn(format="%.4f"),
            "Difference": st.column_config.NumberColumn(format="%+.4f"),
        },
    )

    st.markdown("**Aspect Extraction F1**")
    st.bar_chart(pd.DataFrame({
        "Backend": ["CRF V3", "DistilBERT"],
        "F1": [
            BASELINE_METRICS["aspect"]["f1"],
            DISTILBERT_METRICS["aspect"]["f1"],
        ],
    }).set_index("Backend"))

    st.markdown("**Joint Aspect + Sentiment F1**")
    st.bar_chart(pd.DataFrame({
        "Backend": ["CRF V3", "DistilBERT"],
        "F1": [
            BASELINE_METRICS["joint"]["f1"],
            DISTILBERT_METRICS["joint"]["f1"],
        ],
    }).set_index("Backend"))

    st.caption(
        "Both backends were evaluated on the same 297 validation sentences "
        "(464 gold aspects). This validation set was reused during model "
        "experimentation and is not an untouched independent test set."
    )

    st.info(
        "DistilBERT achieved higher aspect recall (+0.0712), but lower "
        "aspect precision (-0.0834) and lower joint F1 (-0.0157). "
        "CRF V3 + Sentiment V0 therefore remains the selected baseline."
    )

    # ----------------------------------------------
    # DISTILBERT PER-CLASS JOINT VALIDATION
    # ----------------------------------------------

    st.subheader("DistilBERT Per-Class Joint Validation")

    st.caption(
        "These are joint aspect-and-sentiment metrics. Per-class support "
        "counts refer to all 464 gold aspect-sentiment pairs."
    )

    distilbert_class_metrics = load_distilbert_class_metrics()

    st.dataframe(
        distilbert_class_metrics[
            ["class", "support", "TP", "FP", "FN", "precision", "recall", "f1"]
        ].round(4),
        width="stretch",
        hide_index=True,
    )

    st.markdown("**DistilBERT Per-Class Joint F1**")
    st.bar_chart(distilbert_class_metrics.set_index("class")["f1"])

    st.markdown("**DistilBERT Matched-Aspect Sentiment Confusion Matrix**")

    st.caption(
        "Rows = actual sentiment; columns = predicted sentiment. This matrix "
        "contains only 351 aspects whose predicted boundaries exactly match "
        "the gold boundaries. It excludes aspect extraction errors. "
        "Matched-aspect sentiment accuracy: 0.6439 (226/351); this is "
        "conditional accuracy, not end-to-end pipeline accuracy."
    )

    st.dataframe(
        load_distilbert_confusion_matrix(),
        width="stretch",
    )

    st.divider()

    # ----------------------------------------------
    # END-TO-END PER-CLASS VALIDATION
    # ----------------------------------------------

    st.subheader("End-to-End Per-Class Validation")

    st.caption(
        "Validation metrics require both exact aspect boundaries "
        "and the correct sentiment label."
    )

    try:
        joint_class_metrics = load_end_to_end_class_metrics()

        st.dataframe(
            joint_class_metrics[
                [
                    "class",
                    "support",
                    "TP",
                    "FP",
                    "FN",
                    "precision",
                    "recall",
                    "f1",
                ]
            ].round(4),
            width="stretch",
            hide_index=True,
        )

        st.markdown("**Per-Class Joint F1**")

        st.bar_chart(joint_class_metrics.set_index("class")["f1"])

        st.markdown("**Matched-Aspect Sentiment Confusion Matrix**")

        st.caption(
            "This matrix uses only 318 validation aspects "
            "whose predicted spans exactly match gold spans. "
            "It does not include aspect extraction errors."
        )

        matched_matrix = load_end_to_end_confusion_matrix()

        st.dataframe(
            matched_matrix,
            width="stretch",
        )

    except Exception as error:
        st.error(f"Unable to load end-to-end validation results: {error}")

    st.divider()

    # ----------------------------------------------
    # SENTIMENT FEATURE EXPERIMENTS
    # ----------------------------------------------

    st.subheader("Sentiment Model Comparison")

    try:
        summary = load_experiment_summary()

        st.dataframe(
            summary.round(4),
            width="stretch",
            hide_index=True,
        )

        chart_data = summary.set_index("version")["mean_macro_f1"]

        st.markdown("**Mean Macro F1 Comparison**")
        st.bar_chart(chart_data)

        st.caption(
            "These are mean fold scores from grouped 5-fold "
            "cross-validation on training data. They are not "
            "end-to-end validation scores."
        )

    except Exception as error:
        st.error(f"Unable to load experiment summary: {error}")

    st.divider()

    # ----------------------------------------------
    # FOLD-WISE PERFORMANCE
    # ----------------------------------------------

    st.subheader("Fold-wise Performance")

    try:
        fold_metrics = load_experiment_metrics()

        selected_version = st.selectbox(
            "Select sentiment model version",
            ["V0", "V1", "V2"],
        )

        selected_folds = fold_metrics[
            fold_metrics["version"] == selected_version
        ].sort_values("fold")

        st.line_chart(selected_folds.set_index("fold")[["accuracy", "macro_f1"]])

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
        st.error(f"Unable to load fold metrics: {error}")

    st.divider()

    # ----------------------------------------------
    # SENTIMENT CONFUSION MATRIX
    # ----------------------------------------------

    st.subheader("Sentiment Confusion Matrix")

    st.caption(
        "Out-of-fold predictions from grouped 5-fold "
        "cross-validation on the training split."
    )

    try:
        selected_diagnostic_version = st.selectbox(
            "Select diagnostic model",
            ["V0", "V1", "V2"],
        )

        diagnostics = calculate_sentiment_diagnostics(selected_diagnostic_version)

        st.markdown("**Rows = Actual labels | Columns = Predicted labels**")

        st.dataframe(
            diagnostics["confusion_matrix"],
            width="stretch",
        )

        st.markdown("**Classification Report**")

        st.dataframe(
            diagnostics["classification_report"].round(4),
            width="stretch",
        )

    except Exception as error:
        st.error(f"Unable to calculate diagnostics: {error}")

    st.warning(
        "Conflict sentiment has limited training representation. "
        "Its evaluation metrics are therefore less stable."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(f"CS619 Research Project | Selected models: {selected_model}")
