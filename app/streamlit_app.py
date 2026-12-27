import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.pipeline.model_loader import load_active_pipeline
from src.experiments.model_registry import get_domain_config
from app.access_control import (
    render_access_gate,
    render_sidebar_header,
    render_sidebar_footer,
    render_sidebar_navigation,
)
from app.evaluation_panel import (
    render_model_evaluation,
    render_aspect_word_cloud,
)
from app.dataset_management import render_dataset_management
from app.admin_panel import (
    render_admin_panel,
    render_admin_dashboard,
    render_training_experiments,
)

from app.batch_analysis import (
    analyze_reviews,
    detect_review_columns,
    MAX_BATCH_ROWS,
)


LABELS = ["positive", "negative", "neutral", "conflict"]


st.set_page_config(
    page_title="ABSA Research Dashboard",
    page_icon="🔍",
    layout="wide",
)

# --------------------------------------------------
# ==================================================
# MODEL EVALUATION
# ==================================================


# ==================================================


# --------------------------------------------------
# APPLICATION ACCESS AND MODEL LOADING
# --------------------------------------------------

render_sidebar_header()
application_mode = render_access_gate()

if application_mode is None:
    render_sidebar_footer()
    st.stop()

if application_mode == "admin":
    st.title("ABSA Administration")
    st.caption("CS619 | Model Training, Evaluation and Management")

    with st.sidebar.container(key="sidebar-navigation"):
        admin_page = render_sidebar_navigation(
            "Admin Navigation",
            [
                "Dashboard",
                "Model Management",
                "Dataset Management",
                "Model Evaluation",
                "Training & Experiments",
            ],
            key="admin_navigation",
        )

    render_sidebar_footer()

    if admin_page == "Dashboard":
        render_admin_dashboard()
    elif admin_page == "Model Management":
        render_admin_panel()
    elif admin_page == "Dataset Management":
        render_dataset_management()
    elif admin_page == "Model Evaluation":
        render_model_evaluation()
    elif admin_page == "Training & Experiments":
        render_training_experiments()

    st.stop()

st.title("Aspect-Based Sentiment Analysis")
st.caption(
    "CS619 | E-commerce Laptop and Restaurant Reviews | "
    "Aspect Extraction + Sentiment Classification"
)

domain_options = {
    "Laptop Reviews": "laptop",
    "Restaurant Reviews": "restaurant",
}

with st.sidebar.container(key="sidebar-navigation"):
    st.markdown("**Review Domain**")
    selected_domain_label = st.selectbox(
        "Review Domain",
        options=list(domain_options),
        key="user_review_domain",
        label_visibility="collapsed",
    )

    user_page = render_sidebar_navigation(
        "User Navigation",
        ["Single Review", "CSV Batch Analysis"],
        key="user_navigation",
    )

render_sidebar_footer()

selected_domain = domain_options[selected_domain_label]

if st.session_state.get("batch_results_domain") != selected_domain:
    st.session_state.pop("batch_review_results", None)
    st.session_state.pop("batch_aspect_results", None)
    st.session_state.pop("batch_results_text_column", None)
    st.session_state.pop("batch_results_domain", None)


SENTIMENT_COLORS = {
    "positive": ("#dcfce7", "#166534"),
    "negative": ("#fee2e2", "#991b1b"),
    "neutral": ("#f1f5f9", "#334155"),
    "conflict": ("#fef3c7", "#92400e"),
}


def render_highlighted_review(review_text: str, aspects: list[dict]) -> str:
    """Return HTML with aspect spans color-highlighted inline by sentiment."""
    import html

    sorted_aspects = sorted(
        [a for a in aspects if isinstance(a.get("from"), int) and isinstance(a.get("to"), int)],
        key=lambda a: (a["from"], a["to"]),
    )
    parts = []
    cursor = 0
    for item in sorted_aspects:
        start, end = item["from"], item["to"]
        if start < cursor or end > len(review_text):
            continue
        parts.append(html.escape(review_text[cursor:start]))
        label = str(item.get("sentiment", "neutral")).lower()
        bg, fg = SENTIMENT_COLORS.get(label, ("#f1f5f9", "#334155"))
        span_text = html.escape(review_text[start:end])
        badge = html.escape(label.capitalize())
        parts.append(
            f'<span style="background:{bg};color:{fg};padding:2px 6px;'
            f'border-radius:6px;font-weight:600;margin:0 1px;">'
            f'{span_text} <span style="font-size:0.75em;opacity:0.85;">({badge})</span></span>'
        )
        cursor = end
    parts.append(html.escape(review_text[cursor:]))
    return (
        '<div style="line-height:2.0;font-size:1.05rem;padding:12px 14px;'
        'border:1px solid rgba(148, 163, 184, 0.35);border-radius:10px;background:rgba(148, 163, 184, 0.08);">'
        + "".join(parts)
        + "</div>"
    )


def build_review_summary(aspects: list[dict]) -> str:
    """Generate a single plain-English takeaway line for a single review."""
    by_sent = {"positive": [], "negative": [], "neutral": [], "conflict": []}
    for item in aspects:
        sent = str(item.get("sentiment", "neutral")).lower()
        if sent in by_sent:
            by_sent[sent].append(item["term"])
    if by_sent["positive"] and not by_sent["negative"] and not by_sent["conflict"]:
        tone = "Overall positive review"
    elif by_sent["negative"] and not by_sent["positive"] and not by_sent["conflict"]:
        tone = "Overall negative review"
    elif by_sent["positive"] and by_sent["negative"]:
        tone = "Mixed review"
    elif by_sent["conflict"]:
        tone = "Conflicting review"
    else:
        tone = "Mostly neutral review"

    details = []
    for key in ("positive", "negative", "conflict", "neutral"):
        terms = by_sent[key]
        if terms:
            preview = ", ".join(terms[:3]) + ("..." if len(terms) > 3 else "")
            details.append(f"{len(terms)} {key} ({preview})")
    return f"**{tone}:** " + "; ".join(details) + "."


def render_batch_key_findings(aspect_results):
    """Show plain-English Top Strength, Top Complaint, and Most Divisive Aspect."""
    df = aspect_results.copy()
    df["aspect_norm"] = df["aspect"].astype(str).str.strip().str.lower()
    df["sent_norm"] = df["sentiment"].astype(str).str.strip().str.lower()

    counts = df.groupby(["aspect_norm", "sent_norm"]).size().unstack(fill_value=0)
    counts["total"] = counts.sum(axis=1)

    for col in ("positive", "negative", "neutral", "conflict"):
        if col not in counts.columns:
            counts[col] = 0

    counts["pos_pct"] = (counts["positive"] / counts["total"] * 100).round(0)
    counts["neg_pct"] = (counts["negative"] / counts["total"] * 100).round(0)
    counts["mixed_score"] = counts["conflict"] + counts[["positive", "negative"]].min(axis=1)

    st.markdown("#### Key Findings")
    c1, c2, c3 = st.columns(3)

    top_pos = counts.sort_values(["positive", "pos_pct"], ascending=False).iloc[0]
    with c1:
        with st.container(border=True):
            st.caption("TOP STRENGTH")
            st.markdown(f"**{top_pos.name.title()}**")
            st.write(f"{int(top_pos['pos_pct'])}% positive ({int(top_pos['positive'])}/{int(top_pos['total'])} mentions)")

    top_neg = counts.sort_values(["negative", "neg_pct"], ascending=False).iloc[0]
    with c2:
        with st.container(border=True):
            st.caption("TOP COMPLAINT")
            st.markdown(f"**{top_neg.name.title()}**")
            st.write(f"{int(top_neg['neg_pct'])}% negative ({int(top_neg['negative'])}/{int(top_neg['total'])} mentions)")

    top_mix = counts.sort_values(["mixed_score", "total"], ascending=False).iloc[0]
    with c3:
        with st.container(border=True):
            st.caption("MOST DIVISIVE")
            st.markdown(f"**{top_mix.name.title()}**")
            st.write(
                f"{int(top_mix['positive'])} pos / {int(top_mix['negative'])} neg / {int(top_mix['conflict'])} conflict"
            )


@st.cache_resource(show_spinner="Loading active ABSA models...")
def load_pipeline(
    domain,
    aspect_backend,
    aspect_model_path,
    sentiment_model_path,
):
    return load_active_pipeline(domain)


try:
    active_config = get_domain_config(selected_domain)
    pipeline = load_pipeline(
        selected_domain,
        active_config["aspect_backend"],
        active_config["aspect_model_path"],
        active_config["sentiment_model_path"],
    )
except Exception as error:
    st.error(
        f"No usable active model configuration is available for "
        f"{selected_domain_label}: {error}"
    )
    st.stop()

st.success(f"Active {selected_domain_label} analysis pipeline is ready.")

# ==================================================
# TAB 1: REVIEW ANALYZER
# ==================================================

if user_page == "Single Review":

    st.subheader("Review Analyzer")
    st.caption(
        "Extract product aspects and identify their associated sentiment."
    )

    with st.container(border=True):
        st.markdown("**Enter Review**")
        review = st.text_area(
            "Product review",
            placeholder=(
                "The screen is excellent, but the battery life is disappointing."
            ),
            height=150,
            key="review_input",
            label_visibility="collapsed",
        )

        analyze_clicked = st.button(
            "Analyze Review",
            type="primary",
            width="stretch",
        )

    if analyze_clicked:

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
                    st.divider()
                    st.subheader("Analysis Results")
                    st.markdown(build_review_summary(aspects))
                    st.markdown(
                        render_highlighted_review(review.strip(), aspects),
                        unsafe_allow_html=True,
                    )
                    st.write("")

                    counts = pd.Series(
                        [item["sentiment"] for item in aspects]
                    ).value_counts()

                    columns = st.columns(4)

                    for column, label in zip(columns, LABELS):
                        with column:
                            st.metric(
                                label.capitalize(),
                                int(counts.get(label, 0)),
                            )

                    tab_table, tab_cards = st.tabs(
                        ["Aspect Table", "Highlight Cards"]
                    )

                    with tab_table:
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

                    with tab_cards:
                        aspect_columns = st.columns(3)
                        for index, aspect in enumerate(aspects):
                            with aspect_columns[index % 3]:
                                with st.container(border=True):
                                    st.markdown(f"**{aspect['term']}**")
                                    st.write(
                                        aspect["sentiment"].capitalize()
                                    )
                                    st.caption(
                                        f"Characters {aspect['from']}–{aspect['to']}"
                                    )

            except Exception as error:
                st.error(f"Analysis failed: {error}")


elif user_page == "CSV Batch Analysis":

    st.subheader("CSV Batch Analysis")
    st.caption(
        "Analyze multiple product reviews using the active domain-specific ABSA pipeline."
    )

    review_domain = selected_domain_label.replace(" Reviews", "")

    with st.container(border=True):
        st.markdown("#### Upload Reviews")
        st.caption(
            f"Upload a CSV containing {review_domain.lower()} reviews. "
            "Maximum supported batch size: 500 rows."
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
                text_columns = detect_review_columns(uploaded_df)

                if not text_columns:
                    st.error(
                        "No recognized review-text column was found. "
                        "Rename your review text column to one of: "
                        "`review`, `review_text`, `sentence`, `comment`, or `feedback`."
                    )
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

                    with st.container(border=True):
                        st.markdown("#### CSV Preview")

                        preview_columns = st.columns(2)
                        preview_columns[0].metric(
                            "Uploaded Rows", len(uploaded_df)
                        )
                        preview_columns[1].metric(
                            "CSV Columns", len(uploaded_df.columns)
                        )

                        st.dataframe(
                            uploaded_df.head(5),
                            width="stretch",
                            hide_index=True,
                        )

                        if len(uploaded_df) > MAX_BATCH_ROWS:
                            st.error(
                                f"This CSV contains {len(uploaded_df)} rows. "
                                f"The maximum supported batch size is "
                                f"{MAX_BATCH_ROWS} reviews. Please upload a smaller CSV."
                            )
                        elif st.button(
                            "Analyze CSV",
                            type="primary",
                            key="analyze_csv",
                            width="stretch",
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
                                st.session_state["batch_results_domain"] = selected_domain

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

        with st.container(border=True):
            st.markdown("#### Processing Overview")

            columns = st.columns(4)
            columns[0].metric("Total Reviews", len(review_results))
            columns[1].metric("Processed", processed)
            columns[2].metric("Skipped", skipped)
            columns[3].metric("Failed", failed)

            st.metric("Total Extracted Aspects", len(aspect_results))

        st.markdown("#### Review Processing Results")
        st.dataframe(review_results, width="stretch", hide_index=True)

        st.download_button(
            "Download Review Results",
            data=review_results.to_csv(index=False).encode("utf-8"),
            file_name="batch_review_results.csv",
            mime="text/csv",
            key="download_review_results",
        )

        st.divider()
        st.markdown("#### Aspect-Level Predictions")

        if aspect_results.empty:
            st.info("No aspects were extracted from the uploaded reviews.")
        else:
            st.dataframe(aspect_results, width="stretch", hide_index=True)

            st.download_button(
                "Download Aspect Predictions",
                data=aspect_results.to_csv(index=False).encode("utf-8"),
                file_name="batch_aspect_predictions.csv",
                mime="text/csv",
                key="download_aspect_predictions",
            )

            st.divider()
            st.subheader("Aspect-Level Sentiment Analytics")
            render_batch_key_findings(aspect_results)

            with st.container(border=True):
                st.markdown("#### Sentiment Distribution")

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

                st.bar_chart(
                    sentiment_chart,
                    x="sentiment",
                    y="count",
                )

            analytics_columns = st.columns(2)

            with analytics_columns[0]:
                with st.container(border=True):
                    st.markdown("#### Aspect Frequency")

                    top_aspects = (
                        aspect_results["aspect"]
                        .str.lower()
                        .value_counts()
                        .head(15)
                        .sort_values()
                    )
                    st.bar_chart(top_aspects)

            with analytics_columns[1]:
                with st.container(border=True):
                    st.markdown("#### Aspect Word Cloud")
                    st.markdown(
                        render_aspect_word_cloud(aspect_results["aspect"]),
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        "Word size represents aspect frequency. "
                        "Only the 40 most frequent aspect terms are displayed."
                    )

            with st.container(border=True):
                st.markdown("#### Aspect-by-Sentiment Distribution")

                aspect_sentiment = pd.crosstab(
                    aspect_results["aspect"].str.lower(),
                    aspect_results["sentiment"],
                ).reindex(columns=LABELS, fill_value=0)

                st.dataframe(aspect_sentiment, width="stretch")


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption("CS619 Research Project | End User Analysis")
