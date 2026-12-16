"""Admin interface for existing labelled ABSA datasets."""

import pandas as pd
import streamlit as st

from src.datasets.labelled_datasets import (
    get_dataset_pair,
    validate_dataset_pair,
)


def render_dataset_management():
    """Display and validate the existing labelled dataset pairs."""

    st.title("Dataset Management")
    st.caption(
        "Inspect, preview and validate the existing labelled datasets "
        "used by the ABSA training workflows."
    )

    domain_labels = {
        "Laptop Reviews": "laptop",
        "Restaurant Reviews": "restaurant",
    }

    selected_label = st.selectbox(
        "Dataset Domain",
        options=list(domain_labels),
        key="dataset_management_domain",
    )
    domain = domain_labels[selected_label]

    paths = get_dataset_pair(domain)
    result = validate_dataset_pair(domain)

    st.subheader("Registered Dataset Pair")

    for split in ("train", "validation"):
        item = result[split]
        path = paths[split]

        with st.container(border=True):
            st.markdown(f"**{split.title()} Dataset**")
            st.code(str(path.relative_to(path.parents[2])), language="text")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Annotations", f"{item['rows']:,}")
            col2.metric("Unique Sentences", f"{item['sentences']:,}")
            col3.metric("Missing Values", f"{item['missing_values']:,}")
            col4.metric(
                "CRF Exclusions",
                f"{item['excluded_sentences']:,}",
            )

            if item["excluded_sentences"]:
                st.warning(
                    f"{item['excluded_sentences']} sentence(s) will be "
                    "skipped during CRF BIO alignment."
                )

            if item["valid"]:
                st.success("Schema and label validation passed.")
            else:
                st.error("Dataset validation failed.")
                for error in item["errors"]:
                    st.write(f"- {error}")

            if path.is_file():
                with st.expander(f"Preview {split} data"):
                    preview = pd.read_csv(path, nrows=10)
                    st.dataframe(
                        preview,
                        width="stretch",
                        hide_index=True,
                    )

    st.subheader("Dataset Pair Validation")

    if result["valid"]:
        st.success(
            "Both datasets passed validation. "
            "No train/validation sentence overlap detected."
        )

        if st.button(
            "Select for Training",
            type="primary",
            width="stretch",
        ):
            st.session_state["selected_training_dataset"] = {
                "domain": domain,
                "train_path": str(paths["train"]),
                "validation_path": str(paths["validation"]),
            }
            st.success(f"{selected_label} dataset pair selected for training.")
    else:
        st.error("Dataset pair validation failed.")
        for error in result["errors"]:
            st.write(f"- {error}")

    selected_dataset = st.session_state.get("selected_training_dataset")

    if selected_dataset:
        st.info(
            f"Current training selection: "
            f"{selected_dataset['domain'].title()} Reviews"
        )
        st.caption(
            f"Train: {selected_dataset['train_path']}\n\n"
            f"Validation: {selected_dataset['validation_path']}"
        )
    else:
        st.warning("No dataset pair selected for training yet.")

    st.caption(
        "Source CSV files are read-only in this interface. "
        "No upload, deletion or modification is performed."
    )
