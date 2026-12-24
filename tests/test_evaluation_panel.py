import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import app.evaluation_panel as evaluation_panel


@pytest.fixture
def mock_evaluation_data(monkeypatch):
    historical_calls = []

    def mock_active_metadata(domain):
        aspect_f1 = 0.7749 if domain == "laptop" else 0.7986
        accuracy = 0.7318 if domain == "laptop" else 0.7189
        macro_f1 = 0.6037 if domain == "laptop" else 0.5909
        weighted_f1 = 0.7262 if domain == "laptop" else 0.7248
        run_id = "laptop-run" if domain == "laptop" else "restaurant-run"

        return {
            "aspect_backend": "distilbert",
            "aspect_run_id": f"{domain}-aspect-run",
            "aspect_validation": {
                "exact_span_metrics": {"f1": aspect_f1},
                "aspect_count": 464 if domain == "laptop" else 712,
                "sentence_count": 297 if domain == "laptop" else 402,
            },
            "sentiment_model_family": "distilbert",
            "sentiment_model_version": "distilbert-base-uncased",
            "sentiment_run_id": run_id,
            "sentiment_validation": {
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
            },
        }

    def mock_active_diagnostics(domain):
        labels = ["positive", "negative", "neutral", "conflict"]

        confusion = pd.DataFrame(
            [
                [10, 1, 0, 0],
                [1, 9, 1, 0],
                [0, 1, 8, 0],
                [0, 0, 1, 2],
            ],
            index=labels,
            columns=labels,
        )

        report = pd.DataFrame(
            {
                "precision": [0.9, 0.8, 0.7, 0.6],
                "recall": [0.8, 0.9, 0.7, 0.5],
                "f1-score": [0.85, 0.85, 0.7, 0.55],
                "support": [11, 11, 9, 3],
            },
            index=labels,
        )

        predictions = pd.DataFrame(
            {
                "polarity": ["positive", "negative"],
                "predicted": ["positive", "negative"],
            }
        )

        return {
            "confusion_matrix": confusion,
            "classification_report": report,
            "predictions": predictions,
        }

    def mock_experiment_summary():
        historical_calls.append("summary")
        return pd.DataFrame(
            {
                "version": ["V0", "V1", "V2"],
                "mean_macro_f1": [0.48, 0.51, 0.53],
            }
        )

    def mock_experiment_metrics():
        historical_calls.append("metrics")
        return pd.DataFrame(
            {
                "version": ["V0", "V0"],
                "fold": [1, 2],
                "train_samples": [100, 100],
                "test_samples": [25, 25],
                "accuracy": [0.7, 0.72],
                "macro_precision": [0.6, 0.62],
                "macro_recall": [0.58, 0.61],
                "macro_f1": [0.59, 0.615],
            }
        )

    monkeypatch.setattr(
        evaluation_panel,
        "load_active_model_metadata",
        mock_active_metadata,
    )
    monkeypatch.setattr(
        evaluation_panel,
        "calculate_active_sentiment_diagnostics",
        mock_active_diagnostics,
    )
    monkeypatch.setattr(
        evaluation_panel,
        "load_experiment_summary",
        mock_experiment_summary,
    )
    monkeypatch.setattr(
        evaluation_panel,
        "load_experiment_metrics",
        mock_experiment_metrics,
    )

    return historical_calls


@pytest.mark.parametrize(
    (
        "domain_label",
        "expected_aspect_f1",
        "expected_accuracy",
        "expected_macro_f1",
        "expected_weighted_f1",
    ),
    [
        ("Laptop Reviews", "0.7749", "0.7318", "0.6037", "0.7262"),
        ("Restaurant Reviews", "0.7986", "0.7189", "0.5909", "0.7248"),
    ],
)
def test_active_evaluation_renders_for_both_domains(
    mock_evaluation_data,
    domain_label,
    expected_aspect_f1,
    expected_accuracy,
    expected_macro_f1,
    expected_weighted_f1,
):
    def _run_panel():
        import app.evaluation_panel as panel

        panel.render_model_evaluation()

    app = AppTest.from_function(_run_panel).run()

    assert not app.exception

    mock_evaluation_data.clear()
    domain_selector = app.selectbox(key="admin_evaluation_domain")
    domain_selector.set_value(domain_label)
    app.run()

    assert not app.exception

    metrics = {metric.label: metric.value for metric in app.metric}

    assert metrics["Backend"] == "DISTILBERT"
    assert metrics["Exact-Span F1"] == expected_aspect_f1
    assert metrics["Model"] == "DISTILBERT distilbert-base-uncased"
    assert metrics["Validation Accuracy"] == expected_accuracy
    assert metrics["Macro F1"] == expected_macro_f1
    assert metrics["Weighted F1"] == expected_weighted_f1

    captions = [caption.value for caption in app.caption]
    caption_text = " ".join(captions)

    assert "held-out validation predictions" in caption_text
    assert "active DISTILBERT sentiment model" in caption_text
    assert "This is not cross-validation." in caption_text
    assert "Validation samples: 2" in caption_text

    # Confusion matrix and classification report must both render.
    assert len(app.dataframe) >= 2

    # No obsolete active Sentiment V0 description should remain.
    rendered_text = " ".join(element.value for element in app.markdown)
    assert "active Sentiment V0 model" not in rendered_text

    if domain_label == "Laptop Reviews":
        assert "Historical Laptop Sentiment Experiments" in [
            item.label for item in app.expander
        ]
        assert mock_evaluation_data == ["summary", "metrics"]
    else:
        assert mock_evaluation_data == []
