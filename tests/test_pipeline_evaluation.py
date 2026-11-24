import pandas as pd
import pytest

import src.pipeline.evaluate_pipeline as evaluator


@pytest.mark.parametrize("domain", ["laptop", "restaurant"])
def test_evaluate_pipeline_uses_domain_specific_files_and_artifacts(
    domain,
    tmp_path,
    monkeypatch,
):
    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"
    processed_dir.mkdir()

    train_df = pd.DataFrame(
        {
            "Sentence": ["screen is good"],
            "from": [0],
            "to": [6],
            "polarity": ["positive"],
        }
    )

    validation_df = train_df.copy()

    train_path = processed_dir / f"train_{domain}.csv"
    validation_path = processed_dir / f"validation_{domain}.csv"

    train_df.to_csv(train_path, index=False)
    validation_df.to_csv(validation_path, index=False)

    class FakePipeline:
        def __init__(self):
            self.fitted_data = None

        def fit(self, dataframe):
            self.fitted_data = dataframe.copy()
            return self

        def predict(self, sentence):
            return {
                "sentence": sentence,
                "aspects": [
                    {
                        "term": "screen",
                        "from": 0,
                        "to": 6,
                        "sentiment": "positive",
                    }
                ],
            }

    fake_pipeline = FakePipeline()

    monkeypatch.setattr(
        evaluator,
        "PROCESSED_DIR",
        processed_dir,
    )
    monkeypatch.setattr(
        evaluator,
        "ARTIFACTS_DIR",
        artifacts_dir,
    )
    monkeypatch.setattr(
        evaluator,
        "ABSAPipeline",
        lambda: fake_pipeline,
    )

    evaluator.evaluate_pipeline(domain=domain)

    pd.testing.assert_frame_equal(
        fake_pipeline.fitted_data.reset_index(drop=True),
        train_df,
    )

    expected_files = [
        f"end_to_end_v0_{domain}_joint_class_metrics.csv",
        f"end_to_end_v0_{domain}_matched_predictions.csv",
        f"end_to_end_v0_{domain}_matched_confusion_matrix.csv",
    ]

    for filename in expected_files:
        assert (artifacts_dir / filename).is_file()

    class_metrics = pd.read_csv(
        artifacts_dir / expected_files[0]
    )
    matched_predictions = pd.read_csv(
        artifacts_dir / expected_files[1]
    )
    confusion_matrix = pd.read_csv(
        artifacts_dir / expected_files[2],
        index_col=0,
    )

    assert len(class_metrics) == 4
    assert len(matched_predictions) == 1
    assert matched_predictions.loc[0, "correct"]
    assert confusion_matrix.loc["positive", "positive"] == 1


def test_evaluate_pipeline_rejects_unsupported_domain(
    tmp_path,
    monkeypatch,
):
    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"

    monkeypatch.setattr(
        evaluator,
        "PROCESSED_DIR",
        processed_dir,
    )
    monkeypatch.setattr(
        evaluator,
        "ARTIFACTS_DIR",
        artifacts_dir,
    )

    with pytest.raises(ValueError, match="Unsupported domain"):
        evaluator.evaluate_pipeline(domain="tablet")

    assert not artifacts_dir.exists()
