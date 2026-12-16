import pandas as pd
import pytest

from src.models.aspect_extraction_crf import (
    prepare_sentence_records,
    train_model,
    predict_sentence,
    save_crf_model,
    load_crf_model,
)


def test_crf_model_save_load_prediction_parity(tmp_path):
    train_df = pd.DataFrame([
        {
            "Sentence": "The screen is excellent.",
            "from": 4,
            "to": 10,
        },
        {
            "Sentence": "The battery is poor.",
            "from": 4,
            "to": 11,
        },
    ])

    records = prepare_sentence_records(train_df)
    model = train_model(records)

    tokens = records.iloc[0]["tokens"]
    expected = predict_sentence(model, tokens)

    checkpoint = tmp_path / "laptop" / "crf_model.joblib"
    save_crf_model(model, checkpoint)

    loaded_model = load_crf_model(checkpoint)
    actual = predict_sentence(loaded_model, tokens)

    assert checkpoint.is_file()
    assert actual == expected


def test_load_crf_model_rejects_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="CRF checkpoint not found"):
        load_crf_model(tmp_path / "missing.joblib")
