import pytest

from src.models.bilstm_aspect_extraction import (
    BiLSTMAspectExtractor,
    build_vocabulary,
    validate_records,
)


@pytest.fixture
def records():
    return [
        {
            "sentence": "The screen is excellent",
            "tokens": ["The", "screen", "is", "excellent"],
            "offsets": [(0, 3), (4, 10), (11, 13), (14, 23)],
            "labels": ["O", "B-ASP", "O", "O"],
        },
        {
            "sentence": "Battery life is poor",
            "tokens": ["Battery", "life", "is", "poor"],
            "offsets": [(0, 7), (8, 12), (13, 15), (16, 20)],
            "labels": ["B-ASP", "I-ASP", "O", "O"],
        },
        {
            "sentence": "The keyboard feels good",
            "tokens": ["The", "keyboard", "feels", "good"],
            "offsets": [(0, 3), (4, 12), (13, 18), (19, 23)],
            "labels": ["O", "B-ASP", "O", "O"],
        },
    ]


@pytest.fixture
def small_config():
    return {
        "embedding_dim": 16,
        "hidden_dim": 16,
        "epochs": 2,
        "batch_size": 2,
        "patience": 2,
        "seed": 42,
    }


def test_vocabulary_contains_padding_and_unknown_tokens(records):
    vocabulary = build_vocabulary(records)

    assert vocabulary["<PAD>"] == 0
    assert vocabulary["<UNK>"] == 1
    assert "screen" in vocabulary


def test_vocabulary_is_built_only_from_supplied_records(records):
    vocabulary = build_vocabulary(records[:1])

    assert "screen" in vocabulary
    assert "battery" not in vocabulary


def test_validation_rejects_empty_records():
    with pytest.raises(ValueError, match="cannot be empty"):
        validate_records([])


def test_validation_rejects_token_label_length_mismatch():
    invalid = [
        {
            "tokens": ["screen", "works"],
            "labels": ["B-ASP"],
        }
    ]

    with pytest.raises(ValueError, match="length mismatch"):
        validate_records(invalid)


def test_validation_rejects_unknown_bio_label():
    invalid = [
        {
            "tokens": ["screen"],
            "labels": ["UNKNOWN"],
        }
    ]

    with pytest.raises(ValueError, match="Unsupported BIO labels"):
        validate_records(invalid)


def test_prediction_requires_training():
    model = BiLSTMAspectExtractor(device="cpu")

    with pytest.raises(RuntimeError, match="not been trained"):
        model.predict_sentence(["screen"])


def test_training_prediction_and_checkpoint_round_trip(
    records,
    small_config,
    tmp_path,
):
    model = BiLSTMAspectExtractor(
        config=small_config,
        device="cpu",
    )

    model.fit(records, validation_records=records)

    tokens = ["The", "screen", "works"]
    predictions = model.predict_sentence(tokens)

    assert len(predictions) == len(tokens)
    assert set(predictions).issubset({"O", "B-ASP", "I-ASP"})

    checkpoint = tmp_path / "bilstm.pt"
    model.save(checkpoint)

    loaded = BiLSTMAspectExtractor.load(
        checkpoint,
        device="cpu",
    )

    assert loaded.predict_sentence(tokens) == predictions


def test_prediction_handles_unknown_tokens(records, small_config):
    model = BiLSTMAspectExtractor(
        config=small_config,
        device="cpu",
    )
    model.fit(records)

    predictions = model.predict_sentence(
        ["unseenword", "screen"]
    )

    assert len(predictions) == 2


def test_prediction_rejects_invalid_tokens(records, small_config):
    model = BiLSTMAspectExtractor(
        config=small_config,
        device="cpu",
    )
    model.fit(records)

    with pytest.raises(ValueError, match="non-empty strings"):
        model.predict_sentence(["screen", ""])
