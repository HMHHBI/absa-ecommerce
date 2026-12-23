import pandas as pd
import pytest

from app.batch_analysis import (
    analyze_reviews,
    detect_review_columns,
    MAX_BATCH_ROWS,
)


class FakePipeline:
    def predict(self, sentence):
        if sentence == "trigger failure":
            raise RuntimeError("Mock prediction failure")

        if sentence == "No aspect here.":
            return {"sentence": sentence, "aspects": []}

        if sentence == "Good screen and battery.":
            return {
                "sentence": sentence,
                "aspects": [
                    {
                        "term": "screen",
                        "from": 5,
                        "to": 11,
                        "sentiment": "positive",
                    },
                    {
                        "term": "battery",
                        "from": 16,
                        "to": 23,
                        "sentiment": "positive",
                    },
                ],
            }

        return {
            "sentence": sentence,
            "aspects": [
                {
                    "term": "keyboard",
                    "from": 4,
                    "to": 12,
                    "sentiment": "negative",
                }
            ],
        }


def test_analyze_reviews_returns_review_and_aspect_results():
    df = pd.DataFrame({
        "review": [
            "Good screen and battery.",
            "No aspect here.",
        ]
    })

    reviews, aspects = analyze_reviews(FakePipeline(), df, "review")

    assert len(reviews) == 2
    assert len(aspects) == 2
    assert reviews["status"].tolist() == ["Processed", "Processed"]
    assert reviews["aspect_count"].tolist() == [2, 0]
    assert aspects["aspect"].tolist() == ["screen", "battery"]


def test_analyze_reviews_skips_empty_rows():
    df = pd.DataFrame({
        "review": ["Good keyboard.", "", None, "   "]
    })

    reviews, aspects = analyze_reviews(FakePipeline(), df, "review")

    assert len(reviews) == 4
    assert reviews["status"].iloc[0] == "Processed"
    assert reviews["status"].iloc[1:] .eq("Skipped: empty review").all()
    assert len(aspects) == 1


def test_analyze_reviews_continues_after_prediction_failure():
    df = pd.DataFrame({
        "review": [
            "Good keyboard.",
            "trigger failure",
            "Good screen and battery.",
        ]
    })

    reviews, aspects = analyze_reviews(FakePipeline(), df, "review")

    assert reviews["status"].iloc[0] == "Processed"
    assert reviews["status"].iloc[1].startswith("Failed:")
    assert reviews["status"].iloc[2] == "Processed"
    assert len(aspects) == 3


def test_analyze_reviews_rejects_non_dataframe():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        analyze_reviews(FakePipeline(), ["Good screen"], "review")


def test_analyze_reviews_rejects_empty_dataframe():
    df = pd.DataFrame(columns=["review"])

    with pytest.raises(ValueError, match="no review rows"):
        analyze_reviews(FakePipeline(), df, "review")


def test_analyze_reviews_rejects_missing_text_column():
    df = pd.DataFrame({"description": ["Good screen."]})

    with pytest.raises(ValueError, match="Review column not found"):
        analyze_reviews(FakePipeline(), df, "review")


def test_analyze_reviews_rejects_non_text_values():
    df = pd.DataFrame({"review": ["Good screen.", 123]})

    with pytest.raises(TypeError, match="must contain text"):
        analyze_reviews(FakePipeline(), df, "review")


def test_analyze_reviews_enforces_batch_limit():
    df = pd.DataFrame({
        "review": ["Good screen."] * (MAX_BATCH_ROWS + 1)
    })

    with pytest.raises(ValueError, match="Maximum supported rows"):
        analyze_reviews(FakePipeline(), df, "review")


@pytest.mark.parametrize(
    "columns, expected",
    [
        ({"review": ["Good laptop."]}, ["review"]),
        ({"Review": ["Good laptop."]}, ["Review"]),
        ({"review_text": ["Good laptop."]}, ["review_text"]),
        ({"sentence": ["Good laptop."]}, ["sentence"]),
        ({"comment": ["Good laptop."]}, ["comment"]),
        ({"feedback": ["Good laptop."]}, ["feedback"]),
        (
            {
                "product": ["Dell Laptop"],
                "category": ["Electronics"],
            },
            [],
        ),
    ],
)
def test_detect_review_columns(columns, expected):
    dataframe = pd.DataFrame(columns)

    assert detect_review_columns(dataframe) == expected


def test_analyze_reviews_discards_partial_aspects_when_row_fails():
    class MalformedPipeline:
        def predict(self, sentence):
            if sentence == "malformed review":
                return {
                    "aspects": [
                        {
                            "term": "screen",
                            "sentiment": "positive",
                            "from": 0,
                            "to": 6,
                        },
                        {
                            # Missing required "term" field.
                            "sentiment": "negative",
                            "from": 11,
                            "to": 18,
                        },
                    ]
                }

            return {
                "aspects": [
                    {
                        "term": "battery",
                        "sentiment": "positive",
                        "from": 0,
                        "to": 7,
                    }
                ]
            }

    dataframe = pd.DataFrame({"review": ["malformed review", "valid review"]})

    reviews, aspects = analyze_reviews(
        MalformedPipeline(),
        dataframe,
        "review",
    )

    # Exactly one result must exist for each input row.
    assert len(reviews) == 2
    assert reviews["row_number"].tolist() == [1, 2]

    # The malformed row must be failed, not both processed and failed.
    assert reviews["status"].iloc[0].startswith("Failed:")
    assert reviews["status"].iloc[1] == "Processed"

    # No partial aspect from the failed row may leak into the results.
    assert aspects["row_number"].tolist() == [2]
    assert aspects["aspect"].tolist() == ["battery"]
