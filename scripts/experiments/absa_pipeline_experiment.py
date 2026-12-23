import pandas as pd

from src.models.aspect_extraction_crf import (
    prepare_sentence_records,
    train_model,
    predict_sentence,
)
from src.models.evaluate_aspect_cv import extract_spans
from src.models.sentiment_feature_experiment import (
    train_experimental_model,
    prepare_experimental_features,
)
from src.preprocessing.bio import tokenize_with_offsets


class ABSAPipeline:
    """
    End-to-end Aspect-Based Sentiment Analysis pipeline.

    Flow:
        Review
        -> Aspect Extraction (CRF)
        -> Aspect Span Reconstruction
        -> Aspect-Level Sentiment Classification
    """

    def __init__(self):
        self.aspect_model = None
        self.sentiment_model = None

    def fit(self, train_df: pd.DataFrame):
        """
        Train both models using the supplied training annotations.

        Required columns:
            Sentence, from, to, polarity
        """

        required_columns = {
            "Sentence",
            "from",
            "to",
            "polarity",
        }

        missing_columns = required_columns - set(train_df.columns)

        if missing_columns:
            raise ValueError(
                f"Training data is missing columns: {sorted(missing_columns)}"
            )

        if train_df.empty:
            raise ValueError("Training dataframe cannot be empty.")

        # Train aspect extraction model.
        sentence_records = prepare_sentence_records(train_df)
        self.aspect_model = train_model(sentence_records)

        # Train four-class sentiment classifier.
        self.sentiment_model = train_experimental_model(
            train_df,
            version="V1",
        )

        return self

    def predict(self, sentence: str) -> dict:
        """
        Extract aspects and predict their sentiment.

        Gold aspect annotations are not used during prediction.
        """

        if not isinstance(sentence, str):
            raise TypeError("Sentence must be a string.")

        if not sentence.strip():
            raise ValueError("Sentence cannot be empty.")

        if self.aspect_model is None or self.sentiment_model is None:
            raise RuntimeError(
                "Pipeline has not been trained. Call fit() before predict()."
            )

        # Tokenize while preserving original character offsets.
        tokens_with_offsets = tokenize_with_offsets(sentence)

        tokens = [
            item["token"]
            for item in tokens_with_offsets
        ]

        offsets = [
            (item["start"], item["end"])
            for item in tokens_with_offsets
        ]

        # Predict BIO labels.
        bio_predictions = predict_sentence(
            self.aspect_model,
            tokens,
        )

        if len(bio_predictions) != len(offsets):
            raise ValueError(
                "CRF prediction length does not match token offsets."
            )

        # Convert BIO predictions into character spans.
        predicted_spans = extract_spans(
            offsets,
            bio_predictions,
        )

        if not predicted_spans:
            return {
                "sentence": sentence,
                "aspects": [],
            }

        # Prepare sentiment input using predicted spans only.
        aspect_df = pd.DataFrame(
            [
                {
                    "Sentence": sentence,
                    "from": start,
                    "to": end,
                }
                for start, end in predicted_spans
            ]
        )

        sentiment_features = prepare_experimental_features(
            aspect_df,
            version="V1",
        )

        sentiments = self.sentiment_model.predict(
            sentiment_features
        )

        aspects = []

        for (start, end), sentiment in zip(
            predicted_spans,
            sentiments,
        ):
            aspects.append(
                {
                    "term": sentence[start:end],
                    "from": start,
                    "to": end,
                    "sentiment": str(sentiment),
                }
            )

        return {
            "sentence": sentence,
            "aspects": aspects,
        }
