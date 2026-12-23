import pandas as pd

from src.models.aspect_extraction_crf import (
    prepare_sentence_records,
    train_model,
    predict_sentence,
    load_crf_model,
)
from src.models.evaluate_aspect_cv import extract_spans
from src.models.sentiment_baseline import (
    train_baseline,
    load_baseline,
    prepare_features,
)
from src.preprocessing.bio import tokenize_with_offsets


class ABSAPipeline:
    """
    End-to-end Aspect-Based Sentiment Analysis pipeline.

    Supported aspect extraction backends:
        crf        -> Existing CRF V3 baseline
        distilbert -> Locally trained DistilBERT NER model
        bilstm     -> Trained BiLSTM BIO tagger checkpoint

    All backends use the same Sentiment V0 classifier.
    """

    SUPPORTED_BACKENDS = {"crf", "distilbert", "bilstm"}
    SUPPORTED_SENTIMENT_BACKENDS = {"sentiment_v0", "sentiment_v1"}

    def __init__(
        self,
        aspect_backend="crf",
        aspect_model_path=None,
        sentiment_model_path=None,
        device=None,
        sentiment_backend="sentiment_v0",
    ):
        if aspect_backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported aspect backend: {aspect_backend!r}. "
                f"Choose from {sorted(self.SUPPORTED_BACKENDS)}."
            )

        if aspect_backend == "bilstm":
            if aspect_model_path is None or not str(aspect_model_path).strip():
                raise ValueError(
                    "aspect_model_path is required for the BiLSTM backend."
                )

        self.aspect_backend = aspect_backend
        self.aspect_model_path = aspect_model_path
        if sentiment_backend not in self.SUPPORTED_SENTIMENT_BACKENDS:
            raise ValueError(
                f"Unsupported sentiment backend: {sentiment_backend!r}. "
                f"Choose from {sorted(self.SUPPORTED_SENTIMENT_BACKENDS)}."
            )

        self.sentiment_backend = sentiment_backend
        self.sentiment_model_path = sentiment_model_path
        self.device = device
        self.aspect_model = None
        self.sentiment_model = None

    def load_models(self):
        """
        Load active aspect and sentiment checkpoints without training.

        Assign both models only after both checkpoints load successfully.
        """
        if not self.aspect_model_path:
            raise ValueError(
                f"An aspect checkpoint is required for {self.aspect_backend}."
            )

        if not self.sentiment_model_path:
            raise ValueError("A sentiment checkpoint is required.")

        if self.aspect_backend == "crf":
            aspect_model = load_crf_model(self.aspect_model_path)

        elif self.aspect_backend == "distilbert":
            from src.models.aspect_extraction_distilbert import (
                DistilBERTAspectExtractor,
            )

            aspect_model = DistilBERTAspectExtractor(model_dir=self.aspect_model_path)

        elif self.aspect_backend == "bilstm":
            from src.models.bilstm_aspect_extraction import (
                BiLSTMAspectExtractor,
            )

            aspect_model = BiLSTMAspectExtractor.load(
                self.aspect_model_path,
                device=self.device,
            )

        if self.sentiment_backend == "sentiment_v0":
            sentiment_model = load_baseline(self.sentiment_model_path)
        elif self.sentiment_backend == "sentiment_v1":
            import joblib
            sentiment_model = joblib.load(self.sentiment_model_path)

        self.aspect_model = aspect_model
        self.sentiment_model = sentiment_model

        return self

    def fit(self, train_df: pd.DataFrame):
        """
            Initialize the selected aspect extractor and train Sentiment V0.

            CRF:
                Trains the aspect extraction model using train_df.

            DistilBERT:
                Loads the existing local checkpoint without retraining.

            BiLSTM:
                Loads the explicitly selected trained checkpoint without
                retraining the aspect extractor.

            All backends:
                Load a saved sentiment classifier when sentiment_model_path is provided; otherwise train Sentiment V0 using train_df.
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

        if self.aspect_backend == "crf":
            sentence_records = prepare_sentence_records(train_df)
            self.aspect_model = train_model(sentence_records)

        elif self.aspect_backend == "distilbert":
            # Lazy import: CRF-only environments do not need
            # PyTorch or Transformers installed.
            from src.models.aspect_extraction_distilbert import (
                DistilBERTAspectExtractor,
            )

            self.aspect_model = DistilBERTAspectExtractor(
                model_dir=self.aspect_model_path
            ) if self.aspect_model_path else DistilBERTAspectExtractor()

        elif self.aspect_backend == "bilstm":
            # Lazy import keeps PyTorch out of the main CRF environment.
            from src.models.bilstm_aspect_extraction import (
                BiLSTMAspectExtractor,
            )

            self.aspect_model = BiLSTMAspectExtractor.load(
                self.aspect_model_path,
                device=self.device,
            )

        if self.sentiment_model_path:
            if self.sentiment_backend == "sentiment_v0":
                self.sentiment_model = load_baseline(self.sentiment_model_path)
            elif self.sentiment_backend == "sentiment_v1":
                import joblib
                self.sentiment_model = joblib.load(self.sentiment_model_path)
        else:
            if self.sentiment_backend == "sentiment_v0":
                self.sentiment_model = train_baseline(train_df)
            elif self.sentiment_backend == "sentiment_v1":
                from src.models.sentiment_v1 import train_sentiment_v1
                self.sentiment_model = train_sentiment_v1(train_df)

        return self

    def predict(self, sentence: str) -> dict:
        """
        Extract aspects and predict their sentiment.

        Gold aspect annotations are never used during prediction.
        """

        if not isinstance(sentence, str):
            raise TypeError("Sentence must be a string.")

        if not sentence.strip():
            raise ValueError("Sentence cannot be empty.")

        if self.aspect_model is None or self.sentiment_model is None:
            raise RuntimeError(
                "Pipeline has not been trained or loaded. Call fit() or load_models() before predict()."
            )

        # Preserve original character offsets for both backends.
        tokens_with_offsets = tokenize_with_offsets(sentence)

        tokens = [
            item["token"]
            for item in tokens_with_offsets
        ]

        offsets = [
            (item["start"], item["end"])
            for item in tokens_with_offsets
        ]

        # Select the aspect extraction backend.
        if self.aspect_backend == "crf":
            bio_predictions = predict_sentence(
                self.aspect_model,
                tokens,
            )
        elif self.aspect_backend == "distilbert":
            bio_predictions = self.aspect_model.predict_sentence(sentence)
        else:
            # BiLSTM consumes the same offset-aligned tokens as the CRF.
            bio_predictions = self.aspect_model.predict_sentence(tokens)

        if len(bio_predictions) != len(offsets):
            raise ValueError(
                f"{self.aspect_backend.upper()} prediction length "
                "does not match token offsets."
            )

        predicted_spans = extract_spans(
            offsets,
            bio_predictions,
        )

        if not predicted_spans:
            return {
                "sentence": sentence,
                "aspects": [],
            }

        # Sentiment V0 receives predicted aspects from either backend.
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

        if self.sentiment_backend == "sentiment_v0":
            sentiment_features = prepare_features(aspect_df)
        elif self.sentiment_backend == "sentiment_v1":
            from src.models.sentiment_v1 import prepare_features_v1
            sentiment_features = prepare_features_v1(aspect_df)

        sentiments = self.sentiment_model.predict(
            sentiment_features
        )

        if len(sentiments) != len(predicted_spans):
            raise ValueError(
                "Sentiment predictions count does not match predicted aspects."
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
