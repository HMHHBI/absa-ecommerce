from pathlib import Path

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
)

from src.preprocessing.bio import tokenize_with_offsets


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "distilbert-ner"

EXPECTED_LABELS = {
    0: "O",
    1: "B-ASP",
    2: "I-ASP",
}


class DistilBERTAspectExtractor:
    """
    Local CPU inference wrapper for the trained DistilBERT NER model.

    Returns BIO labels aligned with the project's original regex tokens.
    """

    def __init__(self, model_dir=DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)

        if not self.model_dir.is_dir():
            raise FileNotFoundError(
                f"DistilBERT model directory not found: {self.model_dir}"
            )

        required_files = [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
        ]

        missing = [
            filename
            for filename in required_files
            if not (self.model_dir / filename).is_file()
        ]

        if missing:
            raise FileNotFoundError(
                f"DistilBERT model files are missing: {missing}"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            use_fast=True,
        )

        if not self.tokenizer.is_fast:
            raise ValueError(
                "DistilBERT inference requires a fast tokenizer "
                "with character offset mappings."
            )

        self.model = AutoModelForTokenClassification.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        )

        configured_labels = {
            int(index): label
            for index, label in self.model.config.id2label.items()
        }

        if configured_labels != EXPECTED_LABELS:
            raise ValueError(
                "Unexpected DistilBERT label configuration: "
                f"{configured_labels}"
            )

        self.max_length = self.model.config.max_position_embeddings

        self.device = torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

    def predict_sentence(self, sentence):
        """
        Predict BIO labels for the original regex-tokenized sentence.

        WordPiece predictions are mapped to original tokens using
        character offsets. Only the first subword determines the
        original token's BIO label.
        """

        if not isinstance(sentence, str):
            raise TypeError("Sentence must be a string.")

        if not sentence.strip():
            raise ValueError("Sentence cannot be empty.")

        original_tokens = tokenize_with_offsets(sentence)

        if not original_tokens:
            return []

        encoding = self.tokenizer(
            sentence,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=False,
            add_special_tokens=True,
        )

        offsets = encoding.pop("offset_mapping")[0].tolist()

        sequence_length = encoding["input_ids"].shape[1]

        if sequence_length > self.max_length:
            raise ValueError(
                f"Tokenized sentence length ({sequence_length}) exceeds "
                f"DistilBERT maximum length ({self.max_length}). "
                "Sentence was not truncated."
            )

        model_inputs = {
            key: value.to(self.device)
            for key, value in encoding.items()
        }

        with torch.inference_mode():
            outputs = self.model(**model_inputs)

        predicted_ids = (
            outputs.logits[0]
            .argmax(dim=-1)
            .tolist()
        )

        predictions = []

        for token in original_tokens:
            token_start = token["start"]
            token_end = token["end"]

            overlapping_subwords = [
                index
                for index, (subword_start, subword_end) in enumerate(offsets)
                if subword_start < subword_end
                and subword_start < token_end
                and subword_end > token_start
            ]

            if not overlapping_subwords:
                raise ValueError(
                    "Unable to align DistilBERT subwords with original "
                    f"token {token['token']!r} at "
                    f"({token_start}, {token_end})."
                )

            first_subword_index = overlapping_subwords[0]

            label_id = predicted_ids[first_subword_index]

            predictions.append(
                self.model.config.id2label[label_id]
            )

        if len(predictions) != len(original_tokens):
            raise ValueError(
                "DistilBERT BIO prediction count does not match "
                "the original token count."
            )

        return predictions
