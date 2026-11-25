"""WordPiece alignment utilities for DistilBERT aspect extraction."""

LABEL2ID = {
    "O": 0,
    "B-ASP": 1,
    "I-ASP": 2,
}

IGNORE_INDEX = -100


def encode_distilbert_records(records, tokenizer, max_length=512):
    """
    Align project BIO labels with DistilBERT WordPiece tokens.

    Only the first subword of each original token receives its BIO label.
    Continuation subwords and special tokens receive IGNORE_INDEX.
    """
    if not records:
        raise ValueError("records cannot be empty")

    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("A fast tokenizer with offset mappings is required")

    if max_length <= 0:
        raise ValueError("max_length must be positive")

    encoded_records = []

    for record in records:
        sentence = record["sentence"]
        offsets = record["offsets"]
        bio_labels = record["labels"]

        if len(offsets) != len(bio_labels):
            raise ValueError(
                "Original token offsets and BIO labels have different lengths"
            )

        unknown_labels = set(bio_labels) - set(LABEL2ID)
        if unknown_labels:
            raise ValueError(f"Unknown BIO labels: {sorted(unknown_labels)}")

        encoding = tokenizer(
            sentence,
            return_offsets_mapping=True,
            truncation=False,
            add_special_tokens=True,
        )

        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        wordpiece_offsets = encoding["offset_mapping"]

        if len(input_ids) > max_length:
            raise ValueError(
                f"Sentence exceeds DistilBERT maximum length: "
                f"{len(input_ids)} > {max_length}"
            )

        if not (
            len(input_ids)
            == len(attention_mask)
            == len(wordpiece_offsets)
        ):
            raise ValueError("Tokenizer returned inconsistent sequence lengths")

        aligned_labels = [IGNORE_INDEX] * len(input_ids)
        assigned_positions = set()

        for (token_start, token_end), bio_label in zip(
            offsets, bio_labels
        ):
            overlapping = [
                index
                for index, (piece_start, piece_end) in enumerate(
                    wordpiece_offsets
                )
                if piece_start < piece_end
                and piece_start < token_end
                and piece_end > token_start
            ]

            if not overlapping:
                raise ValueError(
                    f"Unable to align original token span "
                    f"({token_start}, {token_end}) with WordPieces"
                )

            first_position = overlapping[0]

            if first_position in assigned_positions:
                raise ValueError(
                    "Multiple original tokens map to the same first WordPiece"
                )

            aligned_labels[first_position] = LABEL2ID[bio_label]
            assigned_positions.add(first_position)

        encoded_records.append({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": aligned_labels,
        })

    return encoded_records



def collate_distilbert_batch(batch, pad_token_id):
    """Dynamically pad a batch and return PyTorch tensors."""
    import torch

    if not batch:
        raise ValueError("Batch cannot be empty")

    if pad_token_id is None:
        raise ValueError("Tokenizer must define a PAD token ID")

    max_length = max(len(item["input_ids"]) for item in batch)

    input_ids = []
    attention_masks = []
    labels = []

    for item in batch:
        ids = item["input_ids"]
        mask = item["attention_mask"]
        targets = item["labels"]

        if not (len(ids) == len(mask) == len(targets)):
            raise ValueError("Input IDs, attention mask and labels must align")

        padding = max_length - len(ids)

        input_ids.append(ids + [pad_token_id] * padding)
        attention_masks.append(mask + [0] * padding)
        labels.append(targets + [IGNORE_INDEX] * padding)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
