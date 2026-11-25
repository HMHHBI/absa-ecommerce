import pytest
import torch

from src.models.distilbert_data import (
    IGNORE_INDEX,
    collate_distilbert_batch,
)


def test_collator_pads_sequences_and_labels_correctly():
    batch = [
        {
            "input_ids": [101, 200, 102],
            "attention_mask": [1, 1, 1],
            "labels": [-100, 1, -100],
        },
        {
            "input_ids": [101, 300, 301, 302, 102],
            "attention_mask": [1, 1, 1, 1, 1],
            "labels": [-100, 2, 0, 1, -100],
        },
    ]

    result = collate_distilbert_batch(batch, pad_token_id=0)

    assert result["input_ids"].tolist() == [
        [101, 200, 102, 0, 0],
        [101, 300, 301, 302, 102],
    ]
    assert result["attention_mask"].tolist() == [
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1],
    ]
    assert result["labels"].tolist() == [
        [-100, 1, -100, IGNORE_INDEX, IGNORE_INDEX],
        [-100, 2, 0, 1, -100],
    ]

    assert result["input_ids"].dtype == torch.long
    assert result["attention_mask"].dtype == torch.long
    assert result["labels"].dtype == torch.long


def test_collator_rejects_empty_batch():
    with pytest.raises(ValueError, match="Batch cannot be empty"):
        collate_distilbert_batch([], pad_token_id=0)


def test_collator_rejects_missing_pad_token():
    batch = [{
        "input_ids": [101, 102],
        "attention_mask": [1, 1],
        "labels": [-100, -100],
    }]

    with pytest.raises(ValueError, match="PAD token ID"):
        collate_distilbert_batch(batch, pad_token_id=None)


def test_collator_rejects_misaligned_sequences():
    batch = [{
        "input_ids": [101, 200, 102],
        "attention_mask": [1, 1],
        "labels": [-100, 1, -100],
    }]

    with pytest.raises(ValueError, match="must align"):
        collate_distilbert_batch(batch, pad_token_id=0)
