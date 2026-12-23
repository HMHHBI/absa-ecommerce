from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import pandas as pd

from src.models import train_distilbert_aspect as training

from src.models.train_distilbert_aspect import (
    DEFAULT_CONFIG,
    calculate_validation_loss,
    evaluate_exact_spans,
    validate_training_config,
)


def test_validation_loss_is_weighted_by_supervised_tokens():
    class FakeModel:
        def eval(self):
            return self

        def __call__(self, input_ids, labels, attention_mask):
            return SimpleNamespace(
                loss=torch.tensor(float(input_ids[0, 0].item()))
            )

    batches = [
        {
            "input_ids": torch.tensor([[2, 0, 0]]),
            "labels": torch.tensor([[1, -100, -100]]),
            "attention_mask": torch.tensor([[1, 0, 0]]),
        },
        {
            "input_ids": torch.tensor([[4, 4, 4]]),
            "labels": torch.tensor([[1, 1, 1]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        },
    ]

    result = calculate_validation_loss(
        FakeModel(), batches, torch.device("cpu")
    )
    assert result == pytest.approx(3.5)


def test_validation_loss_rejects_batches_without_supervised_tokens():
    class FakeModel:
        def eval(self):
            return self

    batches = [{
        "input_ids": torch.tensor([[1, 2]]),
        "labels": torch.tensor([[-100, -100]]),
        "attention_mask": torch.tensor([[1, 1]]),
    }]

    with pytest.raises(ValueError, match="no supervised tokens"):
        calculate_validation_loss(
            FakeModel(), batches, torch.device("cpu")
        )


def test_exact_span_evaluation_counts_predictions():
    class FakeModel:
        def predict_sentence(self, sentence):
            if sentence == "good screen":
                return ["O", "B-ASP"]
            return ["B-ASP", "O"]

    records = [
        {
            "sentence": "good screen",
            "offsets": [(0, 4), (5, 11)],
            "labels": ["O", "B-ASP"],
        },
        {
            "sentence": "poor battery",
            "offsets": [(0, 4), (5, 12)],
            "labels": ["O", "B-ASP"],
        },
    ]

    result = evaluate_exact_spans(FakeModel(), records)

    assert result["true_positive"] == 1
    assert result["false_positive"] == 1
    assert result["false_negative"] == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1"] == 0.5
    assert len(result["predictions"]) == 2


def test_default_training_config_is_valid():
    validate_training_config(DEFAULT_CONFIG)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"epochs": 0}, "epochs"),
        ({"batch_size": 0}, "batch_size"),
        ({"gradient_accumulation_steps": 0}, "gradient_accumulation_steps"),
        ({"patience": 0}, "patience"),
        ({"max_length": 0}, "max_length"),
        ({"max_length": 513}, "512-token"),
        ({"learning_rate": 0}, "learning_rate"),
        ({"learning_rate": float("nan")}, "learning_rate"),
        ({"max_grad_norm": 0}, "max_grad_norm"),
        ({"weight_decay": -0.1}, "weight_decay"),
        ({"weight_decay": float("inf")}, "weight_decay"),
        ({"warmup_ratio": -0.1}, "warmup_ratio"),
        ({"warmup_ratio": 1.1}, "warmup_ratio"),
        ({"model_name": ""}, "model_name"),
        ({"seed": 42.5}, "seed"),
    ],
)
def test_invalid_training_config_is_rejected(overrides, message):
    config = {**DEFAULT_CONFIG, **overrides}

    with pytest.raises(ValueError, match=message):
        validate_training_config(config)


def test_training_config_accepts_boundary_values():
    config = {
        **DEFAULT_CONFIG,
        "weight_decay": 0,
        "warmup_ratio": 0,
        "max_length": 512,
    }

    validate_training_config(config)


def test_train_domain_completes_and_preserves_existing_outputs(
    tmp_path, monkeypatch
):
    record = {
        "sentence": "good screen",
        "offsets": [(0, 4), (5, 11)],
        "labels": ["O", "B-ASP"],
        "aspect_count": 1,
    }

    encoded_record = {
        "input_ids": [101, 200, 201],
        "attention_mask": [1, 1, 1],
        "labels": [-100, 0, 1],
    }

    class FakeTokenizer:
        is_fast = True
        pad_token_id = 0

        def save_pretrained(self, directory):
            Path(directory).mkdir(parents=True, exist_ok=True)
            (Path(directory) / "tokenizer.json").write_text(
                "fake tokenizer", encoding="utf-8"
            )

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, input_ids, attention_mask, labels):
            return SimpleNamespace(
                loss=(self.weight - 0.5).pow(2) + 0.1
            )

        def save_pretrained(self, directory):
            Path(directory).mkdir(parents=True, exist_ok=True)
            (Path(directory) / "fake_model.bin").write_text(
                "fake checkpoint", encoding="utf-8"
            )

    class FakeExtractor:
        def __init__(self, model_dir):
            assert Path(model_dir).is_dir()

        def predict_sentence(self, sentence):
            assert sentence == "good screen"
            return ["O", "B-ASP"]

    data_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True)

    (data_dir / "train_laptop.csv").touch()
    (data_dir / "validation_laptop.csv").touch()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        training.pd,
        "read_csv",
        lambda path: pd.DataFrame({"Sentence": ["good screen"]}),
    )
    monkeypatch.setattr(
        training,
        "prepare_bilstm_records",
        lambda dataframe: ([record], []),
    )
    monkeypatch.setattr(
        training,
        "encode_distilbert_records",
        lambda records, tokenizer, max_length: [encoded_record],
    )
    monkeypatch.setattr(
        training,
        "AutoTokenizer",
        SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: FakeTokenizer()
        ),
    )
    monkeypatch.setattr(
        training,
        "AutoModelForTokenClassification",
        SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: FakeModel()
        ),
    )
    monkeypatch.setattr(
        training,
        "DistilBERTAspectExtractor",
        FakeExtractor,
    )

    output_root = tmp_path / "training_runs"

    metadata = training.train_domain(
        domain="laptop",
        config={
            **training.DEFAULT_CONFIG,
            "epochs": 1,
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "patience": 1,
            "max_length": 16,
        },
        output_dir=output_root,
        device="cpu",
    )

    output_domain = output_root / "laptop"
    checkpoint = output_domain / "best_model"

    assert (checkpoint / "fake_model.bin").is_file()
    assert (checkpoint / "tokenizer.json").is_file()
    assert (output_domain / "metadata.json").is_file()
    assert (output_domain / "validation_predictions.csv").is_file()
    assert (output_domain / "alignment_exclusions.json").is_file()

    assert metadata["domain"] == "laptop"
    assert metadata["validation"]["best_epoch"] == 1
    assert metadata["validation"]["exact_span_metrics"]["f1"] == 1.0
    assert metadata["epochs_completed"] == 1

    # A second run must not overwrite the completed training artifacts.
    with pytest.raises(FileExistsError, match="already exists"):
        training.train_domain(
            domain="laptop",
            config={
                **training.DEFAULT_CONFIG,
                "epochs": 1,
                "batch_size": 1,
                "gradient_accumulation_steps": 1,
                "max_length": 16,
            },
            output_dir=output_root,
            device="cpu",
        )

    assert (checkpoint / "fake_model.bin").read_text() == "fake checkpoint"


def test_main_rejects_unavailable_cuda_before_creating_run(monkeypatch):
    monkeypatch.setattr(
        training,
        "parse_args",
        lambda: SimpleNamespace(device="cuda"),
    )
    monkeypatch.setattr(
        training.torch.cuda,
        "is_available",
        lambda: False,
    )

    def fail_if_run_created(**kwargs):
        pytest.fail("create_run must not be called for unavailable CUDA")

    monkeypatch.setattr(training, "create_run", fail_if_run_created)

    with pytest.raises(
        RuntimeError,
        match="CUDA was requested but is not available",
    ):
        training.main()
