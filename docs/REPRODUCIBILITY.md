# ABSA Project - Reproducibility Guide

## 1. Scope

This guide documents the local development environment, dependency installation, model training, active-model evaluation, and application execution for the Laptop and Restaurant ABSA system.

The project supports three aspect extraction backends:

- CRF
- BiLSTM
- DistilBERT

All three backends use the Sentiment V0 classifier.

Run commands from the repository root.

## 2. Requirements

Verified local environment:

| Component | Version |
|---|---|
| Python | 3.14.4 |
| NumPy | 2.5.4 |
| Pandas | 3.1.0 |
| scikit-learn | 1.9.1 |
| Joblib | 1.6.0 |
| sklearn-crfsuite | 0.5.0 |
| Streamlit | 1.67.0 |
| pytest | 9.2.0 |
| PyTorch | 2.15.0+cpu |
| Transformers | 5.22.2 |

The project has two dependency files:

- `requirements.txt`: core application, CRF, data processing, and testing dependencies.
- `requirements-neural.txt`: core dependencies plus PyTorch and Transformers.

## 3. Environment installation

Create and activate a virtual environment:

    python3.14 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip

Install core dependencies:

    python -m pip install -r requirements.txt

For BiLSTM and DistilBERT development or training, install neural dependencies.

For a CPU-only environment:

    python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements-neural.txt

For CUDA environments, select a compatible PyTorch build using the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

Then install the remaining project dependencies:

    python -m pip install -r requirements.txt
    python -m pip install transformers==5.22.2

Verify dependencies:

    python -m pip check

## 4. Dataset requirements

Processed datasets are expected under:

    data/
    └── processed/
        ├── train_laptop.csv
        ├── validation_laptop.csv
        ├── train_restaurant.csv
        └── validation_restaurant.csv

Each processed CSV uses these columns:

- `id`
- `Sentence`
- `Aspect Term`
- `polarity`
- `from`
- `to`

The `from` and `to` values represent aspect character offsets.

Training and evaluation commands expect these files at the paths above. The dataset files are not installed through pip.

## 5. Training models

Use Python module execution from the repository root. Do not invoke trainer files directly as scripts because the package imports expect the repository root to be on the module path.

### CRF aspect extraction

    python -m src.models.train_crf_aspect --domain laptop
    python -m src.models.train_crf_aspect --domain restaurant

### Sentiment V0

    python -m src.models.train_sentiment --domain laptop
    python -m src.models.train_sentiment --domain restaurant

### BiLSTM aspect extraction

    python -m src.models.train_bilstm_aspect --domain laptop
    python -m src.models.train_bilstm_aspect --domain restaurant

Specify the execution device when required:

    python -m src.models.train_bilstm_aspect --domain laptop --device cpu
    python -m src.models.train_bilstm_aspect --domain laptop --device cuda

### DistilBERT aspect extraction

    python -m src.models.train_distilbert_aspect --domain laptop
    python -m src.models.train_distilbert_aspect --domain restaurant

The device can be specified explicitly:

    python -m src.models.train_distilbert_aspect --domain laptop --device cpu
    python -m src.models.train_distilbert_aspect --domain laptop --device cuda

CUDA requests fail when CUDA is unavailable. Local WSL verification used CPU-only PyTorch. GPU training was previously performed in a Colab T4 environment; local WSL GPU availability is not established.

DistilBERT training on CPU can be slow. Use a compatible CUDA environment when practical.

## 6. Training outputs and experiment provenance

Training runs are stored under:

    artifacts/runs/

Each run has a unique run directory containing applicable files such as:

- `run.json`
- `config.json`
- model checkpoint
- model metadata
- validation predictions
- alignment exclusion information

Experiment events are appended to:

    reports/experiments/experiment_log.jsonl

Training configuration snapshots are stored under:

    configs/training/

Run provenance records available source revision information, environment versions, dataset fingerprints, and configuration fingerprints.

A run should only be treated as completed when its experiment log records `status: completed` and its expected artifacts are present.

Interrupted or failed runs must not be used as completed model results.

Training creates experiment artifacts; it does not automatically activate a model in the application.

## 7. Active-model evaluation

The evaluator loads the models selected by the active model registry. It does not train or fit new models.

Run:

    python -m src.pipeline.evaluate_pipeline --domain laptop
    python -m src.pipeline.evaluate_pipeline --domain restaurant

The active registry is:

    artifacts/model_registry/active_models.json

Evaluation outputs are written under `artifacts/`:

    active_absa_<domain>_joint_class_metrics.csv
    active_absa_<domain>_matched_predictions.csv
    active_absa_<domain>_matched_confusion_matrix.csv
    active_absa_<domain>_summary.json

The evaluator reports exact-span aspect extraction metrics, joint aspect-and-sentiment metrics, per-class metrics, matched sentiment accuracy, and a confusion matrix.

Evaluation results depend on the currently active model combination. Record the active registry configuration when reporting results.

## 8. Run the application

Start the Streamlit application from the repository root:

    streamlit run app/streamlit_app.py

The application loads the active model configuration through the model loader and registry.

## 9. Run tests

Activate an environment with all project dependencies installed, then run:

    python -m pytest -q

Check dependency consistency:

    python -m pip check

Check patch whitespace:

    git diff --check

## 10. Device and inference constraints

- BiLSTM training supports CPU and CUDA device selection.
- DistilBERT training supports CPU and CUDA device selection.
- BiLSTM inference selects CUDA when available unless a device is specified.
- The current DistilBERT inference wrapper explicitly uses CPU.
- A CUDA-enabled training environment does not imply that every inference component supports GPU execution.

## 11. Reproducibility considerations

The trainers record random seeds and relevant environment information. However, a fixed seed alone does not guarantee identical results across different hardware, Python versions, PyTorch versions, or numerical backends.

A Laptop BiLSTM comparison illustrates this:

| Execution environment | Device | Python  | PyTorch      | Seed | Exact-span F1 |
| --------------------- | ------ | ------- | ------------ | ---- | ------------- |
| Earlier Colab run     | CUDA   | 3.13.16 | 2.14.1+cu130 | 42   | 0.5958        |
| Local WSL run         | CPU    | 3.14.4  | 2.15.0+cpu   | 42   | 0.5881        |

Two subsequent local CPU runs using the same configuration and dataset produced identical checkpoint and validation-prediction SHA-256 hashes.

This supports repeatability in that specific environment. It does not establish cross-device or cross-version bitwise reproducibility.

For comparisons, record:

- Run ID
- Model family and domain
- Configuration and random seed
- Python and framework versions
- Device
- Dataset fingerprints
- Validation metrics
- Checkpoint and prediction artifacts

## 12. Evaluation limitations

The sentiment classifier has weaker performance on the conflict class, which has limited validation support. Macro metrics and per-class results should therefore be reported alongside accuracy.

Aspect extraction component metrics and active hybrid evaluation metrics may use different validation populations. Report the evaluated sentence and annotation counts with each result, and do not compare metrics from different evaluation populations as if they were identical.
