# Aspect-Based Sentiment Analysis for E-Commerce Reviews

**Course:** CS619
**System:** Aspect-Based Sentiment Analysis (ABSA)
**Domains:** Laptop and Restaurant reviews

## 1. Project Overview

This project implements an Aspect-Based Sentiment Analysis system for
English Laptop and Restaurant reviews.

The system:

- Extracts aspect terms from review sentences.
- Classifies sentiment for each extracted aspect.
- Supports single-review and CSV batch inference.
- Provides model management, dataset management, evaluation,
  and training workflows through a Streamlit dashboard.
- Maintains domain-specific active model configurations.

Supported sentiment labels:

- Positive
- Negative
- Neutral
- Conflict

## 2. Model Architecture

The system separates aspect extraction from aspect-level sentiment
classification.

### Aspect extraction backends

- CRF
- BiLSTM
- DistilBERT

### Sentiment classification

- Sentiment V0
- TF-IDF word and character features
- Logistic Regression

The active aspect extraction backend is selected independently for
each domain through:

    artifacts/model_registry/active_models.json

Training a model creates an experiment run. It does not automatically
activate that model. Activation is managed through the model
management workflow.

## 3. Requirements

- Python 3.14 (verified with Python 3.14.4).
- pip.
- Processed Laptop and Restaurant datasets.
- Dependencies declared in:
  - `requirements.txt`
  - `requirements-neural.txt`

The core dependency file supports the application and CRF workflow.
The neural dependency file additionally installs PyTorch and
Transformers for BiLSTM and DistilBERT workflows.

The project has been verified in Ubuntu under WSL2. CUDA availability
depends on the installed PyTorch build and host GPU environment.

## 4. Installation

Create and activate a virtual environment:

    python3.14 -m venv .venv
    source .venv/bin/activate

Install core dependencies:

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

For neural model development, install a compatible PyTorch build.
For CPU-only environments:

    python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements-neural.txt

For CUDA environments, select a compatible PyTorch build using:

    https://pytorch.org/get-started/locally/

Then install the remaining dependencies:

    python -m pip install -r requirements.txt
    python -m pip install transformers==5.22.2

Verify dependency consistency:

    python -m pip check

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the
complete environment, installation, training, and evaluation guide.

## 5. Dataset Structure

Processed datasets are expected under:

    data/processed/
        train_laptop.csv
        validation_laptop.csv
        train_restaurant.csv
        validation_restaurant.csv

The processed annotation schema contains:

- `id`
- `Sentence`
- `Aspect Term`
- `polarity`
- `from`
- `to`

The `from` and `to` fields represent aspect character offsets.

Training and evaluation use separate training and validation files.
The datasets are not installed through pip and must be available
locally at the expected paths.

## 6. Model Training

Run trainer modules from the repository root with the appropriate
virtual environment activated.

### CRF aspect extraction

    python -m src.models.train_crf_aspect --domain laptop
    python -m src.models.train_crf_aspect --domain restaurant

### Sentiment V0

    python -m src.models.train_sentiment --domain laptop
    python -m src.models.train_sentiment --domain restaurant

### BiLSTM aspect extraction

    python -m src.models.train_bilstm_aspect --domain laptop
    python -m src.models.train_bilstm_aspect --domain restaurant

### DistilBERT aspect extraction

    python -m src.models.train_distilbert_aspect --domain laptop
    python -m src.models.train_distilbert_aspect --domain restaurant

Neural trainers support explicit CPU or CUDA selection where available.
A CUDA request fails when CUDA is unavailable.

## 7. Experiment Tracking and Artifacts

Training runs are stored under:

    artifacts/runs/

Run configuration snapshots are stored under:

    configs/training/

Experiment events are recorded in:

    reports/experiments/experiment_log.jsonl

Run metadata includes applicable source revision information,
environment details, dataset fingerprints, and configuration
fingerprints.

A run's `run.json` and experiment log record its status. Treat a run
as completed only when both records report completion and the
expected model and evaluation artifacts are present.

Failed or interrupted runs must not be treated as completed results.

## 8. Active Model Evaluation

Evaluate the currently active model combination for each domain:

    python -m src.pipeline.evaluate_pipeline --domain laptop
    python -m src.pipeline.evaluate_pipeline --domain restaurant

The evaluator loads the active registry configuration. It does not
train or fit new models.

Outputs are written under `artifacts/`:

- `active_absa_<domain>_joint_class_metrics.csv`
- `active_absa_<domain>_matched_predictions.csv`
- `active_absa_<domain>_matched_confusion_matrix.csv`
- `active_absa_<domain>_summary.json`

Evaluation includes exact-span aspect extraction metrics, joint
aspect-and-sentiment metrics, per-class results, matched sentiment
accuracy, and a confusion matrix.

Results depend on the active model configuration and evaluated
validation population. Record both when reporting metrics.

## 9. Run the Dashboard

From the repository root:

    streamlit run app/streamlit_app.py

The application loads the active model configuration through the
model loader and registry.

The dashboard includes:

- Single-review aspect and sentiment analysis.
- CSV batch analysis.
- Admin dashboard.
- Model management and activation.
- Dataset management.
- Model evaluation.
- Training and experiment workflows.

## 10. Run Regression Tests

Run the test suite:

    python -m pytest -q

Check installed dependency consistency:

    python -m pip check

Check patch whitespace:

    git diff --check

## 11. Execution Constraints

- CRF supports the standard CPU workflow.
- BiLSTM training supports CPU and CUDA.
- DistilBERT training supports CPU and CUDA.
- BiLSTM inference selects an available device unless explicitly
  configured otherwise.
- The current DistilBERT inference wrapper uses CPU.
- Local WSL verification used CPU-only PyTorch. GPU training was
  previously performed in a Colab T4 environment.

## 12. Evaluation and Reproducibility Limitations

- Sentiment performance varies by class. The conflict class has
  limited support and weaker classification performance.
- Aspect extraction errors can propagate into sentiment predictions.
- Component-level and active hybrid evaluations may use different
  validation populations. Their metrics must not be compared as
  equivalent without checking the evaluated populations.
- The validation dataset has been used for multiple evaluations;
  it is not an untouched final test set.
- Fixed random seeds do not guarantee bitwise reproducibility across
  different hardware, Python versions, framework versions, or
  numerical backends.

For detailed commands, environment versions, provenance information,
and reproducibility evidence, see
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

Historical experiment results and diagnostics are retained in:

- `reports/experiment_log.md`
- `reports/project_status.md`
