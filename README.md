# Aspect-Based Sentiment Analysis on E-Commerce Laptop Reviews

**Course:** CS619
**Domain:** Laptop product reviews
**Task:** Aspect-Based Sentiment Analysis (ABSA)

## 1. Project Overview

This project implements an Aspect-Based Sentiment Analysis system for laptop product reviews.

The system:
- Extracts aspect terms from review text.
- Classifies sentiment for each extracted aspect.
- Displays structured predictions through a Streamlit dashboard.

Example: "The screen is excellent, but the battery life is disappointing."

| Aspect | Sentiment |
|---|---|
| screen | positive |
| battery life | negative |

## 2. System Architecture

Selected integrated baseline:

- Aspect extraction: CRF with V3 feature configuration.
- Sentiment classification: TF-IDF word and character features with Logistic Regression (V0).
- Pipeline: CRF-predicted aspect spans are passed to the sentiment classifier.
- Dashboard: Streamlit.

Sentiment labels: positive, negative, neutral, conflict.

## 3. Requirements

- Python 3.14 (verified with Python 3.14.4).
- pip.
- SemEval laptop review dataset.
- Dependencies listed in requirements.txt.

The project was verified in Ubuntu under WSL2.

## 4. Installation

Create and activate a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python -m pip check

## 5. Dataset Setup

Place the following SemEval laptop-domain files in data/raw/:

- Laptop_Train_v2.csv
- Laptops_Test_Data_phaseB.xml

Laptop_Train_v2.csv contains aspect-level training annotations, including sentence text, aspect terms, sentiment labels and character offsets.

Laptops_Test_Data_phaseB.xml provides supplementary aspect extraction evaluation data.

Restaurant-domain datasets are not required by the implemented pipeline.

## 6. Prepare the Dataset

Generate the training and validation splits:

    python -m src.data.split

This command:
- Creates an 80/20 train-validation split.
- Groups identical sentence texts to prevent leakage.
- Checks for sentence-text overlap.
- Saves train_laptop.csv and validation_laptop.csv under data/processed/.

## 7. Model Evaluations

Run commands from the project root with the virtual environment activated.

### 7.1 CRF Aspect Extraction Cross-Validation

    python -m src.models.evaluate_aspect_crf_cv

Optional parameters:

    python -m src.models.evaluate_aspect_crf_cv --c1 0.1 --c2 0.1 --max-iterations 100

Reports exact-span precision, recall and F1.

### 7.2 Sentiment Baseline Cross-Validation

    python -m src.models.evaluate_sentiment_cv

Evaluates sentiment classification using gold aspect spans.

### 7.3 Sentiment Feature Experiments

    python -m src.models.sentiment_feature_experiment

Compares V0, V1 and V2 using grouped cross-validation on the training split.

### 7.4 End-to-End V0 Evaluation

    python -m src.pipeline.evaluate_pipeline

Evaluates the selected integrated baseline and reports aspect extraction metrics, joint metrics, per-class results and matched-aspect confusion matrix.

### 7.5 Experimental V1 End-to-End Evaluation

    python -m src.pipeline.evaluate_pipeline_experiment

Evaluates the experimental V1 sentiment configuration for comparison with V0.

### 7.6 Supplementary Phase B Evaluation

    python -m src.models.evaluate_aspect_crf_phase_b

Performs supplementary aspect extraction evaluation on SemEval Laptop Phase B data.

## 8. Run the Dashboard

First, generate the processed dataset and dashboard evaluation artifacts:

    python -m src.data.split
    python -m src.models.sentiment_feature_experiment
    python -m src.pipeline.evaluate_pipeline

These commands generate the CSV files required by the Model Evaluation tab under artifacts/.

Ensure these commands complete successfully before launching the dashboard.

Then run:

    streamlit run app/streamlit_app.py

Open the local URL printed by Streamlit, normally http://localhost:8501.

The dashboard provides:

- Single Review: enter a laptop review and inspect extracted aspects, sentiment predictions, aspect counts and character offsets.
- CSV Batch Analysis: upload a CSV, select its review-text column, process up to 500 rows and inspect review-level and aspect-level results.
- CSV exports: download review processing results and aspect-level predictions as separate UTF-8 CSV files.
- Aspect-Level Sentiment Analytics: inspect predicted sentiment distribution, frequently extracted aspects and aspect-by-sentiment counts.
- Model Evaluation: inspect baseline metrics, feature comparisons, classification diagnostics and confusion matrices.

The application loads and caches the selected pipeline during initialization.

## 9. Run Regression Tests

    python -m pytest -q

The current regression suite contains 18 tests covering pipeline validation, prediction behavior, aspect extraction handling, sentiment prediction consistency and CSV batch-analysis behavior.

## 10. Selected Baseline Results

The selected integrated baseline uses V3 CRF aspect extraction and V0 TF-IDF with Logistic Regression.

| Evaluation | Precision | Recall | F1 |
|---|---:|---:|---:|
| Aspect extraction (end-to-end validation) | 0.7310 | 0.6853 | 0.7075 |
| Joint aspect and sentiment (end-to-end validation) | 0.4805 | 0.4504 | 0.4650 |

Joint exact match requires both the aspect span and its sentiment label to be correct.

Sentiment classification metrics evaluated using gold aspect annotations represent a different evaluation setting and must not be directly compared with end-to-end joint F1.

For detailed experiments, diagnostics and limitations, see reports/experiment_log.md.

## 11. Important Limitations

- Neutral sentiment classification remains challenging.
- Conflict sentiment has limited training and validation support.
- Aspect extraction errors propagate into sentiment predictions.
- The validation dataset has been used for multiple evaluations; it is not an untouched final test set.
- The current implementation is an experimental academic baseline, not a claim of production-level performance.

## 12. Reproducibility Notes

- The train-validation split groups identical sentence texts.
- The split uses a fixed random state of 42.
- Experiments and evaluation results are documented in reports/experiment_log.md.
- Generated datasets and experiment artifacts are stored under data/processed/ and artifacts/.
- Dependency versions are pinned in requirements.txt.
