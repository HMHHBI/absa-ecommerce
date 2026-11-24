# CS619 FYP — Project Status

Last updated: 2026-11-10
Status: Implementation in progress

## 1. Project Identity

**Title:** Aspect-Based Sentiment Analysis on E-Commerce Reviews
**Domain:** NLP / Machine Learning / Deep Learning
**Dataset:** SemEval Laptop Reviews
**Primary language:** Python
**Dashboard:** Streamlit

The objective is to extract aspects from laptop reviews and classify
the sentiment associated with each extracted aspect.

## 2. Official Project Requirements

The official CS619 project brief identifies these functional areas:

- [x] Data preprocessing and preparation — baseline implementation exists.
- [x] Aspect extraction and segmentation — CRF implementation exists.
- [x] Sentiment classification — TF-IDF and Logistic Regression baseline exists.
- [x] Evaluation — precision, recall, F1 and confusion-matrix evaluations exist.
- [x] Interactive dashboard — single-review analysis, CSV batch analysis and visual analytics are implemented and functionally tested.
- [x] CSV upload and batch review processing — implemented with a 500-row limit, configurable review-text column, row-level results and error handling.
- [x] Aspect-level sentiment visualizations — predicted sentiment distribution, aspect frequency and aspect-by-sentiment charts are implemented.
- [ ] Additional model experimentation — pending hardware feasibility assessment.

The brief mentions transformer-based models and fine-grained lexicon
techniques. Their exact implementation status must be assessed separately;
do not assume they are completed.

Dashboard completion here refers to the implemented functional workflow.
It does not mean the overall FYP is complete.

## 3. Hardware and Training Constraints

Development environment:

- OS: Windows 11 with WSL2 Ubuntu
- CPU: AMD Ryzen 5 7430U, 6 cores / 12 threads
- RAM: 8 GB
- GPU: No dedicated CUDA GPU
- Python: 3.14.4
- Environment: `.venv`

Important constraint:

Do not start heavy transformer or deep-learning training locally before
assessing hardware feasibility. First evaluate memory, runtime and
practical training requirements. Consider Google Colab or another suitable
compute environment if local hardware is insufficient.

## 4. Dataset Status

Primary training data:

`data/raw/Laptop_Train_v2.csv`

- 2,358 aspect-level annotation rows
- 1,488 unique sentence IDs
- 1,482 unique sentence texts
- No missing values in the original dataset
- Four sentiment labels: positive, negative, neutral and conflict

Phase B supplementary data:

`data/raw/Laptops_Test_Data_phaseB.xml`

- 800 sentences
- 654 original aspect annotations
- Used for supplementary aspect extraction evaluation
- Does not provide sentiment labels

Dataset split:

- Training: 1,892 annotation rows
- Validation: 466 annotation rows
- Split groups by sentence text to prevent leakage
- No sentence-text overlap between train and validation

The validation set has already been used for baseline evaluation and
diagnostics. It must not be described as an untouched test set.

## 5. Current Model Baselines

### Aspect Extraction

Selected baseline: CRF V3

- Algorithm: Conditional Random Field
- Features: token-level lexical, shape, context and neighboring
  capitalization features
- Configuration: c1=0.1, c2=0.1, max_iterations=100
- Five-fold grouped evaluation exact-span F1: 0.7451
- Mean fold F1: 0.7451
- Standard deviation: 0.0199

Phase B supplementary evaluation:

- Precision: 0.7235
- Recall: 0.6744
- Exact-span F1: 0.6981

### Sentiment Classification

Selected baseline: V0

- Word and character TF-IDF features
- Logistic Regression
- Aspect-marked sentence representation
- Class-weighted training

Five-fold grouped cross-validation:

- Accuracy: 0.6332 ± 0.0422
- Macro precision: 0.5113 ± 0.0574
- Macro recall: 0.4652 ± 0.0273
- Macro F1: 0.4734 ± 0.0305

Validation holdout evaluation:

- Accuracy: 0.6481
- Macro F1: approximately 0.48

Conflict and neutral classes remain weak. Their low support and
classification errors must be discussed in the final evaluation.

### Integrated End-to-End Pipeline

Selected integrated baseline: CRF V3 + Sentiment V0

- Aspect exact-span F1: 0.7075
- Joint aspect-and-sentiment F1: 0.4650
- Joint precision: 0.4805
- Joint recall: 0.4504

Sentiment classification metrics using gold aspect spans must not be
confused with integrated end-to-end metrics using predicted aspects.

## 6. Current Implementation

Implemented files include:

- `src/data/split.py`
- `src/preprocessing/text.py`
- `src/preprocessing/dataset.py`
- `src/preprocessing/bio.py`
- `src/models/aspect_extraction.py`
- `src/models/aspect_extraction_crf.py`
- `src/models/sentiment_baseline.py`
- `src/pipeline/absa_pipeline.py`
- `src/pipeline/evaluate_pipeline.py`
- `app/streamlit_app.py`
- `app/evaluation_data.py`
- `tests/test_absa_pipeline.py`

Documentation:

- `README.md`
- `reports/experiment_log.md`

The implementation preserves original sentence text and annotation
offsets. Preprocessing must not silently invalidate aspect spans.

## 7. Dashboard Status

The Streamlit application has three tabs:

1. Single Review
2. CSV Batch Analysis
3. Model Evaluation

### Single Review

- Accepts an individual laptop review.
- Extracts predicted aspects and sentiment labels.
- Displays aspect counts and character offsets.

### CSV Batch Analysis

- Accepts CSV uploads.
- Allows selection of the review-text column.
- Processes up to 500 rows per batch.
- Skips empty review rows.
- Reports row-level prediction failures without stopping the entire batch.
- Displays review-level processing results and aspect-level predictions.
- Provides separate UTF-8 CSV exports:
  - `batch_review_results.csv`
  - `batch_aspect_predictions.csv`
- Displays predicted sentiment distribution, top aspect frequencies and aspect-by-sentiment counts.
- Invalidates previous results when the uploaded file or selected review column changes.
- Handles malformed CSV files, empty reviews, no-aspect results and oversized batches.

### Model Evaluation

The existing evaluation tab is preserved and includes:

- End-to-end baseline metrics.
- Per-class metrics.
- Matched confusion-matrix diagnostics.
- Grouped cross-validation comparisons.
- Fold-wise performance and classification diagnostics.

### Dashboard Verification Evidence

Streamlit AppTest checks completed:

- Application initialization without runtime exceptions.
- CSV upload and successful batch analysis.
- Review-level and aspect-level result generation.
- Empty-row skipping.
- Row-level processing behavior.
- Malformed CSV handling.
- Rejection of batches exceeding 500 rows.
- No-aspect review handling.
- Upload-change and selected-column-change result invalidation.
- Upload-removal state cleanup.
- Presence of both download controls.
- Preservation of Model Evaluation content.

The download buttons are enabled and their serialization code uses the
appropriate result DataFrames, UTF-8 encoding, filenames and `text/csv`
MIME types. AppTest confirms button registration, but does not independently
verify the downloaded file bytes.

The dashboard implementation milestone is substantially complete.
Further usability review and final requirements audit remain appropriate;
this does not establish completion of the overall FYP.

## 8. Environment and Regression Verification

Latest verification: 2026-11-11

- `python3 -m pip check`: no broken requirements (previously verified).
- `python3 -m pytest -q`: 18 passed.
- `python3 -m py_compile app/streamlit_app.py`: successful.
- Streamlit AppTest: application initialization and CSV batch workflow completed without runtime exceptions.
- AppTest: malformed CSV and 501-row upload handled without application exceptions.
- AppTest: no-aspect review and session-state invalidation scenarios verified.
- AppTest: both CSV download controls registered successfully.
- Download serialization implementation inspected: correct DataFrames, UTF-8 encoding, filenames and MIME types.
- CRF preprocessing continues to exclude one unrepresentable training sentence span; this is an existing documented data-alignment limitation.

The download payload bytes have not been independently inspected.
The AppTest download-button protobuf exposes a mock URL, not the CSV content.

Passing tests alone do not establish project completion. Repeat regression
tests after implementation changes and preserve the selected model baselines.

## 9. Important Engineering Decisions

- Keep CRF V3 as the selected aspect extraction baseline.
- Keep sentiment V0 as the selected sentiment baseline.
- Do not replace a baseline without measurable comparative evidence.
- Preserve sentence-level grouping to prevent data leakage.
- Keep exact-span evaluation separate from token-level evaluation.
- Keep gold-aspect sentiment evaluation separate from end-to-end evaluation.
- Do not overstate performance on neutral and conflict classes.
- Do not add preprocessing that damages offsets or aspect boundaries.
- Do not mark requirements complete without implementation and verification.

## 10. Remaining Work

### Priority 1 — Dashboard Final Audit

- [ ] Perform a final requirement-by-requirement review against the official brief.
- [ ] Review dashboard usability and presentation.
- [ ] If practical, perform a manual browser download check for both CSV exports.
- [ ] Confirm setup instructions reproduce the dashboard from a clean environment.

### Priority 2 — Model and Hardware Assessment

- [ ] Assess feasibility of a smaller transformer model.

## 11. Current Next Action

Assess hardware feasibility before attempting transformer-based ABSA
experimentation.

1. Inspect available CPU, RAM, swap and GPU resources.
2. Establish whether local inference or fine-tuning is practical.
3. Compare suitable smaller transformer models and their resource
   requirements.
4. Select a suitable execution environment: local machine or Google Colab.
5. Preserve CRF V3 and sentiment V0 as the existing baselines.

After the hardware assessment, complete the remaining dashboard usability
and clean-environment checks.

## 12. Progress Tracking Rules

A task is complete only when:

1. The feature or requirement is implemented.
2. Its behavior has been tested.
3. Relevant regression tests pass.
4. Documentation is updated where necessary.

Maintain this file after every major verified milestone.

Do not treat an approximate completion percentage as an official metric.
The project remains in progress until all required functionality and
evaluation work have been completed and verified.
