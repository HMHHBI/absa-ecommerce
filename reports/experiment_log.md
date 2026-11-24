# CS619 — ABSA Experiment Log

## 1. Project objective

Build an Aspect-Based Sentiment Analysis system for e-commerce laptop
reviews. The system must:

1. Extract aspect terms from a review.
2. Classify the sentiment of each aspect as positive, negative,
   neutral, or conflict.
3. Present structured predictions through a dashboard.

This document records the main experiments, evaluation results,
model-selection decisions, and known limitations.

---

## 2. Dataset and preprocessing

**Dataset:** SemEval Laptop Reviews (`Laptop_Train_v2.csv`)

- Original annotations: 2,358
- Unique sentence IDs: 1,488
- Unique sentence texts: 1,482
- Positive: 987
- Negative: 866
- Neutral: 460
- Conflict: 45

### Data split

Used `GroupShuffleSplit` with `test_size=0.20` and `random_state=42`,
grouping by exact sentence text to prevent sentence leakage.

| Split | Annotations | Unique sentences |
|---|---:|---:|
| Training | 1,892 | 1,185 |
| Validation | 466 | 297 |

One training sentence contains an aspect span that cannot be aligned
with the tokenizer's token boundaries. It is excluded during BIO
preparation. This is a known preprocessing limitation.

### Preprocessing decisions

- Preserve original sentence text and character offsets.
- Normalize text for feature preparation without overwriting source text.
- Use BIO labels for aspect extraction.
- Preserve punctuation, negations, and stopwords.
- Group identical sentence texts during splitting and cross-validation.

---

## 3. Aspect extraction experiments

### Model selection

The selected aspect extraction model is a Conditional Random Field
(CRF) using the V3 token-feature configuration.

V3 includes token-level features, affixes, token shape, surrounding
context, and neighboring capitalization features.

Selected CRF configuration:

| Parameter | Value |
|---|---|
| Algorithm | lbfgs |
| c1 | 0.1 |
| c2 | 0.1 |
| max_iterations | 100 |
| all_possible_transitions | True |

### Cross-validation results

Grouped 5-fold exact-span evaluation:

| Metric | Result |
|---|---:|
| Precision | 0.7867 |
| Recall | 0.7076 |
| Exact-span F1 | 0.7451 |
| Fold F1 mean | 0.7451 |
| Fold F1 standard deviation | 0.0199 |

V3 was retained after comparison with alternative feature configurations.
The alternatives did not provide a sufficiently reliable improvement.

### Supplementary Phase B evaluation

Phase B XML data was used as supplementary aspect extraction
evaluation, not as the official test benchmark.

| Metric | Result |
|---|---:|
| Evaluated sentences | 798 |
| Gold aspect spans | 648 |
| Predicted aspect spans | 604 |
| True positives | 437 |
| False positives | 167 |
| False negatives | 211 |
| Precision | 0.7235 |
| Recall | 0.6744 |
| F1 | 0.6981 |

One sentence was excluded because its aspect annotation could not be
represented by the tokenizer.

---

## 4. Sentiment classification experiments

### Baseline approach

The sentiment classifier uses word-level and character-level TF-IDF
features with Logistic Regression.

Aspect terms are marked in the input using `[ASP]` and `[/ASP]`.
The classifier predicts four sentiment classes:

- positive
- negative
- neutral
- conflict

### Feature experiments

Three configurations were evaluated using grouped 5-fold
StratifiedGroupKFold on the training split.

| Version | Features |
|---|---|
| V0 | Existing sentence and marked-aspect TF-IDF features |
| V1 | V0 + local context around the aspect |
| V2 | V1 + negation indicators |

All versions used the same folds and model configuration.

### Cross-validation results

| Version | Mean accuracy | Mean macro precision | Mean macro recall | Mean macro F1 | Std. macro F1 |
|---|---:|---:|---:|---:|---:|
| V0 | 0.6417 | 0.4929 | 0.4662 | 0.4701 | 0.0262 |
| V1 | 0.6533 | 0.5759 | 0.4819 | 0.4911 | 0.0354 |
| V2 | 0.6527 | 0.5844 | 0.4813 | 0.4915 | 0.0384 |

### Interpretation and decision

- V1 improved mean macro F1 by approximately 0.0210 over V0.
- V2 improved macro F1 over V1 by only approximately 0.0004.
- The additional negation features did not provide a meaningful
  overall improvement.
- V1 was retained as an experimental candidate, not selected as
  the final integrated sentiment model.

The improvement observed in cross-validation did not transfer to
the end-to-end validation evaluation.

---

## 5. End-to-end pipeline evaluation

The pipeline first predicts aspect spans using the CRF and then
classifies sentiment for those predicted aspects.

Evaluation was performed on 297 unique validation sentences.

### V0 versus V1

| Metric | V0 | V1 |
|---|---:|---:|
| Aspect precision | 0.7310 | 0.7310 |
| Aspect recall | 0.6853 | 0.6853 |
| Aspect exact-span F1 | 0.7075 | 0.7075 |
| Joint precision | 0.4805 | 0.4759 |
| Joint recall | 0.4504 | 0.4461 |
| Joint exact-match F1 | 0.4650 | 0.4605 |
| Correct joint predictions | 209 | 207 |

Joint exact match requires both the aspect span and its sentiment
label to be correct.

### Model-selection decision

**V0 remains the selected integrated baseline.**

Although V1 improved sentiment macro F1 in training-only
cross-validation, its end-to-end joint F1 was lower than V0.

The CRF aspect extraction component was unchanged between these
pipeline versions. The difference came from the sentiment feature
configuration.

This result demonstrates that improvements measured on gold aspect
annotations do not necessarily translate into improvements when
sentiment classification receives automatically predicted aspects.

---

## 6. Matched-aspect sentiment diagnostic

For the 318 validation aspects whose predicted spans exactly matched
gold spans:

| Metric | Result |
|---|---:|
| Matched aspects | 318 |
| Correct sentiment predictions | 209 |
| Incorrect sentiment predictions | 109 |
| Conditional sentiment accuracy | 0.6572 |

This is a conditional diagnostic on correctly extracted aspects.
It is not the overall end-to-end sentiment score.

---

## 7. Known limitations

1. Neutral sentiment remains difficult to classify reliably.
2. Conflict has very limited representation in the dataset.
3. The validation split contains only seven conflict annotations.
4. Aspect extraction errors propagate into sentiment classification.
5. Sentence-level context can introduce sentiment from unrelated clauses.
6. One known aspect annotation cannot be aligned to the current tokenizer.
7. Validation data has already been used for multiple evaluations.
   It must not be described as a completely untouched holdout set.

Metrics from different evaluation settings must not be compared
as if they measure the same task. In particular:

- Aspect exact-span F1 measures extraction.
- Sentiment macro F1 measures classification on supplied aspect spans.
- Joint exact-match F1 measures end-to-end aspect and sentiment correctness.

---

## 8. Current implementation status

| Component | Status |
|---|---|
| Dataset analysis and preprocessing | Complete |
| BIO aspect representation | Complete |
| CRF aspect extraction | Implemented and evaluated |
| Sentiment classification | Implemented and evaluated |
| End-to-end ABSA pipeline | Implemented and evaluated |
| Experiment evaluation and comparison | Complete for current baselines |
| Experiment record | Documented |
| Regression tests | Complete — 10 tests passing |
| Streamlit dashboard | Implemented and smoke-tested |
| Dashboard evaluation views | Implemented and verified |
| Dependency manifest | Complete — requirements.txt |
| Fresh-environment installation | Verified |
| Final FYP report | Pending |

### Verification evidence

- Regression suite: 10 tests passed.
- Fresh virtual environment: dependencies installed successfully.
- Dependency consistency: no broken requirements.
- Application and evaluation imports: successful.
- Streamlit version: 1.67.0.
- Dashboard manually tested with representative review inputs.

The current baseline evaluation is complete. This does not mean
that further model improvements or the final academic report are
complete.

---

## 9. Remaining development priorities

1. Review whether further model improvements are justified by
   measurable experimental evidence.
2. Finalize the FYP methodology, implementation and evaluation
   documentation.
3. Prepare the final FYP report using the recorded results.
4. Perform final submission-readiness checks, including setup
   instructions, required datasets and reproducibility.

---

## 10. Final baseline decision

The current selected baseline consists of:

- V3 CRF for aspect extraction.
- V0 TF-IDF and Logistic Regression sentiment classifier.
- End-to-end validation joint exact-match F1: 0.4650.

This is the current experimental baseline, not a claim that the
complete FYP system is finished.
