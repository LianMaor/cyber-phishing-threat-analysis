# 🛡️M3 – Working Baseline Report

## Overview
This document summarizes the **M3 (Working Baseline)** milestone for the AI-based phishing detection and threat analysis project. It records the end-to-end prototype pipeline, sample input/output artifacts, leakage-prevention split, and baseline evaluation setup.

## Implemented Artifacts
- `src/baseline/run_baseline.py`: End-to-end baseline pipeline that loads input messages, deduplicates records, splits data upfront into Train, Validation, and Test sets to prevent data leakage, vectorizes text with `TF-IDF` (1–2 n-grams), trains a `LogisticRegression` classifier, reports F1-Score and classification metrics, and exports predictions to JSON.
- `samples/sample_inputs.csv`: Minimal prototype dataset for end-to-end demonstration.
- `samples/sample_baseline_output.json`: Sample baseline output containing predicted labels and phishing probabilities.
- `requirements.txt`: Project dependencies (`pandas`, `scikit-learn`).
- `README.md`: Setup and execution instructions.

## Evaluation & Verification
- **Leakage prevention:** Train/Validation/Test separation is performed prior to vectorization and model fitting.
- **Reported metrics:** Validation F1-Score, Test F1-Score, and `scikit-learn` `classification_report`.
- **Reproducibility:** Verified via `pip install -r requirements.txt` and `python src/baseline/run_baseline.py`.

## Current Scope & Next Steps
- **Datasets:** `samples/sample_inputs.csv` is a minimal prototype sample; full, explicitly documented datasets are planned for upcoming milestones.
- **Split & calibration:** Expand evaluation to include dedicated calibration alongside training and testing splits.
- **Model comparison:** Benchmark the `TF-IDF + LogisticRegression` baseline against an advanced classification model.
- **Explainability & threat mapping:** Add `SHAP`-based explanation verification, evidence-based `MITRE ATT&CK` mapping with uncertainty estimates, and analyst decision-support metrics.
