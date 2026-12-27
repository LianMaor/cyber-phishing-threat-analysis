# cyber-phishing-threat-analysis

AI-driven phishing detection, explainability (xAI), and MITRE ATT&CK threat analysis.

**Team:** Lian Maor and Noy Mlynek

## Milestones

| Milestone | Status | Document |
| :--- | :--- | :--- |
| M1 – Project definition | Done | [M1_project_proposal.md](docs/M1_project_proposal.md) |
| M2 – Architecture and plan | Done | [M2_architecture_and_plan.md](docs/M2_architecture_and_plan.md) |
| M3 – Working baseline | Done | [M3_working_baseline.md](docs/M3_working_baseline.md) |
| M4 – AI integration | Ready for review | [M4_ai_integration.md](docs/M4_ai_integration.md) |

## M4 – AI Integration

M4 integrates a LightGBM detector with the M3 baseline on 25,922 documented messages. It adds calibrated probabilities, SHAP explanations, evidence-based MITRE ATT&CK hypotheses and routing of uncertain messages to an analyst.

| Test set (5,184 messages) | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: |
| Baseline (TF-IDF + Logistic Regression) | 0.927 | 0.980 | 0.953 |
| LightGBM + evidence | 0.991 | 0.976 | 0.984 |

**Main limitation:** on sources it was not trained on, the LightGBM F1 falls to 0.297 and 0.674. Use it to support an analyst, not to block mail automatically.

### Run

```bash
pip install -r requirements.txt
python -m src.m4.download_data   # about 100 MB from Zenodo, checksum verified
python -m src.m4.run_m4          # trains, evaluates and writes outputs/m4/ (about 15 minutes on CPU)
python -m src.m4.analyze --input samples/sample_inputs.csv
python -m pytest
```

## M3 – Working Baseline

```bash
pip install -r requirements.txt
python src/baseline/run_baseline.py
```

Runs the baseline pipeline, prints F1 and classification metrics, and saves sample predictions to `samples/sample_baseline_output.json`.

**Note:** `samples/sample_inputs.csv` is a minimal prototype input (`n=6`). The run falls back to a non-stratified split with one test message (`support=1`), so its `F1 = 100%` checks that the pipeline works and is not a representative measure of performance.

## Repository structure

| Path | Content |
| :--- | :--- |
| `docs/` | Milestone documents |
| `data/` | [Data source, licence, cleaning and split](data/README.md) |
| `src/baseline/` | M3 baseline |
| `src/m4/` | M4 detector, calibration, SHAP and ATT&CK mapping |
| `outputs/m4/` | Generated M4 results |
| `samples/` | M3 sample input and output |
| `tests/` | Automated tests |
