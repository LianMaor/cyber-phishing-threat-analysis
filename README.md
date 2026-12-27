# cyber-phishing-threat-analysis
AI-driven phishing detection, explainability (xAI), and MITRE ATT&CK threat analysis
## M3 – Working Baseline

### Setup & Run
```bash
pip install -r requirements.txt
python src/baseline/run_baseline.py
```
Installs dependencies and runs the baseline pipeline, printing F1/classification metrics and saving sample predictions to `samples/sample_baseline_output.json`.

### Notes
- The examples in `samples/sample_inputs.csv` are a minimal prototype input for end-to-end demonstration, and `samples/sample_baseline_output.json` shows a sample baseline output.
- Note: The Colab baseline run on `sample_inputs.csv` (`n=6`) logged a non-stratified split fallback warning and `support=1` on the test split, so `samples/sample_baseline_output.json` verifies pipeline format rather than full model performance.
- Follow-up items from Andrei's M2 feedback (explicit datasets, comparison against an advanced model, xAI explanation verification, evidence-based MITRE ATT&CK mapping with uncertainty, and analyst decision metrics) will be addressed in the next milestones.

## M4 – AI Integration

**Team:** Lian Maor and Noy Mlynek  
**Status:** implementation complete, ready for review (milestone due 03 Jan 2027)

M4 integrates a LightGBM detector with the M3 baseline on 25,922 documented messages, with calibrated probabilities, SHAP explanations, evidence-based MITRE ATT&CK hypotheses and routing of uncertain messages to an analyst.

| Test set (5,184 messages) | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: |
| Baseline (TF-IDF + Logistic Regression) | 0.927 | 0.980 | 0.953 |
| LightGBM + evidence | 0.991 | 0.976 | 0.984 |

**Main limitation:** on sources it was not trained on, the LightGBM F1 falls to 0.297 and 0.674. Use it to support an analyst, not to block mail automatically. A score of `F1 = 100%` on the single M3 test message is not a representative metric.

```bash
pip install -r requirements.txt
python -m src.m4.download_data   # about 100 MB from Zenodo, checksum verified
python -m src.m4.run_m4          # trains, evaluates and writes outputs/m4/ (about 15 minutes on CPU)
python -m src.m4.analyze --input samples/sample_inputs.csv
python -m pytest
```

Full report: [docs/M4_ai_integration.md](docs/M4_ai_integration.md). Data source, licence and split: [data/README.md](data/README.md).
