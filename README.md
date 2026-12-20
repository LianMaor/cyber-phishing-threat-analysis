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
