"""Analyst report for messages: baseline + detector + calibrated score + SHAP + ATT&CK evidence.

Usage: python -m src.m4.analyze --input samples/sample_inputs.csv --output outputs/m4/sample_inputs_analysis.json
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from .data import normalise
from .evidence import extract_evidence, redact
from .mitre import ATTACK_VERSION, map_attack
from .models import triage

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "m4_bundle.joblib"


def shap_matrix(detector, df) -> tuple[np.ndarray, float]:
    """Exact TreeSHAP values in log-odds of the UNCALIBRATED LightGBM score."""
    explainer = shap.TreeExplainer(detector.model.booster_)
    values = explainer.shap_values(detector.transform(df).toarray())
    base = explainer.expected_value
    if isinstance(values, list):
        values, base = values[-1], np.ravel(base)[-1]
    return np.asarray(values), float(np.ravel(base)[-1])


def analyse(bundle: dict, df: pd.DataFrame, top: int = 6) -> list[dict]:
    ai, base = bundle["detector"], bundle["baseline"]
    p_ai, p_base = ai.predict(df), base.predict(df)
    routes = triage(p_ai, p_base, ai, base)
    values, base_value = shap_matrix(ai.model, df)
    x = ai.model.transform(df).toarray()
    reports = []
    for i, row in enumerate(df.itertuples()):
        order = np.argsort(-np.abs(values[i]))[:top]
        techniques = map_attack(extract_evidence(row.subject, row.body, row.sender))
        benign = routes[i] == "likely_legitimate"
        if techniques:
            status = "evidence_found_but_message_scored_legitimate" if benign else "hypotheses_for_analyst_validation"
        else:
            status = "no_mapping_no_explicit_evidence"
        reports.append({
            "message_id": str(row.id),
            "subject": redact(row.subject)[:120],
            "true_label": int(row.label),
            "baseline": {"calibrated_probability": round(float(p_base[i]), 4), "label": int(p_base[i] >= base.threshold)},
            "ai_detector": {"calibrated_probability": round(float(p_ai[i]), 4), "label": int(p_ai[i] >= ai.threshold)},
            "triage": str(routes[i]),
            "shap_log_odds": {"base_value": round(base_value, 4), "top_features": [
                {"feature": ai.model.names[j], "value": round(float(x[i, j]), 4), "shap": round(float(values[i, j]), 4)}
                for j in order]},
            "attack_mapping": {"attack_version": ATTACK_VERSION, "status": status, "techniques": techniques},
            "analyst_decision": {"decision": None, "rationale": None, "allowed": ["accept", "challenge", "reject"]},
        })
    return reports


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "samples" / "sample_inputs.csv")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs" / "m4" / "sample_inputs_analysis.json")
    args = ap.parse_args()
    if not MODEL_PATH.exists():
        raise SystemExit("Model bundle not found. Run: python -m src.m4.run_m4")
    df = pd.read_csv(args.input)
    if "url" in df:
        df["body"] = df["body"].fillna("") + " " + df["url"].fillna("")
    for c in ("subject", "body", "sender"):
        df[c] = df[c].fillna("").astype(str)
    df["text"] = [normalise(s, b) for s, b in zip(df.subject, df.body)]
    reports = analyse(joblib.load(MODEL_PATH), df)
    args.output.write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in reports:
        ids = ", ".join(f"{t['technique']}({t['confidence']})" for t in r["attack_mapping"]["techniques"]) or "-"
        print(f"{r['message_id']}: p={r['ai_detector']['calibrated_probability']:.3f} "
              f"baseline={r['baseline']['calibrated_probability']:.3f} {r['triage']} {ids}")


if __name__ == "__main__":
    main()
