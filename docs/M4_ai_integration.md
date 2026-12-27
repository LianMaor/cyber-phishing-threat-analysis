# 🛡️ M4 – AI Integration Report

**Team:** Lian Maor and Noy Mlynek  
**Milestone:** M4 | AI integration (due 03 Jan 2027)

## Summary

M4 adds a LightGBM phishing detector next to the M3 baseline, on a documented dataset of 25,922 messages. On a held-out Test set of 5,184 messages, the detector reaches **F1 0.984 against 0.953** for the baseline. **That result does not carry over to unseen sources:** trained on one pair of sources and tested on another, its F1 falls to 0.297 and 0.674. The prototype is suitable for analyst support, not for automatic blocking.

All numbers come from one run of `python -m src.m4.run_m4`, saved in `outputs/m4/metrics.json`.

## How the parts fit together

1. **Data:** cleaning, grouping and splitting (`src/m4/data.py`; details in [data/README.md](../data/README.md)).
2. **Baseline:** the M3 recipe, TF-IDF (1-2 grams) with Logistic Regression and the same settings, retrained on the new Train set. `src/baseline/run_baseline.py` is unchanged.
3. **AI detector:** LightGBM on 4,000 TF-IDF words plus explicit security evidence such as credential requests, urgency and suspicious URLs. Evidence features are constrained so that they can never lower the score.
4. **Calibration and thresholds:** calibrated on the Calibration set; thresholds and model size chosen on Validation. Test is not used for any fitting.
5. **Triage:** a middle score, or any disagreement between the two models, goes to an analyst.
6. **Explanation:** SHAP values and evidence-based ATT&CK hypotheses for each message, with an empty decision field for the analyst.

## Comparison on Test

5,184 messages, 951 of them phishing. The brackets are 95% intervals from resampling whole message groups.

| | Baseline | LightGBM + evidence |
| :--- | ---: | ---: |
| Precision | 0.927 [0.905-0.947] | 0.991 [0.986-0.997] |
| Recall | 0.980 [0.967-0.990] | 0.976 [0.964-0.986] |
| F1 | 0.953 [0.939-0.965] | 0.984 [0.977-0.990] |
| False positives / false negatives | 73 / 19 | 8 / 23 |
| Brier score (lower is better) | 0.0092 | 0.0044 |
| Expected calibration error | 0.0057 | 0.0026 |
| Fit time, all steps | 22 s | 159 s |
| Inference per message | 0.6 ms | 1.8 ms |

- The F1 difference is +0.031 (95% interval +0.020 to +0.044).
- At a fixed 0.5 threshold without calibration, F1 is 0.958 for the baseline and 0.982 for LightGBM.
- LightGBM without the evidence features reaches F1 0.981. Most of the gain therefore comes from the model, and the evidence features mainly help with explanation.
- Both models run locally on CPU with no per-message API cost. Times were measured on one Windows PC with 12 logical cores and will vary.

**On F1 = 100%:** the M3 run tested on a single message (`n=6`, `support=1`). A perfect score on one example is not a representative measure of performance, and it is not comparable with the numbers above.

## Cross-source test

Each model is trained on one phishing source and one legitimate source, then tested on the two sources it has never seen.

| Trained on | Tested on | Baseline F1 | LightGBM F1 | LightGBM precision / recall | LightGBM ECE |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Nazario + CEAS-08 | Nigerian fraud + SpamAssassin | 0.295 | 0.297 | 0.998 / 0.174 | 0.325 |
| Nigerian fraud + SpamAssassin | Nazario + CEAS-08 | 0.348 | 0.674 | 0.605 / 0.760 | 0.027 |

This is the most important limitation in M4. Credential phishing and advance-fee fraud use different language, and the threshold and calibration do not transfer either. LightGBM still ranks messages fairly well (ROC AUC 0.964 and 0.965), so local recalibration may recover part of the loss. We have not tested that.

## Calibration

Logistic (Platt) scaling is used for both models. Isotonic regression was also fitted, and its Validation loss is in `metrics.json`, but it merges many scores into one step and makes the threshold coarse.

**Disclosure:** a first run allowed isotonic for the baseline. After seeing the Test results, we removed that option for both models because it hurt the baseline. Baseline false positives fell from 93 to 73 and its F1 rose from 0.947 to 0.953. The LightGBM results did not depend on it.

![Calibration on Test](../outputs/m4/calibration.png)

Most scores are near 0 or 1. The middle bins hold few messages, so calibration there is uncertain.

## Error analysis

LightGBM makes 31 errors on Test. Every one is listed with its scores and SHAP values in `outputs/m4/error_analysis.csv`.

- **False positives:** mostly real account messages, such as a password reset, an account confirmation and a phone bill. They use the same words as phishing; sender authentication data would help separate them.
- **False negatives:** often short messages, business-style messages (orders, shipping), or messages with no visible link.
- **Label noise:** some false negatives are not phishing. Examples are a researcher's letter to the owner of the corpus and a mail-folder system notice. We left the labels unchanged.

**Generic spam probe:** the detector flags 6.9% of CEAS-08 spam and 14.9% of SpamAssassin spam. These messages have no verified phishing label, so this is a flag rate and not an error rate.

## Triage

| Route | Messages | Share | Phishing among them |
| :--- | ---: | ---: | ---: |
| `likely_phishing` | 925 | 17.8% | 920 |
| `analyst_review` | 149 | 2.9% | 26 |
| `likely_legitimate` | 4,110 | 79.3% | 5 |

The 5 phishing-labelled messages routed as likely legitimate are the ones an analyst would not see.

## Explainability (SHAP)

- SHAP values are exact TreeSHAP in log-odds, before calibration. They add up to the model output (largest error 2e-11).
- **Faithfulness check:** on 200 detected phishing messages, removing the five words with the highest SHAP values lowers the score by 0.303 on average, against 0.016 for five random words.
- **Correctness check:** many leading features make security sense, such as "account", money offers and urgency. Others do not: "wrote", "list" and "unsubscribe" mark a message as legitimate because the legitimate class is mostly mailing lists. An attacker could copy them.
- Evidence features carry 8.0% of the total SHAP weight, so the detector relies mainly on vocabulary.

![Main SHAP features](../outputs/m4/shap_global.png)

## MITRE ATT&CK mapping

Techniques come only from evidence quoted from the message, never from the predicted label. Confidence (low, medium, high) is the strength of the rule, not a probability. IDs were checked against ATT&CK v20.2.

| Technique | Evidence required | Main uncertainty |
| :--- | :--- | :--- |
| T1566.002 Spearphishing Link | Suspicious URL, or link wording (low) | The URL is not visited, so its purpose is unknown |
| T1598.003 Phishing for Information: Link | Credential request with a link | Competes with T1566.002 |
| T1598 Phishing for Information | Credential request without a link | The collection channel is not visible |
| T1566.001 Spearphishing Attachment | Attachment wording (always low) | The data has no attachments |
| T1684.001 Impersonation | Brand in display name, different sender domain | Legitimate third-party senders |
| T1657 Financial Theft | Money offer | Intent only; no loss is observed |

**Correction to M2:** T1656 (Impersonation) now redirects to T1684.001, so M4 uses the new ID.

At least one technique is proposed for 76.2% of phishing messages and 7.6% of legitimate ones. When there is no explicit evidence, the report says so and assigns nothing. Rates by source are in `outputs/m4/mitre_rates_by_source.csv`. There are no ground-truth technique labels, so mapping accuracy has not been measured.

## Outputs

| File in `outputs/m4/` | Content |
| :--- | :--- |
| `metrics.json` | All metrics, versions and settings |
| `test_predictions.csv`, `split_manifest.csv` | Per-message scores and splits, by hashed ID |
| `error_analysis.csv` | Every LightGBM error on Test |
| `test_examples_analysis.json` | Analyst reports for randomly chosen correct and incorrect cases |
| `sample_inputs_analysis.json` | Analyst reports for the six M3 sample messages |
| `shap_global.csv`, `*.png`, `mitre_rates_by_source.csv` | Explanation, calibration and mapping summaries |

Message bodies are not published. Subjects and evidence quotes have addresses and long numbers masked and URLs defanged.

## Status and next steps

The M4 implementation is complete and ready for review. Still open:

- A human review of a sample of SHAP explanations and ATT&CK mappings. The decision fields are deliberately empty.
- Modern legitimate mail, and a source that contains both classes.
- Measuring whether the triage view improves analyst decisions.
