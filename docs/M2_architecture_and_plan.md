# Milestone M2 – Architecture, Data Sources, Threat Model, and Evaluation Plan

## Project Topic
An integrative project for AI-based phishing detection, explainable AI (xAI), evidence-based MITRE ATT&CK mapping, and analyst support grounded in Meta-AI principles.

---

## 1. Architecture Diagram

![System Architecture Diagram](docs/architecture_diagram.jpeg)

### Pipeline Flow and Core Components
1. **Message Ingestion:** Ingesting incoming emails and messages (benign vs. phishing), and extracting text (subject and body), URLs, sender attributes, and urgency/social engineering indicators.
2. **Preprocessing and Train/Test Split:** Deduplication and text cleaning, strict upfront splitting into training (`Train`) and testing (`Test`) sets to prevent data leakage, and fitting transformations (`fit`) exclusively on the `Train` set.
3. **Classification Engine – Baseline vs. Core AI Model:**
   * **Baseline Model:** A simple reference model (such as TF-IDF and Logistic Regression) to establish a quantitative benchmark.
   * **Core AI Model:** Predicting phishing probability and comparing performance directly against the Baseline model on the same `Test` set.
4. **Explainable AI (xAI) and Correctness Verification:** Generating per-message feature attributions (such as SHAP or feature importance) and critically evaluating the **correctness** of the explanation from a security and logical standpoint rather than relying only on clear phrasing.
5. **Evidence-Based MITRE ATT&CK Mapping:** Linking concrete evidence identified in the message to MITRE ATT&CK techniques and tactics (such as `T1566` – Phishing and `T1566.002` – Spearphishing Link) based on explicit content evidence rather than the classification label alone.
6. **Meta-AI Layer and Analyst Support (Human-in-the-Loop):** Presenting model predictions, xAI explanations, and MITRE ATT&CK evidence to the analyst so they can verify, challenge, accept, or reject recommendations and record structured rationales for each decision.
7. **Selected Infrastructure and Technologies:** Built around Python, machine learning, and explainability tooling, while evaluating acceleration components such as GPU, RAPIDS, and NVIDIA Morpheus where relevant to processing scale and experiments.

---

## 2. Data Sources and Dataset Split

### Data Sources (Authorized / Synthetic)
* **Public and Authorized Research Datasets:** Using open, authorized datasets of benign and phishing messages/emails to build a diverse and controlled dataset.
* **Controlled Synthetic Samples:** Adding synthetic or approved test cases simulating targeted phishing scenarios (impersonation, suspicious links, credential/verification requests, and urgency) to evaluate sensitivity, xAI explanations, and MITRE ATT&CK evidence mapping.

### Data Management and Leakage Prevention
* **Train and Test Separation:** Enforcing a clear upfront split into `Train` and `Test` sets while preserving class balance/proportions.
* **Preventing Data Leakage:** Removing duplicates and fitting/computing preprocessing statistics solely on the `Train` set, keeping the `Test` set untouched for unbiased evaluation.

---

## 3. Threat Model

### Attack Vectors and Threat Scenarios
* **Impersonation and Credential Harvesting:** Messages impersonating trusted organizations or services to prompt action or expose sensitive information.
* **Malicious or Deceptive Links (`Spearphishing Link`):** Directing users to suspicious URLs, lookalike domains, or obfuscated links.
* **Social Engineering and Urgency:** Using pressure or fear-inducing language to bypass careful judgment.

### Evidence-Based MITRE ATT&CK Mapping

| Identified Message Evidence | MITRE ATT&CK Technique | Evidentiary Basis |
| :--- | :--- | :--- |
| Suspicious URL, unusual domain, or external redirect | `T1566.002` – Spearphishing Link | Presence of a suspicious or disguised URL in the message |
| Impersonation of a known sender or brand | `T1656` – Impersonation / `T1566` | Mismatch between sender identity/domain and the claimed organization |
| Request for credentials, login code, or account verification | `T1598` – Phishing for Information | Explicit request for sensitive details or authentication secrets |

### Risks and Threats to the Model and Workflow
* **Evasion Attempts:** Rewording, text obfuscation, or link hiding designed to bypass detection.
* **Misleading or Incorrect xAI Explanations:** The model relying on spurious correlations or noise instead of valid security indicators.
* **Over-Reliance Without Review (`Automation Bias`):** Accepting model output uncritically—mitigated by the Meta-AI layer requiring analysts to review, challenge, accept/reject, and document rationales.

---

## 4. Evaluation Plan and Deliverables

### Evaluation Metrics and Checks
* **Classification Metrics and Baseline Comparison:** Computing Precision, Recall, F1-Score, and Confusion Matrix on the `Test` set, comparing the Baseline model directly against the Core AI model, and analyzing error cases (False Positives and False Negatives).
* **xAI Explanation Correctness Check:** Reviewing a sample of test cases to verify that explanations align with actual security evidence in the message.
* **MITRE ATT&CK Mapping and Meta-AI Workflow Check:** Verifying that every mapped technique is backed by explicit message evidence and that the Meta-AI layer supports verification, challenge, acceptance/rejection, and documented rationales.

### Deliverables
* Design and architecture documentation in the repository (`docs/`), organized code/notebooks, data splits, and experiment outputs.
* Later in the project: a written report and a short presentation with a live/recorded demo of results, covering problem definition, architecture, selected technologies, data analysis, results, and conclusions.
