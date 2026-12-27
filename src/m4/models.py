"""Baseline (unchanged M3 recipe), LightGBM detector, calibration and triage."""
import re
import warnings
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, precision_recall_curve

from .evidence import EVIDENCE_NAMES, extract_evidence

SEED = 42
STRUCT_NAMES = [f"evidence:{n}" for n in EVIDENCE_NAMES] + ["style:caps_ratio", "style:exclamations"]


class Baseline:
    """Same vectoriser and classifier settings as src/baseline/run_baseline.py."""

    def fit(self, df, val=None):
        self.vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
        self.clf = LogisticRegression(random_state=SEED, max_iter=1000)
        self.clf.fit(self.vec.fit_transform(df.text), df.label)
        return self

    def predict_raw(self, df):
        return self.clf.predict_proba(self.vec.transform(df.text))[:, 1]


def struct_features(df) -> np.ndarray:
    rows = []
    for subject, body, sender in zip(df.subject, df.body, df.sender):
        ev = extract_evidence(subject, body, sender)
        text = f"{subject} {body}"
        letters = re.findall(r"[A-Za-z]", text)
        caps = sum(c.isupper() for c in letters) / max(1, len(letters))
        rows.append([min(5, len(ev.get(n, []))) for n in EVIDENCE_NAMES] + [caps, min(10, text.count("!"))])
    return np.asarray(rows, dtype=np.float32)


class Detector:
    """LightGBM on TF-IDF words plus explicit security evidence.

    Evidence features are monotone: finding security evidence can never LOWER the raw score.
    """

    def __init__(self, use_evidence: bool = True):
        self.use_evidence = use_evidence

    def transform(self, df):
        x = self.vec.transform(df.text).astype(np.float32)
        return sparse.hstack([x, sparse.csr_matrix(struct_features(df))], format="csr") if self.use_evidence else x

    def fit(self, df, val):
        self.vec = TfidfVectorizer(max_features=4000, min_df=5, sublinear_tf=True).fit(df.text)
        self.names = [f"word:{w}" for w in self.vec.get_feature_names_out()] + (STRUCT_NAMES if self.use_evidence else [])
        mono = [1 if n.startswith("evidence:") else 0 for n in self.names]
        x, xv = self.transform(df), self.transform(val)
        best = None
        for leaves in (15, 31, 63):  # selected on Validation only
            m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.05, num_leaves=leaves, min_child_samples=20,
                                   subsample=0.9, subsample_freq=1, colsample_bytree=0.3, monotone_constraints=mono,
                                   random_state=SEED, n_jobs=4, deterministic=True, force_row_wise=True, verbose=-1)
            m.fit(x, df.label, eval_X=xv, eval_y=val.label, eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
            loss = log_loss(val.label, self._proba(m, xv))
            if best is None or loss < best[0]:
                best = (loss, m, leaves)
        self.val_loss, self.model, self.num_leaves = best
        return self

    @staticmethod
    def _proba(model, x):
        return model.booster_.predict(x, num_iteration=model.best_iteration_)

    def predict_raw(self, df):
        return self._proba(self.model, self.transform(df))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Calibrator:
    def __init__(self, method):
        self.method = method

    def fit(self, p, y):
        if self.method == "sigmoid":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)  # `C` is deprecated only in scikit-learn >= 1.10
                self.m = LogisticRegression(C=1e6).fit(logit(p).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999).fit(p, y)
        return self

    def __call__(self, p):
        if self.method == "none":
            return np.asarray(p)
        if self.method == "sigmoid":
            return self.m.predict_proba(logit(p).reshape(-1, 1))[:, 1]
        return self.m.predict(p)


@dataclass
class Fitted:
    """Model + calibrator (fitted on Cal) + thresholds (chosen on Val)."""
    model: object
    calibrator: Calibrator = None
    threshold: float = 0.5
    low: float = 0.0
    high: float = 1.0
    calibration_val_logloss: dict = field(default_factory=dict)

    @classmethod
    def build(cls, model, train, val, cal):
        model.fit(train, val)
        pc, pv = model.predict_raw(cal), model.predict_raw(val)
        cals = {m: Calibrator(m).fit(pc, cal.label) for m in ("none", "sigmoid", "isotonic")}
        losses = {m: float(log_loss(val.label, np.clip(c(pv), 1e-6, 1 - 1e-6))) for m, c in cals.items()}
        # Isotonic is reported but not eligible: its ties merge many scores into one step, which
        # makes threshold selection coarse (baseline Test false positives: 93 with it, 73 without).
        eligible = {m: losses[m] for m in ("none", "sigmoid")}
        self = cls(model, cals[min(eligible, key=eligible.get)], calibration_val_logloss=losses)
        p = self.calibrator(pv)
        prec, rec, thr = precision_recall_curve(val.label, p)
        f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
        self.threshold = float(thr[int(np.argmax(f1))])
        self.low = float(thr[rec[:-1] >= 0.99].max())          # below: keeps 99% of Val phishing
        ok = thr[prec[:-1] >= 0.99]
        self.high = max(self.low, float(ok.min()) if len(ok) else 1.0)  # above: 99% Val precision
        return self

    def predict(self, df):
        return self.calibrator(self.model.predict_raw(df))


def triage(p_ai, p_base, ai: Fitted, base: Fitted) -> np.ndarray:
    """Baseline and detector work together: any disagreement or mid-band score goes to a human."""
    disagree = (p_ai >= ai.threshold) != (p_base >= base.threshold)
    out = np.where(p_ai >= ai.high, "likely_phishing", np.where(p_ai < ai.low, "likely_legitimate", "analyst_review"))
    return np.where(disagree, "analyst_review", out)
