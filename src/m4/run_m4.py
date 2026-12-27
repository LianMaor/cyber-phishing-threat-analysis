"""Run the full M4 experiment and write every artefact in outputs/m4/.

Usage: python -m src.m4.run_m4
"""
import json
import platform
import time
from importlib.metadata import version

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, log_loss,
                             precision_recall_fscore_support, roc_auc_score)

from .analyze import MODEL_PATH, ROOT, analyse, shap_matrix
from .data import PHISHING_SOURCES, SEED, build_dataset
from .evidence import extract_evidence, redact
from .mitre import map_attack
from .models import Baseline, Detector, Fitted, triage

OUT = ROOT / "outputs" / "m4"
COLORS = {"Baseline (TF-IDF + LR)": "#257de0", "LightGBM + evidence": "#f47230"}
INK, MUTED = "#191919", "#666666"


def ece(y, p, bins=10):
    """Expected calibration error, equal-width bins."""
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((b == k).mean() * abs(y[b == k].mean() - p[b == k].mean()) for k in range(bins) if (b == k).any()))


def metrics(y, p, thr):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": len(y), "support_phishing": int(y.sum()), "threshold": thr, "precision": pr, "recall": rc, "f1": f1,
            "false_positive_rate": fp / (fp + tn), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "roc_auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), "ece_10bin": ece(y, p)}


def group_bootstrap(test, preds, n=1000):
    """95% CIs, resampling whole near-duplicate groups because messages in a group are not independent."""
    rng = np.random.default_rng(SEED)
    codes, y = pd.factorize(test.group)[0], test.label.to_numpy()
    draws = {k: [] for k in preds}
    for _ in range(n):
        w = np.bincount(rng.integers(0, codes.max() + 1, codes.max() + 1), minlength=codes.max() + 1)[codes]
        for k, d in preds.items():
            tp, fp, fn = (w * (d & (y == 1))).sum(), (w * (d & (y == 0))).sum(), (w * (~d & (y == 1))).sum()
            draws[k].append((tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn)))
    arr = {k: np.array(v) for k, v in draws.items()}
    ci = {k: {m: np.percentile(v[:, i], [2.5, 97.5]).tolist() for i, m in enumerate(("precision", "recall", "f1"))}
          for k, v in arr.items()}
    a, b = (arr[k][:, 2] for k in ("ai", "baseline"))
    ci["f1_difference_ai_minus_baseline"] = np.percentile(a - b, [2.5, 97.5]).tolist()
    return ci


def fit_pair(train, val, cal):
    out, secs = {}, {}
    for name, model in (("baseline", Baseline()), ("ai", Detector())):
        t = time.perf_counter()
        out[name] = Fitted.build(model, train, val, cal)
        secs[name] = time.perf_counter() - t
    return out, secs


def cross_source(main):
    """Train on one phishing source + one legitimate source, test on the two sources never seen."""
    res = {}
    for train_src in ({"nazario", "ceas08"}, {"nigerian_fraud", "spamassassin"}):
        d = main[main.source.isin(train_src)]
        t = main[~main.source.isin(train_src) & ~main.group.isin(set(d.group))]
        fitted, _ = fit_pair(d[d.split.isin(["train", "test"])], d[d.split == "val"], d[d.split == "cal"])
        key = f"train={'+'.join(sorted(train_src))} -> test={'+'.join(sorted(t.source.unique()))}"
        res[key] = {k: metrics(t.label, f.predict(t), f.threshold) for k, f in fitted.items()}
    return res


def deletion_test(ai, df, values, n=200, k=5):
    """Faithfulness: deleting the top-k SHAP words should reduce the raw score more than deleting k random words."""
    rng = np.random.default_rng(SEED)
    raw = ai.model.predict_raw(df)
    idx = rng.permutation(np.flatnonzero((raw >= 0.5) & (df.label == 1)))[:n]
    x = ai.model.transform(df.iloc[idx]).tocsr()
    word = np.array([m.startswith("word:") for m in ai.model.names])
    top_x, rnd_x = x.tolil(copy=True), x.tolil(copy=True)
    for r, i in enumerate(idx):
        present = np.array([j for j in x[r].indices if word[j]])
        top_x[r, present[np.argsort(-values[i, present])[:k]]] = 0
        rnd_x[r, rng.choice(present, min(k, len(present)), replace=False)] = 0
    m, orig = ai.model, raw[idx]
    f = lambda z: m._proba(m.model, z.tocsr())
    d_top, d_rnd = orig - f(top_x), orig - f(rnd_x)
    return {"messages": len(idx), "k": k, "mean_drop_top_shap_words": float(d_top.mean()),
            "mean_drop_random_words": float(d_rnd.mean()), "share_top_drop_larger": float((d_top > d_rnd).mean())}


def style(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#cccccc")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def reliability_figure(y, probs):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, (name, p) in zip(axes, probs.items()):
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--")
        b = np.minimum((p * 10).astype(int), 9)
        pts = [(p[b == k].mean(), y[b == k].mean(), (b == k).sum()) for k in range(10) if (b == k).any()]
        ax.plot([q[0] for q in pts], [q[1] for q in pts], color=COLORS[name], lw=0, marker="o", ms=8)
        for px, py, n in pts:
            right = px > 0.85
            ax.annotate(f"n={n}", (px, py), xytext=(-8 if right else 8, -12), textcoords="offset points",
                        fontsize=7.5, color=MUTED, ha="right" if right else "left")
        ax.set(xlim=(-0.03, 1.05), ylim=(-0.08, 1.05), xlabel="Mean calibrated probability in bin")
        style(ax, name)
    axes[0].set_ylabel("Observed phishing rate")
    fig.suptitle("Test calibration (dashed line = perfect)", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=150)
    plt.close(fig)


def shap_figure(names, values, top=20):
    mean = np.abs(values).mean(axis=0)
    order = np.argsort(-mean)[:top][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.barh([names[j] for j in order], mean[order], color="#257de0", height=0.6)
    ax.set_xlabel("Mean |SHAP| on Test (log-odds, before calibration)")
    style(ax, "What drives the LightGBM detector")
    fig.tight_layout()
    fig.savefig(OUT / "shap_global.png", dpi=150)
    plt.close(fig)
    return mean


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data, probe, stats = build_dataset()
    parts = {k: data[data.split == k].reset_index(drop=True) for k in ("train", "val", "cal", "test")}
    test, y = parts["test"], parts["test"].label.to_numpy()
    assert sum(g.group.nunique() for g in parts.values()) == data.group.nunique(), "group leakage"
    stats["split_by_source"] = {k: {s: int(n) for s, n in d.source.value_counts().sort_index().items()} for k, d in parts.items()}
    stats["split_by_label"] = {k: {str(l): int(n) for l, n in d.label.value_counts().sort_index().items()} for k, d in parts.items()}
    data[["id", "source", "label", "group", "split"]].to_csv(OUT / "split_manifest.csv", index=False, lineterminator="\n")

    fitted, train_secs = fit_pair(parts["train"], parts["val"], parts["cal"])
    base, ai = fitted["baseline"], fitted["ai"]
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"baseline": base, "detector": ai}, MODEL_PATH)

    prob, cost, res = {}, {}, {}
    for name, f in fitted.items():
        times = []
        for _ in range(3):
            t = time.perf_counter()
            prob[name] = f.predict(test)
            times.append(time.perf_counter() - t)
        cost[name] = {"fit_seconds_total": train_secs[name], "inference_ms_per_message": 1000 * min(times) / len(test)}
        res[name] = {"test": metrics(y, prob[name], f.threshold),
                     "test_uncalibrated_at_0.5": metrics(y, f.model.predict_raw(test), 0.5),
                     "calibration": {"chosen": f.calibrator.method, "val_logloss_by_method": f.calibration_val_logloss},
                     "recall_or_fpr_by_source": {s: float((prob[name][test.source == s] >= f.threshold).mean())
                                                 for s in sorted(test.source.unique())}}
    res["ai"]["num_leaves"], res["ai"]["trees"] = ai.model.num_leaves, int(ai.model.model.best_iteration_)
    ablation = Fitted.build(Detector(use_evidence=False), parts["train"], parts["val"], parts["cal"])
    res["ablation_lightgbm_words_only"] = {"test": metrics(y, ablation.predict(test), ablation.threshold)}

    pred = {k: prob[k] >= fitted[k].threshold for k in fitted}
    ok = {k: pred[k] == (y == 1) for k in pred}
    b01, b10 = int((ok["ai"] & ~ok["baseline"]).sum()), int((~ok["ai"] & ok["baseline"]).sum())
    comparison = {"group_bootstrap_95ci": group_bootstrap(test, pred),
                  "only_ai_correct": b01, "only_baseline_correct": b10,
                  "mcnemar_exact_p": float(binomtest(b01, b01 + b10).pvalue) if b01 + b10 else 1.0,
                  "mcnemar_note": "Treats messages as independent; prefer the group bootstrap interval."}

    routes = triage(prob["ai"], prob["baseline"], ai, base)
    tri = {"low": ai.low, "high": ai.high, "routes": {r: {"n": int((routes == r).sum()), "share": float((routes == r).mean()),
           "phishing": int(y[routes == r].sum())} for r in ("likely_phishing", "analyst_review", "likely_legitimate")}}

    values, base_value = shap_matrix(ai.model, test)
    raw = ai.model.predict_raw(test)
    additivity = float(np.abs(values.sum(1) + base_value - np.log(raw / (1 - raw))).max())
    names = ai.model.names
    mean = shap_figure(names, values)
    order = np.argsort(-mean)
    x = ai.model.transform(test).toarray()
    corr = [float(np.corrcoef(x[:, j], values[:, j])[0, 1]) if x[:, j].std() and values[:, j].std() else 0.0 for j in order[:40]]
    pd.DataFrame({"feature": [names[j] for j in order[:40]], "mean_abs_shap": mean[order[:40]].round(4),
                  "direction": ["phishing" if c > 0 else "legitimate" for c in corr]}).to_csv(
        OUT / "shap_global.csv", index=False, lineterminator="\n")
    is_ev = np.array([n.startswith("evidence:") for n in names])
    xai = {"max_additivity_error_log_odds": additivity, "deletion_test": deletion_test(ai, test, values),
           "share_of_total_abs_shap_from_evidence_features": float(mean[is_ev].sum() / mean.sum())}
    reliability_figure(y, dict(zip(COLORS, (prob["baseline"], prob["ai"]))))

    ev = [extract_evidence(s, b, f) for s, b, f in zip(test.subject, test.body, test.sender)]
    maps = [{t["technique"]: t["confidence"] for t in map_attack(e)} for e in ev]
    mitre_rows = []
    for tid in sorted({t for m in maps for t in m}):
        row = {"technique": tid}
        for s in sorted(test.source.unique()):
            row[s] = round(float(np.mean([tid in m for m, z in zip(maps, test.source == s) if z])), 4)
        row["medium_or_high_on_legitimate"] = round(float(np.mean([m.get(tid) in ("medium", "high") for m, l in zip(maps, y) if l == 0])), 4)
        mitre_rows.append(row)
    pd.DataFrame(mitre_rows).to_csv(OUT / "mitre_rates_by_source.csv", index=False, lineterminator="\n")
    mitre = {"phishing_with_any_technique": float(np.mean([bool(m) for m, l in zip(maps, y) if l])),
             "legitimate_with_any_technique": float(np.mean([bool(m) for m, l in zip(maps, y) if not l]))}

    p_probe = ai.predict(probe)
    spam = {"note": "Generic spam, no verified phishing label: flag rate, not an error rate.",
            "flag_rate": {s: {"n": int((probe.source == s).sum()), "ai": float((p_probe[probe.source == s] >= ai.threshold).mean()),
                              "baseline": float((base.predict(probe[probe.source == s]) >= base.threshold).mean())}
                          for s in sorted(probe.source.unique())}}

    err = test.assign(p_ai=prob["ai"].round(4), p_baseline=prob["baseline"].round(4), triage=routes)
    err = err[pred["ai"] != (y == 1)].copy()
    err["error"] = np.where(err.label == 1, "FN", "FP")
    err["subject"] = [redact(s)[:120] for s in err.subject]  # bodies hold personal data: look them up by id
    err["top_shap"] = ["; ".join(f"{names[j]}={values[i, j]:+.2f}" for j in np.argsort(-np.abs(values[i]))[:5]) for i in err.index]
    err["words"] = err.text.str.split().str.len()
    err.sort_values(["error", "p_ai"])[["id", "source", "error", "p_ai", "p_baseline", "triage", "words", "subject", "top_shap"]].to_csv(
        OUT / "error_analysis.csv", index=False, lineterminator="\n")

    rng = np.random.default_rng(SEED)
    picks = [i for m in ((pred["ai"] & (y == 1)), (pred["ai"] & (y == 0)), (~pred["ai"] & (y == 1)), (~pred["ai"] & (y == 0)))
             for i in rng.permutation(np.flatnonzero(m))[:3]]
    (OUT / "test_examples_analysis.json").write_text(
        json.dumps(analyse({"baseline": base, "detector": ai}, test.iloc[picks]), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pd.DataFrame({"id": test.id, "label": y, "p_baseline": prob["baseline"].round(6), "p_ai": prob["ai"].round(6),
                  "triage": routes}).to_csv(OUT / "test_predictions.csv", index=False, lineterminator="\n")

    report = {"seed": SEED, "environment": {"python": platform.python_version(), **{p: version(p) for p in (
              "numpy", "pandas", "scikit-learn", "lightgbm", "shap")}}, "dataset": stats, "models": res, "comparison": comparison,
              "cost": cost, "triage": tri, "cross_source": cross_source(data), "xai": xai, "mitre": mitre, "spam_probe": spam}
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "dataset"}, indent=1))


if __name__ == "__main__":
    main()
