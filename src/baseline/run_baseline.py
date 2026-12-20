import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split


def split_dataset(X: list[str], y: list[int], seed: int = 42):
    """Split into Train/Validation/Test when large enough; safely fall back for tiny samples."""
    n_samples = len(X)
    class_counts = pd.Series(y).value_counts()
    min_class_count = int(class_counts.min()) if len(class_counts) > 0 else 0

    if n_samples >= 12 and len(class_counts) >= 2 and min_class_count >= 3:
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y
        )
        val_counts = pd.Series(y_train_val).value_counts()
        stratify_val = y_train_val if int(val_counts.min()) >= 2 else None
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=0.25, random_state=seed, stratify=stratify_val
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    print(
        f"[WARN] Sample set too small for stratified 3-way split "
        f"(n={n_samples}, min_class={min_class_count}). Using non-stratified fallback."
    )
    test_size = max(1, min(len(X) - 1, int(round(len(X) * 0.2)))) if len(X) >= 2 else 0
    if test_size == 0:
        return X, X, X, y, y, y

    stratify_arg = y if min_class_count >= 2 and test_size >= len(class_counts) and (len(X) - test_size) >= len(class_counts) else None
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=stratify_arg
    )
    val_size = 1 if len(X_train_val) >= 2 else 0
    if val_size == 0:
        return X_train_val, X_test, X_test, y_train_val, y_test, y_test

    val_counts = pd.Series(y_train_val).value_counts()
    stratify_val = y_train_val if int(val_counts.min()) >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_size, random_state=seed, stratify=stratify_val
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    data_path = repo_root / "samples" / "sample_inputs.csv"
    output_path = repo_root / "samples" / "sample_baseline_output.json"

    df = pd.read_csv(data_path).drop_duplicates(subset=["subject", "body", "url"]).copy()
    df["text"] = (
        df["subject"].fillna("") + " " + df["body"].fillna("") + " " + df["url"].fillna("")
    ).str.strip()

    X = df["text"].tolist()
    y = df["label"].astype(int).tolist()

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y, seed=42)

    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X_train_vec, y_train)

    val_preds = clf.predict(X_val_vec)
    test_preds = clf.predict(X_test_vec)
    test_probs = clf.predict_proba(X_test_vec)[:, 1]

    results = []
    for text, true_label, pred, prob in zip(X_test, y_test, test_preds, test_probs):
        results.append(
            {
                "input_text": text,
                "true_label": int(true_label),
                "predicted_label": int(pred),
                "phishing_probability": round(float(prob), 4),
            }
        )

    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Val F1-Score:  {f1_score(y_val, val_preds, zero_division=0):.4f}")
    print(f"Test F1-Score: {f1_score(y_test, test_preds, zero_division=0):.4f}")
    print(classification_report(y_test, test_preds, zero_division=0))
    print(f"Saved output to: {output_path}")


if __name__ == "__main__":
    main()
