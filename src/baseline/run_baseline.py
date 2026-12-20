import json
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    data_path = repo_root / "samples" / "sample_inputs.csv"
    output_path = repo_root / "samples" / "sample_baseline_output.json"

    df = pd.read_csv(data_path).drop_duplicates(subset=["subject", "body", "url"]).copy()
    df["text"] = (
        df["subject"].fillna("")
        + " "
        + df["body"].fillna("")
        + " "
        + df["url"].fillna("")
    ).str.strip()

    X = df["text"].tolist()
    y = df["label"].astype(int).tolist()

    # Split into Train / Validation / Test upfront to prevent data leakage
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
    )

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
