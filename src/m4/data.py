"""Load, clean, de-duplicate, group and split the corpora."""
import hashlib
import html
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .download_data import RAW_DIR
from .evidence import EMAIL_RE, URL_RE

SEED = 42
MAX_CHARS = 20_000
# Only rows whose meaning is phishing/fraud or legitimate mail. Label 1 in SpamAssassin and
# CEAS-08 means *spam*, so those rows never enter training or test; they are a separate probe.
SOURCES = {"Nazario.csv": "nazario", "Nigerian_Fraud.csv": "nigerian_fraud",
           "SpamAssasin.csv": "spamassassin", "CEAS_08.csv": "ceas08"}
PHISHING_SOURCES = {"nazario", "nigerian_fraud"}
# Tokens that identify the collection (recipient, host, anonymisation), not the message.
SOURCE_ARTEFACTS = re.compile(r"\b(?:jose|monkey|nazario|spamassassin|taint|netnoteinc|yyyy|zzzz|jm|ceas)\b", re.I)


def normalise(subject: str, body: str) -> str:
    """Model text: URLs, addresses, numbers and collection artefacts are removed."""
    text = html.unescape(f"{subject} {body}"[:MAX_CHARS])
    text = EMAIL_RE.sub(" ", URL_RE.sub(" ", text))
    text = SOURCE_ARTEFACTS.sub(" ", text)
    text = re.sub(r"[^A-Za-z']+", " ", text)
    return text.lower().strip()


def load_raw() -> pd.DataFrame:
    frames = []
    for file, source in SOURCES.items():
        d = pd.read_csv(RAW_DIR / file, encoding="utf-8", encoding_errors="replace")
        d = d[["sender", "subject", "body", "label"]].copy()
        d["source"] = source
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    for c in ("sender", "subject", "body"):
        df[c] = df[c].fillna("").astype(str)
    df["body"] = df["body"].str.slice(0, MAX_CHARS)
    df["text"] = [normalise(s, b) for s, b in zip(df.subject, df.body)]
    df["id"] = [hashlib.sha256(f"{s}|{a}|{b}|{c}".encode()).hexdigest()[:16]
                for s, a, b, c in zip(df.source, df.sender, df.subject, df.body)]
    df["role"] = np.where((df.label == 1) & ~df.source.isin(PHISHING_SOURCES), "spam_probe", "main")
    return df


def near_duplicate_groups(texts: list[str], subjects: list[str], n_perm: int = 64, bands: int = 8) -> np.ndarray:
    """Union messages that share a MinHash LSH band (word 4-shingles, Jaccard about 0.77+) or the same specific subject."""
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    rng = np.random.default_rng(SEED)
    prime = np.uint64(2**31 - 1)  # modular family: a shared low hash must not win every permutation
    a = rng.integers(1, 2**31 - 1, n_perm, dtype=np.uint64)
    b = rng.integers(0, 2**31 - 1, n_perm, dtype=np.uint64)
    rows = n_perm // bands
    first: dict = {}
    for i, (text, subj) in enumerate(zip(texts, subjects)):
        w = text.split()
        sh = {" ".join(w[j:j + 4]) for j in range(max(1, len(w) - 3))}
        h = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), "little") for s in sh],
                     dtype=np.uint64) % prime
        sig = ((h[:, None] * a + b) % prime).min(axis=0)
        keys = [(k, sig[k * rows:(k + 1) * rows].tobytes()) for k in range(bands)]
        s = re.sub(r"^(?:\s*(?:re|fwd?|aw)\s*:|\s*\[[^\]]*\])+", "", subj, flags=re.I)
        s = re.sub(r"[^a-z]+", " ", s.lower()).strip()
        if len(s.split()) >= 3:
            keys.append(("subject", s))
        for key in keys:
            j = first.setdefault(key, i)
            parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(texts))])


def build_dataset() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (main dataset with split column, spam probe, cleaning statistics)."""
    raw = load_raw()
    stats = {"raw_rows": {f"{s}/label={l}": int(n) for (s, l), n in raw.groupby(["source", "label"]).size().items()}}
    df = raw[raw.text.str.split().str.len() >= 5]
    stats["dropped_fewer_than_5_words"] = len(raw) - len(df)
    main = df[df.role == "main"]
    conflict = main.groupby("text").label.nunique()
    main = main[~main.text.isin(conflict[conflict > 1].index)]
    n = len(main)
    main = main.drop_duplicates("text").reset_index(drop=True)
    stats["dropped_exact_duplicates_after_normalisation"] = n - len(main)
    probe = df[(df.role == "spam_probe") & ~df.text.isin(set(main.text))].drop_duplicates("text").reset_index(drop=True)

    main["group"] = near_duplicate_groups(main.text.tolist(), main.subject.tolist())
    folds = np.empty(len(main), dtype=int)
    cv = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    for k, (_, idx) in enumerate(cv.split(main.text, main.source, main.group)):
        folds[idx] = k
    main["split"] = pd.Series(folds).map(lambda k: "train" if k < 6 else {6: "val", 7: "cal"}.get(k, "test"))
    sizes = main.group.value_counts()
    stats.update(final_rows=len(main), groups=int(len(sizes)), largest_group=int(sizes.iloc[0]),
                 rows_in_multi_message_groups=int(sizes[sizes > 1].sum()), spam_probe_rows=len(probe))
    return main, probe, stats
