import numpy as np

from src.m4.data import near_duplicate_groups, normalise
from src.m4.evidence import extract_evidence, redact, url_reasons
from src.m4.mitre import map_attack


def ids(subject, body, sender=""):
    return {t["technique"]: t["confidence"] for t in map_attack(extract_evidence(subject, body, sender))}


def test_benign_message_gets_no_technique():
    assert ids("Team lunch", "Are you joining lunch at 12:30 today? https://docs.python.org/3/") == {}


def test_credential_link_keeps_competing_hypotheses():
    got = ids("Alert", "Verify your account now: http://192.0.2.7/login")
    assert got["T1566.002"] == "high" and got["T1598.003"] == "high"


def test_attachment_and_link_wording_alone_stay_low():
    assert ids("Quote", "Please see the attached file") == {"T1566.001": "low"}
    assert ids("Hi", "click here") == {"T1566.002": "low"}


def test_impersonation_needs_a_domain_mismatch():
    assert "T1684.001" in ids("x", "y", '"PayPal" <a@evil.example>')
    assert "T1684.001" not in ids("x", "y", '"PayPal" <service@paypal.com>')


def test_url_reasons():
    assert url_reasons("http://10.0.0.1/a") and url_reasons("https://bit.ly/x")
    assert url_reasons("https://www.python.org/downloads") == []


def test_redaction_and_normalisation():
    out = redact("mail bob@corp.com or http://evil.com/a call +1 (555) 123-4567")
    assert "bob@" not in out and "http://" not in out and "4567" not in out
    assert normalise("Hi", "see http://a.example/x bob@b.com 2008 jose@monkey.org") == "hi see"


def test_near_duplicates_grouped_and_unrelated_kept_apart():
    base = " ".join(f"w{i}" for i in range(100))
    other = " ".join(f"z{i}" for i in range(99)) + " w1"
    g = near_duplicate_groups([base, base + " extra", other], ["", "", ""])
    assert g[0] == g[1] != g[2]


def test_one_shared_shingle_does_not_merge_unrelated_messages():
    """Regression: a weak hash family merged thousands of messages sharing one phrase."""
    texts = [" ".join(f"m{k}x{i}" for i in range(150)) + " if you have any questions" for k in range(300)]
    assert len(np.unique(near_duplicate_groups(texts, [""] * 300))) == 300
