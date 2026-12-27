"""Evidence-based MITRE ATT&CK mapping (ATT&CK v20.2) with explicit, ordinal uncertainty.

Techniques come only from evidence found in the message, never from the classifier label.
Confidence is an ordinal rule strength (low/medium/high), NOT a probability.
"""
from .evidence import redact

ATTACK_VERSION = "20.2"
NAMES = {
    "T1566.001": "Phishing: Spearphishing Attachment",
    "T1566.002": "Phishing: Spearphishing Link",
    "T1598": "Phishing for Information",
    "T1598.003": "Phishing for Information: Spearphishing Link",
    "T1684.001": "Social Engineering: Impersonation (formerly T1656)",
    "T1657": "Financial Theft",
}


def map_attack(ev: dict[str, list[str]]) -> list[dict]:
    out = []

    def add(tid, confidence, keys, uncertainty):
        quotes = [f"{k}: {redact(ev[k][0])[:160]}" for k in keys if k in ev]
        out.append({"technique": tid, "name": NAMES[tid], "confidence": confidence,
                    "evidence": quotes, "uncertainty": uncertainty})

    link, action, cred = "suspicious_url" in ev, "link_action" in ev, "credential_request" in ev
    if link:
        add("T1566.002", "high" if action or cred else "medium", ["suspicious_url", "link_action", "credential_request"],
            "The URL was not visited. If the page only harvests credentials, T1598.003 fits better than T1566.002.")
    elif action:
        add("T1566.002", "low", ["link_action"],
            "A link is mentioned but no suspicious URL is visible (it may have been stripped with the HTML).")
    if cred and (link or action):
        add("T1598.003", "high" if link else "medium", ["credential_request", "suspicious_url", "link_action"],
            "Competes with T1566.002: message text cannot show whether the goal is information or system access.")
    elif cred:
        add("T1598", "medium", ["credential_request"], "Request for details without a visible collection channel.")
    if "attachment_mention" in ev:
        add("T1566.001", "low", ["attachment_mention"],
            "Text mentions an attachment, but the datasets contain no attachment or file metadata.")
    if "brand_sender_mismatch" in ev:
        add("T1684.001", "high" if cred or "account_threat" in ev else "medium",
            ["brand_sender_mismatch", "credential_request", "account_threat"],
            "Legitimate third-party senders can also show a brand name; check SPF/DKIM/DMARC.")
    if "money_offer" in ev:
        strong = len({q.lower() for q in ev["money_offer"]}) >= 2 or "secrecy" in ev
        add("T1657", "medium" if strong else "low", ["money_offer", "secrecy"],
            "Intent only: Financial Theft is an Impact technique and no loss is observable in a message.")
    return out
