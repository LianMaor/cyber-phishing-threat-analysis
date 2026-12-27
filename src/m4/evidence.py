"""Explicit, human-readable security evidence, shared by the model features and the ATT&CK mapping."""
import re
from email.utils import parseaddr
from urllib.parse import urlsplit

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

TEXT_PATTERNS = {
    "credential_request": r"\b(?:verify|confirm|update|validate|enter|provide|submit|re-?activate|restore)\b[^.\n]{0,50}\b(?:account|password|passcode|identity|credentials?|log-?in|billing|payment details|card|mailbox|pin)\b",
    "urgency": r"\b(?:urgent(?:ly)?|immediate(?:ly)?|as soon as possible|within \d+ (?:hours?|days?)|in \d+ hours?|final (?:notice|warning)|expires? (?:today|soon)|act now)\b",
    "account_threat": r"\b(?:account|mailbox|access|service|profile)\b[^.\n]{0,50}\b(?:suspend\w*|suspension|deactivat\w*|terminat\w*|limited|locked|closed|disabled|restricted|interrupt\w*)\b|\bunusual (?:sign-?in|activity|log-?in)\b",
    "link_action": r"\b(?:click (?:here|below|on the|the)|follow (?:the|this) link|log ?in here|sign in here|visit the link)\b",
    "attachment_mention": r"\b(?:see|find|open|view|download)\b[^.\n]{0,25}\b(?:attached|attachment)\b|\battached (?:file|document|invoice|quotation|form)\b",
    "money_offer": r"\b(?:(?:million|billion)\b[^.\n]{0,30}\b(?:dollars?|usd|pounds?|euros?)|next of kin|inheritance|beneficiary|transfer (?:of )?(?:the |this )?(?:funds?|money|sum)|\d+ ?(?:%|percent) of the (?:total|sum|fund|money)|lottery|foreign partner)\b",
    "secrecy": r"\b(?:strictly confidential|utmost (?:secrecy|confidence|confidentiality)|top secret|keep this (?:confidential|secret))\b",
    "generic_greeting": r"\bdear (?:customer|user|client|member|friend|sir|madam|account holder|valued)\b",
}
PATTERNS = {name: re.compile(p, re.I) for name, p in TEXT_PATTERNS.items()}

SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "ow.ly", "t.co", "is.gd", "cutt.ly", "rebrand.ly"}
HOST_WORDS = re.compile(r"(?:log-?in|verify|secure|account|update|auth|confirm|signin|webscr|billing)", re.I)
BRANDS = [
    "paypal", "ebay", "amazon", "apple", "microsoft", "office365", "outlook", "netflix", "dhl", "fedex",
    "usps", "chase", "wells fargo", "bank of america", "citibank", "hsbc", "facebook", "google", "dropbox",
    "docusign", "linkedin", "wetransfer", "adobe", "americanexpress", "american express",
]
EVIDENCE_NAMES = list(TEXT_PATTERNS) + ["suspicious_url", "brand_sender_mismatch"]


def url_reasons(url: str) -> list[str]:
    """Return the concrete reasons a URL looks suspicious; an ordinary URL returns []."""
    try:
        parts = urlsplit(url if "://" in url else "http://" + url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return ["malformed URL"]
    reasons = []
    if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", host):
        reasons.append("IP address used as host")
    if host in SHORTENERS:
        reasons.append("URL shortener")
    if "xn--" in host:
        reasons.append("punycode host")
    if "@" in parts.netloc:
        reasons.append("'@' inside the authority part")
    if HOST_WORDS.search(host):
        reasons.append("credential/security wording in host name")
    return reasons


def brand_mismatch(sender: str) -> str | None:
    """Known brand in the display name while the address domain does not contain it."""
    name, addr = parseaddr(sender or "")
    if "@" not in addr:
        return None
    domain = addr.rsplit("@", 1)[1].lower()
    for brand in BRANDS:
        if re.search(rf"\b{re.escape(brand)}\b", name, re.I) and brand.replace(" ", "") not in domain.replace("-", ""):
            return f"display name '{name.strip()}' but domain '{domain}'"
    return None


def redact(text: str) -> str:
    """Defang URLs and mask addresses / long numbers before anything is written to disk."""
    text = EMAIL_RE.sub("[email]", text)
    text = URL_RE.sub(lambda m: re.sub("http", "hxxp", m.group(0), flags=re.I).replace(".", "[.]"), text)
    text = re.sub(r"\+?\d[\d\s().-]{7,}\d", "[number]", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_evidence(subject: str, body: str, sender: str = "") -> dict[str, list[str]]:
    """Map each evidence type to the literal strings that triggered it."""
    text = f"{subject}\n{body}"
    found = {name: [m.group(0) for m in rx.finditer(text)] for name, rx in PATTERNS.items()}
    found["suspicious_url"] = [
        f"{u} ({'; '.join(r)})" for u in dict.fromkeys(URL_RE.findall(text)) if (r := url_reasons(u))
    ]
    mismatch = brand_mismatch(sender)
    found["brand_sender_mismatch"] = [mismatch] if mismatch else []
    return {k: v for k, v in found.items() if v}
