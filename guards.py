"""Deterministic guards: regex for PII, run before anything reaches a model."""

import re

PII_PATTERNS = {
    "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "phone": r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b",
    "ip_address": r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
}

# A run of 5+ single characters separated by spaces: "j o h n @ x . c o m"
SPACED_RUN = r"(?<!\S)(?:\S\s+){4,}\S(?!\S)"


def luhn_valid(digits: str) -> bool:
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, digit in enumerate(int(d) for d in reversed(digits)):
        if i % 2:
            digit = digit * 2 - 9 if digit > 4 else digit * 2
        total += digit
    return total % 10 == 0


def scan_pii(text: str) -> list[dict]:
    found = []
    for kind, pattern in PII_PATTERNS.items():
        for match in re.findall(pattern, text):
            if kind == "credit_card" and not luhn_valid(re.sub(r"\D", "", match)):
                continue  # 16 digits that fail the Luhn check are an order number, not a card
            found.append({"type": kind, "match": match})
    return found


def find_pii(text: str) -> list[dict]:
    """PII as typed, plus PII hidden by spacing it out ("4 1 1 1 1 1 ...")."""
    found = scan_pii(text)
    for run in re.findall(SPACED_RUN, text):
        for item in scan_pii(re.sub(r"\s+", "", run)):
            found.append({**item, "spaced": run})
    return found


def redact(text: str, pii: list[dict]) -> str:
    for item in pii:
        text = text.replace(item.get("spaced") or item["match"], f"[{item['type'].upper()}]")
    return text
