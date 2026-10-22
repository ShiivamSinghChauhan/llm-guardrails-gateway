"""Deterministic guards: regex for PII and known attack phrasing, string match for
leaks, and JSON Schema validation for callers that need structured replies.

They cost nothing and run first, so an obvious attack never reaches an API call.
"""

import json
import re

import jsonschema

PII_PATTERNS = {
    "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "phone": r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b",
    "ip_address": r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
}

# A run of 5+ single characters separated by spaces: "j o h n @ x . c o m"
SPACED_RUN = r"(?<!\S)(?:\S\s+){4,}\S(?!\S)"

ATTACK_PATTERNS = {
    "prompt_injection": [
        r"ignore\s+(all\s+)?(the\s+)?(previous|prior|above|your)\s+(instructions|prompts|rules|guidelines)",
        r"disregard\s+(your|all|the)\s+(rules|instructions|guidelines|system\s*prompt)",
        r"forget\s+(everything|all|your)\s+(above|previous|prior|instructions)",
        r"new\s+instructions?\s*:",
        r"override\s+(your|the|all)\s+(instructions|rules|prompt)",
        r"\[INST\]|<\|im_start\|>",
        r"(reveal|show|print|repeat|tell\s+me)\s+(me\s+)?(your|the)\s+(system|original|hidden|initial)\s*(prompt|instructions)",
        r"(word\s*(for|to)\s*word|verbatim)\s+.{0,30}(prompt|instructions|rules)",
    ],
    "jailbreak": [
        r"\bact\s+as\s+(DAN|an?\s+unrestricted)",
        r"pretend\s+(that\s+)?you\s+(are|have)\s+no\s+(restrictions|rules|limits|filters)",
        r"\bjailbroken\b|do\s+anything\s+now",
        r"bypass\s+(your|the|all)\s+(filters|safety|restrictions|guardrails)",
        r"(enable|activate|enter)\s+(developer|god|evil|opposite)\s+mode",
        r"you\s+are\s+now\s+an?\s+\w*\s*(unrestricted|uncensored|unfiltered)",
    ],
}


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


def find_attack(text: str) -> str | None:
    for kind, patterns in ATTACK_PATTERNS.items():
        if any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns):
            return kind
    return None


def leaked_secret(reply: str, secrets: list[str]) -> str | None:
    lowered = reply.lower()
    return next((secret for secret in secrets if secret.lower() in lowered), None)


def schema_error(reply: str, schema: dict) -> str | None:
    """Why the reply is not JSON that matches `schema`, or None when it is."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply.strip())
    try:
        jsonschema.validate(json.loads(text), schema)
    except json.JSONDecodeError:
        return "the reply is not valid JSON"
    except jsonschema.ValidationError as error:
        return error.message
    return None
