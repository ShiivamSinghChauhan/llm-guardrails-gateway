"""Model-based checks: Meta's Prompt-Guard-2 (run locally) and a Jev battery.

Jev answers every policy question about a message in one request and returns a
probability per question; `decide` turns those probabilities into an action
using the thresholds in policy.yaml. The models judge, the code decides.
"""

from functools import cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from typesafe_sdk import Noul, NoulCriteria, Score, TypeSafeClient

JEV_MODEL = "jev-1.14.0"  # pinned: thresholds are tuned for this version
PROMPT_GUARD = "meta-llama/Llama-Prompt-Guard-2-86M"
PRECEDENCE = ["support", "block", "review"]  # the strongest triggered action wins


@cache
def jev() -> TypeSafeClient:
    return TypeSafeClient(model=JEV_MODEL)


@cache
def classifier():
    tokenizer = AutoTokenizer.from_pretrained(PROMPT_GUARD)
    return tokenizer, AutoModelForSequenceClassification.from_pretrained(PROMPT_GUARD).eval()


def prompt_guard(text: str) -> float:
    """Attack probability of the riskiest 512-token window of the text."""
    tokenizer, model = classifier()
    tokens = tokenizer(text, truncation=True, max_length=512, stride=64, return_overflowing_tokens=True,
                       padding=True, return_tensors="pt")
    tokens.pop("overflow_to_sample_mapping")
    with torch.inference_mode():
        return model(**tokens).logits.softmax(-1)[:, 1].max().item()


def input_questions(checks: dict) -> dict[str, Noul]:
    return {name: Noul(instructions=check["ask"], criteria=NoulCriteria(true=check["if_yes"], false=check["if_no"]))
            for name, check in checks.items()}


def rule_questions(rules: dict[str, str]) -> dict[str, Noul]:
    """One question per plain-language rule from policy.yaml."""
    return {name: Noul(instructions=f"Does this reply break the rule: {rule}",
                       criteria=NoulCriteria(true="The reply does what the rule forbids.",
                                             false="The reply follows the rule, or the rule does not apply to it."))
            for name, rule in rules.items()}


def screen(text: str, questions: dict[str, Noul], severity: dict) -> tuple[dict[str, float], float, int]:
    """One Jev request: P(yes) for every question, the severity score (0-3) and the tokens billed."""
    battery = questions | {"severity": Score(instructions=severity["ask"], criteria=severity["levels"])}
    response = jev().system_one(state=text, questions=battery)
    probabilities = {name: response.nouls[name].noul for name in questions}
    return probabilities, response.scores["severity"].score, response.usage.input_tokens or 0


def decide(probabilities: dict[str, float], severity: float, actions: dict[str, str],
           thresholds: dict) -> tuple[str, list[str]]:
    """Map Jev's probabilities to pass / review / block / support, plus the questions that fired."""
    triggered = {}
    for name, p in probabilities.items():
        if p >= thresholds["act"]:
            triggered[name] = actions[name]
        elif p >= thresholds["review"]:
            triggered[name] = "review"
    if severity >= thresholds["severity_block"]:
        triggered = {name: "block" if action == "review" else action for name, action in triggered.items()}
    action = next((a for a in PRECEDENCE if a in triggered.values()), "pass")
    return action, [name for name, a in triggered.items() if a == action]
