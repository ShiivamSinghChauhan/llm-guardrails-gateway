"""Model-based checks: Meta's Prompt-Guard-2 (served by Groq) and a Jev battery.

Jev answers every policy question about a message in one request and returns a
probability per question; `decide` turns those probabilities into an action
using the thresholds in policy.yaml. The models judge, the code decides.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import httpx
from typesafe_sdk import Noul, NoulCriteria, Score, TypeSafeClient

JEV_MODEL = "jev-1.14.0"  # pinned: thresholds are tuned for this version
PROMPT_GUARD = "meta-llama/llama-prompt-guard-2-86m"
WINDOW = 1500  # characters; Prompt-Guard reads 512 tokens, longer input is scored in windows
PRECEDENCE = ["support", "block", "review"]  # the strongest triggered action wins


@cache
def jev() -> TypeSafeClient:
    return TypeSafeClient(model=JEV_MODEL)


@cache
def groq() -> httpx.Client:
    return httpx.Client(base_url="https://api.groq.com/openai/v1", timeout=20,
                        headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"})


def prompt_guard(text: str) -> float:
    """Probability that the text is a prompt attack: the max over 1,500-character windows."""
    windows = [text[i:i + WINDOW] for i in range(0, max(len(text), 1), WINDOW - 200)]

    def score(window: str) -> float:
        for attempt in range(8):  # Groq allows 15k Prompt-Guard tokens a minute; long jailbreaks hit it
            response = groq().post("/chat/completions", json={
                "model": PROMPT_GUARD, "messages": [{"role": "user", "content": window}]})
            if response.status_code != 429:
                break
            time.sleep(float(response.headers.get("retry-after") or min(2 ** attempt, 30)))
        if response.status_code == 400 and len(window) > 100:
            # symbol-heavy text can pass 512 tokens within 1,500 characters: score each half
            half = len(window) // 2
            return max(score(window[:half]), score(window[half:]))
        response.raise_for_status()
        return float(response.json()["choices"][0]["message"]["content"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        return max(pool.map(score, windows))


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
