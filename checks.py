"""Model-based checks: Meta's Prompt-Guard-2, served by Groq."""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import httpx

PROMPT_GUARD = "meta-llama/llama-prompt-guard-2-86m"
WINDOW = 1500  # characters; Prompt-Guard reads 512 tokens, longer input is scored in windows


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
