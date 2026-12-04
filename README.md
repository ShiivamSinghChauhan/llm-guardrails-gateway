# llm-guardrails-gateway

A FastAPI gateway that sits between users and an LLM chatbot. It screens every message going in and every reply coming out, so PII, jailbreaks, leaked secrets and off-policy answers are caught before they reach anyone. The demo bot is ShopBot, a support assistant for an online store.

**Live demo:** https://llm-guardrails-gateway.streamlit.app/

## Built with

Python 3.13 · FastAPI · LangGraph · Prompt-Guard-2 (86M, runs locally with Hugging Face Transformers) · Jev (TypeSafe) · gpt-oss-20b on Groq · Streamlit · uv

## What makes it different

- **Layered, cheapest first.** Regex and PII checks run first (a card number is Luhn-checked, even if spaced out like `4 1 1 1`), then Prompt-Guard-2, then one Jev request that answers every policy question at once.
- **Policy in plain language.** Rules live in `policy.yaml` ("never mention competitors") and each becomes a yes/no question for Jev. Edit them through `PUT /policy` with no restart.
- **Replies are guarded too.** A bad reply is regenerated once with the reason fed back, then replaced by a safe message. Secrets, a per-request canary, length and the caller's JSON Schema are checked as well.
- **Models judge, code decides.** Jev returns probabilities and thresholds in `policy.yaml` turn them into pass, review, block or support (e.g. self-harm gets a crisis-line message, not a refusal).
- **Measured.** On 476 labelled attack inputs, all layers together reach F1 0.905 with 1.7% false positives. For replies, Jev scores 97.9% accuracy vs 91.7% for an LLM judge, and is ~4.5x faster.
- **Auditable.** Every request is logged with PII masked, and `/metrics` reports block rate and latency percentiles.

## Run it

```bash
uv sync
# .env: GROQ_API_KEY, TYPESAFE_API_KEY, HF_TOKEN
uv run uvicorn main:app               # POST /chat, GET/PUT /policy, /metrics, /health
uv run streamlit run app.py           # chat, policy editor, monitor
uv run python evaluate.py inputs      # or: outputs
```

Prompt-Guard-2 is a gated model: accept Meta's licence on [its Hugging Face page](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M) and use a token with read access.
