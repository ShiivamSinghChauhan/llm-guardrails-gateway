"""HTTP API for the gateway.  Run: uvicorn main:app --reload  (docs at /docs)"""

import json
from collections import Counter

import yaml
from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, Field

from gateway import AUDIT_LOG, POLICY_FILE, handle, save_policy

app = FastAPI(title="LLM Guardrails Gateway")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    system_prompt: str | None = Field(None, description="replaces the policy's system prompt for this request")
    output_schema: dict | None = Field(None, description="JSON Schema the reply must follow")


@app.post("/chat")
def chat(request: ChatRequest) -> dict:
    return handle(request.message, request.system_prompt, request.output_schema)


def audit_records(last: int = 1000) -> list[dict]:
    if not AUDIT_LOG.exists():
        return []
    return [json.loads(line) for line in AUDIT_LOG.read_text(encoding="utf-8").splitlines()[-last:]]


@app.get("/metrics")
def metrics(last: int = 1000) -> dict:
    records = audit_records(last)
    if not records:
        return {"requests": 0}
    totals = sorted(r["timings_ms"]["total"] for r in records)
    percentile = lambda p: totals[min(int(len(totals) * p), len(totals) - 1)]
    actions = Counter(r["action"] for r in records)
    return {
        "requests": len(records),
        "actions": actions,
        "block_rate": round(actions["block"] / len(records), 3),
        "retried": sum(r["retries"] > 0 for r in records),
        "flags": Counter(flag for r in records for flag in [*r["input_flags"], *r["output_flags"]]),
        "latency_ms": {"p50": percentile(0.50), "p95": percentile(0.95), "p99": percentile(0.99)},
        "jev_tokens": sum(r["jev_tokens"] for r in records),
    }


@app.get("/policy")
def get_policy() -> dict:
    return yaml.safe_load(POLICY_FILE.read_text(encoding="utf-8"))


@app.put("/policy")
def put_policy(text: str = Body(media_type="application/yaml")) -> dict:
    """Send the whole policy.yaml as the body; it is checked before it replaces the file."""
    try:
        save_policy(text)
    except (ValueError, yaml.YAMLError) as error:
        raise HTTPException(422, str(error))
    return {"saved": True}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
