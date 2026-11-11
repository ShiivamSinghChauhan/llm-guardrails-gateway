"""HTTP API for the gateway.  Run: uvicorn main:app --reload  (docs at /docs)"""

import yaml
from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel, Field

from gateway import POLICY_FILE, handle, save_policy

app = FastAPI(title="LLM Guardrails Gateway")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    system_prompt: str | None = Field(None, description="replaces the policy's system prompt for this request")
    output_schema: dict | None = Field(None, description="JSON Schema the reply must follow")


@app.post("/chat")
def chat(request: ChatRequest) -> dict:
    return handle(request.message, request.system_prompt, request.output_schema)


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
