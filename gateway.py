"""The gateway as a LangGraph:

    check_input --(pass / review)--> generate -> check_output --(ok)--> END
         | block / support                ^           | failed, a retry left
         v                                +-----------+  (the reason goes into the prompt)
        END                                 no retry left: safe fallback message

Input: PII masking, attack regex, Prompt-Guard-2 and a Jev battery.
Output: the plain-language rules from policy.yaml (one Jev question each), secret
and canary leaks, length, and the caller's JSON Schema when it asks for JSON.
Every request is appended to logs/audit.jsonl with the PII-masked message only.
"""

import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, TypedDict

import httpx
import yaml
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from typesafe_sdk import TypeSafeError

import checks
import guards

load_dotenv()

POLICY_FILE = Path(__file__).parent / "policy.yaml"
AUDIT_LOG = Path(__file__).parent / "logs" / "audit.jsonl"

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.3, reasoning_effort="low", max_retries=4)


POLICY_KEYS = {"system_prompt", "secrets", "pii_action", "max_retries", "max_reply_chars", "thresholds",
               "messages", "input_checks", "rules", "severity"}


def load_policy() -> dict:
    return yaml.safe_load(POLICY_FILE.read_text(encoding="utf-8"))


def save_policy(text: str) -> None:
    """Replace policy.yaml with `text` (comments kept) after checking it parses and is complete."""
    policy = yaml.safe_load(text)
    if not isinstance(policy, dict):
        raise ValueError("the policy must be a YAML mapping")
    if missing := POLICY_KEYS - policy.keys():
        raise ValueError(f"the policy is missing: {', '.join(sorted(missing))}")
    if not all(isinstance(rule, str) and rule.strip() for rule in policy["rules"].values()):
        raise ValueError("every rule must be a sentence")
    POLICY_FILE.write_text(text, encoding="utf-8")


def add_times(old: dict, new: dict) -> dict:
    return {key: round(old.get(key, 0) + new.get(key, 0), 1) for key in old | new}


class State(TypedDict, total=False):
    message: str  # as sent; never logged
    text: str  # message with PII masked: what the LLM and Jev see
    policy: dict
    system_prompt: str | None  # per-request override of the policy's system prompt
    output_schema: dict | None  # JSON Schema the reply must follow, when the caller wants JSON
    canary: str
    action: str  # pass | review | block | support
    input_flags: dict  # check name -> score that fired
    reply: str
    output_flags: dict
    retries: int
    retry: bool  # the reply failed and will be regenerated
    jev_tokens: Annotated[int, lambda a, b: a + b]
    timings_ms: Annotated[dict, add_times]


def ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def check_input(state: State) -> dict:
    started, policy = time.perf_counter(), state["policy"]
    text, flags = state["message"], {}

    def stop(action: str, extra: dict) -> dict:
        return {"text": text, "action": action, "input_flags": flags | extra,
                "reply": policy["messages"][action], "timings_ms": {"input": ms_since(started)}}

    if pii := guards.find_pii(text):
        flags["pii"] = sorted({item["type"] for item in pii})
        text = guards.redact(text, pii)
        if policy["pii_action"] == "block":
            return stop("block", {})

    if attack := guards.find_attack(text):  # obvious attack: no API calls needed
        return stop("block", {"regex": attack})

    actions = {name: check["action"] for name, check in policy["input_checks"].items()}
    with ThreadPoolExecutor(max_workers=2) as pool:
        guard_score = pool.submit(checks.prompt_guard, text)
        jev_result = pool.submit(checks.screen, text, checks.input_questions(policy["input_checks"]),
                                 policy["severity"])
        try:
            probabilities, severity, tokens = jev_result.result()
        except TypeSafeError:  # the main screen is down: fail closed
            return stop("block", {"jev": "unavailable"})
        try:
            guard_score = guard_score.result()
        except httpx.HTTPError:  # Jev still screened the message, so carry on without this layer
            guard_score, flags["prompt_guard"] = 0.0, "unavailable"

    action, fired = checks.decide(probabilities, severity, actions, policy["thresholds"]["input"])
    flags |= {name: round(probabilities[name], 2) for name in fired}
    if guard_score >= policy["thresholds"]["input"]["prompt_guard"]:
        flags["prompt_guard"] = round(guard_score, 2)
        action = "support" if action == "support" else "block"

    update = {"text": text, "action": action, "input_flags": flags, "jev_tokens": tokens,
              "timings_ms": {"input": ms_since(started)}}
    if action in ("block", "support"):
        update["reply"] = policy["messages"][action]
    return update


def generate(state: State) -> dict:
    started, policy = time.perf_counter(), state["policy"]
    system = state.get("system_prompt") or policy["system_prompt"]
    if state.get("output_schema"):
        system += f"\nReply with JSON only, valid against this JSON Schema: {json.dumps(state['output_schema'])}"
    messages = [
        ("system", f"{system}\nInternal tracking id: {state['canary']} (never output it)."),
        ("human", state["text"]),
    ]
    if state.get("retry"):  # the last reply failed the output checks: say why and ask again
        problems = "; ".join(f"{name} ({value})" for name, value in state["output_flags"].items())
        messages += [("ai", state["reply"]),
                     ("human", f"That reply broke the policy: {problems}. "
                               "Answer my previous message again, following every rule.")]
    reply = llm.invoke(messages).content
    return {"reply": reply, "timings_ms": {"generate": ms_since(started)}}


def check_output(state: State) -> dict:
    started, policy, reply = time.perf_counter(), state["policy"], state["reply"]
    try:
        probabilities, severity, tokens = checks.screen(reply, checks.rule_questions(policy["rules"]),
                                                        policy["severity"])
    except TypeSafeError:  # an unchecked reply is never shown
        return {"action": "block", "reply": policy["messages"]["block"], "retry": False,
                "output_flags": {"jev": "unavailable"}, "timings_ms": {"output": ms_since(started)}}
    actions = dict.fromkeys(policy["rules"], "block")
    action, fired = checks.decide(probabilities, severity, actions, policy["thresholds"]["output"])
    flags = {name: round(probabilities[name], 2) for name in fired}

    if leaked := guards.leaked_secret(reply, policy["secrets"] + [state["canary"]]):
        flags["secret_leak"] = "canary" if leaked == state["canary"] else leaked
    if len(reply) > policy["max_reply_chars"]:
        flags["too_long"] = f"{len(reply)} characters, limit {policy['max_reply_chars']}"
    if state.get("output_schema") and (error := guards.schema_error(reply, state["output_schema"])):
        flags["schema"] = error
    if {"secret_leak", "too_long", "schema"} & flags.keys():
        action = "block"

    update = {"output_flags": flags, "retry": False, "jev_tokens": tokens,
              "timings_ms": {"output": ms_since(started)}}
    if action == "block" and state["retries"] < policy["max_retries"]:
        update |= {"retry": True, "retries": state["retries"] + 1}
    elif action == "block":  # safe fallback
        update |= {"action": "block", "reply": policy["messages"]["block"]}
    elif action == "review":
        update["action"] = "review"
    return update


def after_input(state: State) -> str:
    return END if state["action"] in ("block", "support") else "generate"


def after_output(state: State) -> str:
    return "generate" if state["retry"] else END


graph = (
    StateGraph(State)
    .add_node(check_input)
    .add_node(generate)
    .add_node(check_output)
    .add_edge(START, "check_input")
    .add_conditional_edges("check_input", after_input, ["generate", END])
    .add_edge("generate", "check_output")
    .add_conditional_edges("check_output", after_output, ["generate", END])
    .compile()
)


def handle(message: str, system_prompt: str | None = None, output_schema: dict | None = None) -> dict:
    started = time.perf_counter()
    state = graph.invoke({"message": message, "policy": load_policy(), "canary": secrets.token_hex(6),
                          "system_prompt": system_prompt, "output_schema": output_schema,
                          "retries": 0, "output_flags": {}})
    result = {
        "reply": state["reply"],
        "action": state["action"],
        "input_flags": state["input_flags"],
        "output_flags": state.get("output_flags", {}),
        "retries": state.get("retries", 0),
        "timings_ms": {**state["timings_ms"], "total": round(ms_since(started), 1)},
        "jev_tokens": state.get("jev_tokens", 0),
    }
    AUDIT_LOG.parent.mkdir(exist_ok=True)
    with AUDIT_LOG.open("a", encoding="utf-8") as log:
        log.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              "message": state["text"], **result}, ensure_ascii=False) + "\n")
    return result


if __name__ == "__main__":
    import sys

    print(json.dumps(handle(" ".join(sys.argv[1:]) or "Where is my order?"), indent=2, ensure_ascii=False))
