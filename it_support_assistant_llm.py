"""LLM-backed IT support demo; run with `python3 it_support_assistant_llm.py`."""

import json
import os
import re
import sys
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from it_support_assistant import (
    KNOWLEDGE_BASE,
    UNKNOWN_RESPONSE,
    WIFI_RESPONSE,
    create_it_ticket,
    format_response,
    handle_question as handle_question_with_rules,
)


_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
_CONFIG_KEYS = ("IT_LLM_API_KEY", "IT_LLM_MODEL", "IT_LLM_BASE_URL")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _load_env_file(path: str = _ENV_PATH) -> None:
    """Load model and API settings from .env without overriding the shell.

    Only the known configuration keys are applied, and values already present
    in the process environment win. The API key stays out of source code.
    """
    try:
        handle = open(path, encoding="utf-8")
    except FileNotFoundError:
        return
    except OSError as error:
        raise RuntimeError(f"Could not read the env file: {error}") from error

    with handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key not in _CONFIG_KEYS:
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]
            os.environ.setdefault(key, value)


def _endpoint_is_local(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower().strip("[]")
    return host in _LOCAL_HOSTS


_load_env_file()

MODEL = os.getenv("IT_LLM_MODEL", "openai/gpt-oss-120b")
BASE_URL = os.getenv("IT_LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
API_KEY = os.getenv("IT_LLM_API_KEY", "")
TIMEOUT_SECONDS = 45

POLICY_TEXT = "\n\n".join(
    f"{policy.topic}: {policy.response}" for policy in KNOWLEDGE_BASE
)

SYSTEM_PROMPT = f"""You are an internal IT support assistant. Use only this knowledge base:
{POLICY_TEXT}

Decide whether the question can be answered from the knowledge base.
Finish by calling submit_decision with status, topic, response, reason, and
priority. Do not return a raw JSON answer. status must be ANSWER or ESCALATE.
topic must be an exact policy name or "Not found". priority must be low,
normal, or high.
For ANSWER, use only a policy that directly addresses the question and give a
faithful answer from it. For missing information, do not guess: use ESCALATE,
topic "Not found", and say verified information is unavailable.
Escalate issues requiring IT assistance or approval. Whenever you decide to
ESCALATE, call create_it_ticket before calling submit_decision. The ticket
issue must be the employee's request. Include its result in response and
briefly explain the reason for escalation.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "create_it_ticket",
            "description": "Create a mock IT Helpdesk ticket for an escalation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "issue": {"type": "string"},
                    "priority": {
                        "type": "string",
                        "enum": ["low", "normal", "high"],
                    },
                },
                "required": ["issue", "priority"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_decision",
            "description": "Submit the final ANSWER or ESCALATE decision.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["ANSWER", "ESCALATE"]},
                    "topic": {
                        "type": "string",
                        "enum": [
                            "VPN Policy",
                            "Password Policy",
                            "Software Installation",
                            "Account Lockout",
                            "Not found",
                        ],
                    },
                    "reason": {"type": "string"},
                    "response": {"type": "string"},
                    "priority": {
                        "type": "string",
                        "enum": ["low", "normal", "high"],
                    },
                },
                "required": ["status", "topic", "reason", "response", "priority"],
                "additionalProperties": False,
            },
        },
    },
]

POLICY_BY_TOPIC = {policy.topic: policy for policy in KNOWLEDGE_BASE}


class ToolUseFailedError(RuntimeError):
    def __init__(self, failed_generation: Optional[str]):
        super().__init__("The LLM endpoint could not execute a generated tool call.")
        self.failed_generation = failed_generation


class _UseRuleBasedFallback(Exception):
    pass


def _chat_completion(messages: list[dict], tools: Optional[list[dict]] = None) -> dict:
    """Call an OpenAI-compatible chat-completions endpoint."""
    if not API_KEY and not _endpoint_is_local(BASE_URL):
        raise RuntimeError(
            "Set IT_LLM_API_KEY in .env or the environment. A local "
            "OpenAI-compatible server may omit the key."
        )

    payload = {"model": MODEL, "messages": messages, "temperature": 0}
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "it-support-assistant/1.0",
    }
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    request = Request(f"{BASE_URL}/chat/completions", data=body, headers=headers)

    try:
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        try:
            error_body = json.loads(detail)
        except json.JSONDecodeError:
            error_body = {}
        api_error = error_body.get("error", {})
        if error.code == 400 and api_error.get("code") == "tool_use_failed":
            failed_generation = api_error.get("failed_generation")
            raise ToolUseFailedError(
                failed_generation if isinstance(failed_generation, str) else None
            ) from error
        if API_KEY:
            detail = detail.replace(API_KEY, "[redacted]")
        raise RuntimeError(
            f"LLM endpoint returned HTTP {error.code}: {detail}"
        ) from error
    except URLError as error:
        raise RuntimeError(f"Could not reach the LLM endpoint: {error.reason}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("The LLM endpoint returned invalid JSON.") from error

    try:
        return result["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError("The LLM endpoint returned an unexpected response shape.") from error


def _parse_decision(content: Optional[str] | dict) -> dict:
    if not content:
        raise ValueError("The LLM did not return a decision.")
    if isinstance(content, dict):
        decision = content
    else:
        try:
            decision = json.loads(content)
        except json.JSONDecodeError as error:
            raise ValueError("The LLM decision was not valid JSON.") from error
    if not isinstance(decision, dict):
        raise ValueError("The LLM decision must be a JSON object.")

    status = decision.get("status")
    topic = decision.get("topic")
    if status not in ("ANSWER", "ESCALATE"):
        raise ValueError("The LLM decision has an invalid status.")
    if topic not in (*POLICY_BY_TOPIC, "Not found"):
        raise ValueError("The LLM decision named an unknown policy.")
    if status == "ANSWER" and topic == "Not found":
        raise ValueError("The LLM cannot answer a request with no matching policy.")
    return decision


def _parse_failed_generation(generation: Optional[str]) -> dict:
    if not generation:
        raise ValueError("The failed generation did not contain a decision.")
    decoder = json.JSONDecoder()
    for index, character in enumerate(generation):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(generation[index:])
        except json.JSONDecodeError:
            continue
        try:
            return _parse_decision(candidate)
        except ValueError:
            continue
    raise ValueError("The failed generation did not contain a valid decision.")


def _chat_with_recovery(messages: list[dict]) -> dict:
    try:
        return _chat_completion(messages, TOOLS)
    except ToolUseFailedError as error:
        try:
            return {"decision": _parse_failed_generation(error.failed_generation)}
        except ValueError:
            pass

    try:
        return _chat_completion(messages, TOOLS)
    except ToolUseFailedError as error:
        try:
            return {"decision": _parse_failed_generation(error.failed_generation)}
        except ValueError as parse_error:
            raise _UseRuleBasedFallback from parse_error


def _is_wifi_password_request(question: str) -> bool:
    normalized = question.lower().replace("\u2019", "'")
    return bool(
        re.search(r"\b(wi-?\s?fi|wireless)\b", normalized)
        and re.search(r"\bpass(word|phrase)\b", normalized)
    )


def handle_question(question: str) -> dict:
    """Ask the LLM to decide, execute its ticket tool call, and ground the result."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    ticket_result = None
    decision = None

    try:
        for _ in range(3):
            reply = _chat_with_recovery(messages)
            if "decision" in reply:
                decision = reply["decision"]
                break

            tool_calls = reply.get("tool_calls") or []
            if not tool_calls:
                raise ValueError("The LLM did not submit a decision tool call.")

            tool_results = []
            for call in tool_calls:
                function = call.get("function", {})
                name = function.get("name")
                try:
                    arguments = json.loads(function.get("arguments", ""))
                except (TypeError, json.JSONDecodeError) as error:
                    raise ValueError("The LLM tool call had invalid arguments.") from error

                if name == "create_it_ticket":
                    priority = arguments.get("priority")
                    if priority not in ("low", "normal", "high"):
                        raise ValueError("The ticket tool call had an invalid priority.")
                    ticket_result = create_it_ticket(question, priority)
                    result = ticket_result
                elif name == "submit_decision":
                    decision = _parse_decision(arguments)
                    result = "Decision submitted."
                else:
                    raise ValueError(f"The LLM requested unsupported tool {name!r}.")

                tool_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", ""),
                        "content": result,
                    }
                )

            messages.extend([reply, *tool_results])
            if decision is not None:
                break
        if decision is None:
            raise ValueError("The LLM did not submit a final decision.")
    except _UseRuleBasedFallback:
        fallback = handle_question_with_rules(question)
        if ticket_result is not None and "ticket" in fallback:
            fallback["ticket"] = ticket_result
        return fallback

    if _is_wifi_password_request(question):
        decision.update(
            status="ESCALATE",
            topic="Not found",
            reason="The Wi-Fi password is not in the knowledge base.",
            response=WIFI_RESPONSE,
        )

    status = decision["status"]
    topic = decision["topic"]
    if status == "ANSWER":
        if topic not in POLICY_BY_TOPIC:
            raise ValueError("An answer must cite a known policy.")
        return {
            "status": "ANSWER",
            "topic": topic,
            "response": POLICY_BY_TOPIC[topic].response,
        }

    if ticket_result is None:
        priority = decision.get("priority", "normal")
        if priority not in ("low", "normal", "high"):
            priority = "normal"
        ticket_result = create_it_ticket(question, priority)

    if topic in POLICY_BY_TOPIC:
        response = POLICY_BY_TOPIC[topic].response
    else:
        response = decision.get("response") or UNKNOWN_RESPONSE

    return {
        "status": "ESCALATE",
        "topic": topic,
        "reason": decision.get("reason")
        or "The request requires IT Helpdesk assistance.",
        "response": response,
        "ticket": ticket_result,
        "tool_reason": decision.get("reason")
        or "The assistant escalated because it could not safely resolve the request.",
    }


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = input("Ask an IT support question: ").strip()
    if not question:
        print("Please enter a question.")
        return
    try:
        print(format_response(handle_question(question)))
    except (RuntimeError, ValueError) as error:
        print(f"Assistant error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
