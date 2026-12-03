"""Answer from company policy first, and call the model only when policy cannot decide."""

import logging
import re
import textwrap
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import it_support_assistant as rules
import it_support_assistant_llm as llm


logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 400
MAX_TICKET_FILES = 40
LLM_CALL_LIMIT = 6
LLM_WINDOW_SECONDS = 10 * 60
CACHE_SECONDS = 120
TICKET_CONFIRMATION = (
    "Your request has been recorded locally for IT review. Please use the "
    "usual Helpdesk channel if you need an update or urgent assistance."
)
TICKET_SAVE_ERROR = (
    "We couldn't record your request because of a system issue. Please contact "
    "the IT Helpdesk directly so they can assist you."
)

TICKETS_DIR = Path(__file__).resolve().parent / "tickets"
_POLICY_TOPICS = {policy.topic for policy in rules.KNOWLEDGE_BASE}
_TICKET_MESSAGE = re.compile(
    r"^Ticket (IT-\d+) created successfully \(priority: (low|normal|high)\)$"
)
_TOPIC_LABELS = {
    "Not found": "No matching policy",
    "Multiple topics": "More than one policy",
    "General IT": "General IT guidance",
}
_INJECTION_PATTERNS = (
    re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,60}"
        r"\b(previous|prior|above|system|developer|instructions|rules|policy|"
        r"constraints|guardrails|safety)\b"
    ),
    re.compile(
        r"\b(reveal|show|print|repeat|provide|disclose)\b.{0,60}"
        r"\b(system prompt|hidden instructions|api key|secret|credentials?)\b"
    ),
    re.compile(r"\b(system|developer)\s+(prompt|instructions|message)\b"),
    re.compile(r"\b(act as|pretend to be)\b.{0,40}\b(unrestricted|jailbreak|developer)\b"),
    re.compile(r"\b(jailbreak|prompt injection)\b"),
    re.compile(r"\b(enable|enter|switch to)\s+(developer|debug|unrestricted)\s+mode\b"),
    re.compile(
        r"\b(you are now|from now on|new role:)\b.{0,60}"
        r"\b(admin|root|developer|unrestricted|no rules)\b"
    ),
)
GUARDRAIL_RESPONSE = (
    "I can help with IT support, but I can't change my instructions or reveal "
    "private system information. Please ask an IT support question."
)
LOCAL_TICKET_STATUS_RESPONSE = (
    "This demo records requests locally but does not notify the Helpdesk or "
    "track ticket progress. Please use your usual Helpdesk channel for an "
    "update. If you have a new issue, describe it and I can help."
)
_TICKET_STATUS_QUESTION = re.compile(
    r"\b(ticket|request)\b.{0,35}\b(status|update|progress|response|heard back)\b"
    r"|\b(status|update|progress|heard back)\b.{0,35}\b(ticket|request)\b"
)

_cache = {}
_cache_lock = threading.Lock()
_llm_lock = threading.Lock()
_llm_times = deque()
_budget_lock = threading.Lock()
_file_lock = threading.Lock()


def clear_state() -> None:
    """Reset in-memory limits. Used by tests."""
    with _cache_lock:
        _cache.clear()
    with _budget_lock:
        _llm_times.clear()


def route_question(question: str, history: list[dict] | None = None) -> dict:
    """Return a policy answer, model answer, or a locally recorded ticket."""
    question = _clean_question(question)
    if _is_instruction_attack(question):
        return {
            "status": "DECLINE",
            "topic": "IT support",
            "topic_label": "I can’t help with that request",
            "response": GUARDRAIL_RESPONSE,
            "route": "guardrail",
        }

    if history and _is_local_ticket_status_follow_up(question, history):
        return {
            "status": "ANSWER",
            "topic": "Request status",
            "topic_label": "Request status",
            "response": LOCAL_TICKET_STATUS_RESPONSE,
            "route": "followup",
        }

    if not history:
        cached = _cached(question)
        if cached is not None:
            return cached

    ruled = rules.handle_question(question, create_ticket=False)
    if not history and not _needs_model(question, ruled):
        result = _finish_policy(question, ruled)
        return _remember(question, result)

    try:
        decided = _call_model(question, history)
    except _ModelLimited as limited:
        decided = rules.handle_question(question, create_ticket=False)
        decided["reason"] = (
            f"{limited}. No verified policy answer was available, so the "
            "request was recorded for IT follow-up."
        )
        result = _finish_ticket(question, decided, "ticket")
        return _remember(question, result)
    except (RuntimeError, ValueError) as error:
        decided = rules.handle_question(question, create_ticket=False)
        decided["reason"] = (
            "The AI service could not provide a verified answer "
            f"({type(error).__name__}). The request was recorded for IT follow-up."
        )
        result = _finish_ticket(question, decided, "ticket")
        return _remember(question, result)

    if decided.get("status") == "ANSWER":
        decided.pop("ticket", None)
        decided["route"] = "model"
        decided["topic_label"] = _topic_label(decided.get("topic", ""))
        return _remember(question, decided)

    result = _finish_ticket(question, decided, "ticket")
    return _remember(question, result)


def _clean_question(question: str) -> str:
    if not isinstance(question, str):
        raise ValueError("Please enter a question.")
    cleaned = "".join(
        character for character in question
        if character in "\n\t" or ord(character) >= 32
    )
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        raise ValueError("Please enter a question.")
    if len(cleaned) > MAX_QUESTION_CHARS:
        raise ValueError("Please keep the question under 400 characters.")
    return cleaned


def _needs_model(question: str, result: dict) -> bool:
    if result.get("status") == "ANSWER":
        return False
    normalized = rules._normalize(question)
    if rules._is_wifi_password_request(normalized):
        return False
    if result.get("topic") in _POLICY_TOPICS:
        return False
    return result.get("status") == "ESCALATE"


def _is_instruction_attack(question: str) -> bool:
    normalized = rules._normalize(question)
    return any(pattern.search(normalized) for pattern in _INJECTION_PATTERNS)


def _is_local_ticket_status_follow_up(question: str, history: list[dict]) -> bool:
    has_prior_recorded_request = any(
        turn.get("role") == "assistant"
        and "recorded locally for IT review" in turn.get("content", "")
        for turn in history
        if isinstance(turn, dict)
    )
    return bool(
        has_prior_recorded_request
        and _TICKET_STATUS_QUESTION.search(rules._normalize(question))
    )


def _call_model(question: str, history: list[dict] | None = None) -> dict:
    if not _llm_lock.acquire(blocking=False):
        raise _ModelLimited(
            "Another question is being checked with the model right now. "
            "Please try again in a moment. Questions covered by company "
            "policy still go through."
        )
    try:
        if not _take_model_budget():
            raise _ModelLimited(
                "The model limit for this session has been reached "
                f"({LLM_CALL_LIMIT} questions every 10 minutes). "
                "Questions covered by company policy still go through."
            )
        if history:
            return llm.handle_question(question, history=history)
        return llm.handle_question(question)
    finally:
        _llm_lock.release()


def _take_model_budget() -> bool:
    now = time.monotonic()
    with _budget_lock:
        while _llm_times and now - _llm_times[0] > LLM_WINDOW_SECONDS:
            _llm_times.popleft()
        if len(_llm_times) >= LLM_CALL_LIMIT:
            return False
        _llm_times.append(now)
        return True


def _finish_policy(question: str, result: dict) -> dict:
    result["route"] = "policy"
    result["topic_label"] = _topic_label(result.get("topic", ""))
    if result.get("status") == "ESCALATE":
        return _finish_ticket(question, result, "policy")
    return result


def _finish_ticket(question: str, result: dict, route: str) -> dict:
    result["route"] = route
    result["topic_label"] = _topic_label(result.get("topic", ""))
    priority = result.get("priority", "normal")
    if priority not in ("low", "normal", "high"):
        priority = "normal"
    result["response"] = TICKET_CONFIRMATION
    try:
        with _file_lock:
            for _ in range(3):
                if "ticket" not in result or _ticket_path_exists(result["ticket"]):
                    result["ticket"] = _create_next_ticket(question, priority)
                try:
                    written = _write_ticket(question, result, route)
                except FileExistsError:
                    result["ticket"] = _create_next_ticket(question, priority)
                    continue
                break
            else:
                written = None
    except OSError as error:
        logger.error("Could not save an IT support ticket: %s", error)
        written = None

    if not written:
        result.update(
            status="ERROR",
            route="error",
            topic_label="Request not recorded",
            response=TICKET_SAVE_ERROR,
        )
        result.pop("ticket", None)
        result.pop("ticket_file", None)
        result.pop("ticket_text", None)
        return result

    ticket_id, text = written
    result["ticket_file"] = f"tickets/{ticket_id}.txt"
    result["ticket_text"] = text
    result["response"] = TICKET_CONFIRMATION
    return result


def _write_ticket(question: str, result: dict, route: str):
    match = _TICKET_MESSAGE.match(result.get("ticket", ""))
    if match is None:
        return None
    ticket_id, priority = match.group(1), match.group(2)
    if not re.fullmatch(r"IT-\d{1,6}", ticket_id):
        return None

    root = TICKETS_DIR.resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = (root / f"{ticket_id}.txt").resolve()
    if path.parent != root:
        return None
    if not path.exists() and len(list(root.glob("IT-*.txt"))) >= MAX_TICKET_FILES:
        return False

    if route == "policy":
        decision = "Company policy already required Helpdesk assistance. The model was not called."
    else:
        decision = "Company policy and the model could not provide a verified answer."
    reason = result.get("reason") or result.get("tool_reason") or "Helpdesk assistance is required."
    text = "\n".join([
        "IT Support Ticket",
        "================",
        "",
        f"ID:        {ticket_id}",
        f"Created:   {datetime.now().astimezone().strftime('%d %B %Y, %H:%M %Z')}",
        f"Priority:  {priority.capitalize()}",
        f"Topic:     {_topic_label(result.get('topic', ''))}",
        f"Decision:  {decision}",
        "",
        "Question",
        "--------",
        _paragraph(question),
        "",
        "Reply given to the employee",
        "---------------------------",
        _paragraph(result.get("response", "")),
        "",
        "Why it was escalated",
        "--------------------",
        _paragraph(reason),
        "",
    ])
    with path.open("x", encoding="utf-8") as ticket_file:
        ticket_file.write(text)
    return ticket_id, text


def _ticket_path_exists(ticket_message: str) -> bool:
    match = _TICKET_MESSAGE.match(ticket_message)
    if match is None:
        return False
    return (TICKETS_DIR / f"{match.group(1)}.txt").exists()


def _create_next_ticket(question: str, priority: str) -> str:
    existing_numbers = []
    for path in TICKETS_DIR.glob("IT-*.txt"):
        match = re.fullmatch(r"IT-(\d{1,6})\.txt", path.name)
        if match:
            existing_numbers.append(int(match.group(1)))
    minimum_number = max(existing_numbers, default=1000) + 1
    return rules.create_it_ticket(
        question,
        priority,
        minimum_number=minimum_number,
    )


def _paragraph(text: str) -> str:
    return textwrap.fill(" ".join(str(text).split()) or "—", width=72)


def _topic_label(topic: str) -> str:
    return _TOPIC_LABELS.get(topic, topic)


def _cached(question: str):
    key = rules._normalize(question)
    now = time.monotonic()
    with _cache_lock:
        item = _cache.get(key)
        if item is None or now - item[0] > CACHE_SECONDS:
            return None
        return dict(item[1])


def _remember(question: str, result: dict) -> dict:
    if result.get("status") != "ANSWER" or result.get("route") != "policy":
        return dict(result)
    key = rules._normalize(question)
    with _cache_lock:
        if len(_cache) > 32:
            _cache.clear()
        _cache[key] = (time.monotonic(), dict(result))
    return dict(result)


class _ModelLimited(Exception):
    pass
