"""A small, rule-based IT support assistant with mock ticket creation."""

from dataclasses import dataclass
import re
import sys
import threading


@dataclass(frozen=True)
class Policy:
    topic: str
    keywords: tuple
    response: str


KNOWLEDGE_BASE = (
    Policy(
        topic="VPN Policy",
        keywords=("vpn", "virtual private network"),
        response=(
            "Restart the VPN client. If the problem continues, verify your "
            "internet connection and retry. If it is still unresolved, contact "
            "the IT Helpdesk."
        ),
    ),
    Policy(
        topic="Password Policy",
        keywords=("password", "passphrase"),
        response=(
            "Passwords must contain at least 12 characters and include "
            "uppercase letters, lowercase letters, numbers, and special "
            "characters. Do not share your password with anyone."
        ),
    ),
    Policy(
        topic="Software Installation",
        keywords=("install software", "software installation", "install an app",
                  "install application", "installing software"),
        response=(
            "Installing software on company devices requires IT approval. "
            "Submit a software installation request to the IT Helpdesk."
        ),
    ),
    Policy(
        topic="Account Lockout",
        keywords=("account locked", "account is locked", "account lockout",
                  "locked out", "cannot sign in", "cant sign in",
                  "unable to sign in", "login locked"),
        response=(
            "After five unsuccessful login attempts, your account may be "
            "temporarily locked. Contact the IT Helpdesk for assistance."
        ),
    ),
)

UNKNOWN_RESPONSE = (
    "I don't have verified information about this request. Please contact "
    "the IT Helpdesk."
)
WIFI_RESPONSE = (
    "I don't have verified information about the Wi-Fi password. Please "
    "contact the IT Helpdesk."
)

_ticket_number = 1001
_ticket_lock = threading.Lock()
TICKETS = []


def create_it_ticket(
    issue: str,
    priority: str,
    *,
    minimum_number: int | None = None,
) -> str:
    """Create a mock IT ticket and return its confirmation."""
    global _ticket_number
    with _ticket_lock:
        if minimum_number is not None:
            _ticket_number = max(_ticket_number, minimum_number)
        ticket_id = f"IT-{_ticket_number}"
        _ticket_number += 1
        TICKETS.append({"id": ticket_id, "issue": issue, "priority": priority})
        return f"Ticket {ticket_id} created successfully (priority: {priority})"


def _normalize(text: str) -> str:
    text = text.lower().replace("\u2019", "").replace("'", "")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", " ", text)).strip()


def _is_wifi_password_request(normalized: str) -> bool:
    return bool(
        re.search(r"\b(wi-?\s?fi|wireless)\b", normalized)
        and re.search(r"pass(word|phrase)", normalized)
    )


def search_knowledge_base(question: str) -> list:
    """Return matching policies, best match first. Empty list if none."""
    normalized = _normalize(question)
    if not normalized or _is_wifi_password_request(normalized):
        return []

    matches = []
    for policy in KNOWLEDGE_BASE:
        score = sum(1 for k in policy.keywords if _normalize(k) in normalized)
        if score:
            matches.append((score, policy))
    matches.sort(key=lambda m: m[0], reverse=True)
    return matches


def _requires_escalation(question: str, policy: Policy):
    """Return (needs_escalation, reason, priority)."""
    q = _normalize(question)
    if policy.topic == "Account Lockout":
        return True, "Account lockouts require IT Helpdesk assistance.", "high"
    if policy.topic == "Software Installation":
        return True, "Company software installation requires IT approval.", "normal"
    if policy.topic == "Password Policy" and re.search(
        r"\b(forgot|forgotten|reset|expired)\b", q
    ):
        return True, "The knowledge base has no password reset procedure.", "normal"
    if policy.topic == "VPN Policy" and any(
        p in q for p in ("still not", "still doesnt", "still does not", "continues",
                         "still failing", "already restarted", "tried restarting")
    ):
        return True, "The VPN issue remains unresolved after troubleshooting.", "normal"
    return False, "", "normal"


def _escalate(question, topic, reason, response, priority, tool_reason, create_ticket=True):
    result = {
        "status": "ESCALATE",
        "topic": topic,
        "reason": reason,
        "response": response,
        "priority": priority,
        "tool_reason": tool_reason,
    }
    if create_ticket:
        result["ticket"] = create_it_ticket(question, priority)
    return result


def handle_question(question: str, *, create_ticket: bool = True) -> dict:
    """Search the knowledge base, decide whether to answer, and call tools."""
    normalized = _normalize(question)
    matches = search_knowledge_base(question)

    if not matches:
        if _is_wifi_password_request(normalized):
            response = WIFI_RESPONSE
            reason = "The Wi-Fi password is not in the knowledge base."
        else:
            response = UNKNOWN_RESPONSE
            reason = "The knowledge base does not contain enough information to answer."
        return _escalate(
            question, "Not found", reason, response, "normal",
            "A ticket was created because no verified policy matched.",
            create_ticket,
        )

    if len(matches) > 1 and matches[0][0] == matches[1][0]:
        topics = ", ".join(p.topic for s, p in matches if s == matches[0][0])
        return _escalate(
            question, "Multiple topics",
            f"The question matched several policies: {topics}.",
            UNKNOWN_RESPONSE, "normal",
            "A ticket was created because the request is ambiguous and I should not guess.",
            create_ticket,
        )

    policy = matches[0][1]
    needs_escalation, reason, priority = _requires_escalation(question, policy)
    if needs_escalation:
        return _escalate(
            question, policy.topic, reason, policy.response, priority,
            "A ticket was created because this issue needs IT approval "
            "or direct Helpdesk assistance.",
            create_ticket,
        )

    return {"status": "ANSWER", "topic": policy.topic, "response": policy.response}


def format_response(result: dict) -> str:
    lines = [f"Status: {result['status']}", f"Topic: {result['topic']}"]
    if "reason" in result:
        lines.append(f"Reason: {result['reason']}")
    lines.append(f"Response: {result['response']}")
    if "ticket" in result:
        lines.append(f"Ticket: {result['ticket']}")
        lines.append(f"Tool decision: {result['tool_reason']}")
    return "\n".join(lines)


def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = input("Ask an IT support question: ").strip()
    if not question:
        print("Please enter a question.")
        return
    print(format_response(handle_question(question)))


if __name__ == "__main__":
    main()
