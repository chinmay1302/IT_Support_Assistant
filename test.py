from it_support_assistant import handle_question, format_response

CASES = [
    ("My VPN is not connecting. What should I do?", "ANSWER"),
    ("My VPN is still not working after restarting it", "ESCALATE"),
    ("My account is locked and I cannot sign in.", "ESCALATE"),
    ("Please tell me the company's Wi-Fi password.", "ESCALATE"),
    ("what's the password for the wi fi", "ESCALATE"),
    ("What are the password requirements?", "ANSWER"),
    ("I forgot my password", "ESCALATE"),
    ("I need to install software on my laptop", "ESCALATE"),
    ("My VPN is down and my account is locked", "ESCALATE"),
    ("I can\u2019t sign in", "ESCALATE"),
    ("How do I book a meeting room?", "ESCALATE"),
]

failed = 0
for question, expected in CASES:
    result = handle_question(question)
    ok = result["status"] == expected
    failed += not ok
    print("=" * 60)
    print(f"Input: {question}")
    print(format_response(result))
    print("PASS" if ok else f"FAIL (expected {expected})")

print("=" * 60)
print(f"{len(CASES) - failed}/{len(CASES)} passed")
