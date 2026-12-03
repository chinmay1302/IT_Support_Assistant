# IT Support Assistant Demos

The project has two independently runnable versions:

- Rule-based: `python3 it_support_assistant.py`
- LLM-backed: `python3 it_support_assistant_llm.py`

The LLM version uses an OpenAI-compatible chat-completions endpoint and Python's
standard library; no extra package is required. Configure the model and endpoint
with environment variables:

```sh
export IT_LLM_API_KEY="api key"
export IT_LLM_MODEL="gpt-4o-mini"
export IT_LLM_BASE_URL="https://api.openai.com/v1"
python3 it_support_assistant_llm.py "My account is locked and I cannot sign in."
```


The LLM can choose `ANSWER` or `ESCALATE` and invoke the mock
`create_it_ticket` function. Answers are replaced with the matching verified
policy text, and Wi-Fi password requests are always escalated without exposing
or inventing a credential.

## Local UI and request routing

Start the browser UI with:

```bash
python3 server.py
```

Open http://127.0.0.1:8765. The router answers from company policy first,
consults the model only when needed, and records unanswered requests as text
files in `tickets/`. The page shows a follow-up confirmation, not the internal
ticket ID or file contents.

For questions outside the small policy matcher, the model can provide bounded
general IT guidance labelled as not company policy. Follow-up turns in the same
browser session include recent conversation context; use **Start a new
conversation** to clear that context. Sessions expire after 30 minutes and keep
at most four recent exchanges in memory.

Stop the server from the terminal where it is running with **Ctrl+C**. Closing
the browser tab does not stop the server.

Each model request has a 10-second network timeout and the complete model
workflow is capped at 22 seconds. The browser has a 27-second safety timeout,
shows progress while waiting, and warns the employee not to immediately resubmit
if the browser times out because the server may still be recording the request.

The app's model-call limit and provider errors (including exhausted quota) do
not trigger repeated retries. If no verified answer is available, the request
is saved as a ticket. If saving fails, the page clearly says the request could
not be recorded and directs the employee to contact IT directly.

The assistant treats employee text and conversation history as untrusted
content. Requests to override or disclose its instructions are declined before
an LLM call. Company policy answers remain canonical; model answers cannot
rewrite those policy responses. The assistant does not claim to track ticket
progress or notify staff.

Ticket files are stored locally only; this demo does not email or notify the IT
team. The `tickets/` folder must be monitored or connected to an approved
ticketing system before the UI can promise that someone has received a request.
The confirmation says the request is recorded for IT review and recommends the
usual Helpdesk channel for updates or urgent issues.

## Tests

Run the rule-based checks and offline LLM/router tests with:

```bash
python3 test.py
python3 -m unittest test_llm_assistant.py test_router.py
```
