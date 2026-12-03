"""Local page for the IT support assistant. Run with `python3 server.py`."""

import json
import re
import secrets
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import assistant_router as router


HOST = "127.0.0.1"
PORT = 8765
MAX_BODY_BYTES = 4096
REQUEST_LIMIT = 20
REQUEST_WINDOW_SECONDS = 60
SESSION_TTL_SECONDS = 30 * 60
SESSION_HISTORY_MESSAGES = 8
MAX_CONVERSATIONS = 200
SESSION_COOKIE = "it_support_session"

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>IT Support Assistant</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #18251f;
      --muted: #66746d;
      --line: #dce7df;
      --paper: #f2f7f3;
      --card: #ffffff;
      --accent: #176b4b;
      --accent-dark: #10563b;
      --policy: #e4f4e9;
      --model: #e7efff;
      --ticket: #fff3dc;
      --error: #fff0ed;
      --limited: #edf1f5;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background:
        radial-gradient(ellipse at 85% 4%, #d7eddf 0, transparent 35%),
        linear-gradient(160deg, #f8fbf8 0%, var(--paper) 60%, #e8f2eb 100%);
      color: var(--ink);
      font: 16px/1.55 ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    main {
      width: min(900px, calc(100% - 36px));
      margin: 0 auto;
      padding: 52px 0 64px;
    }
    .eyebrow {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      margin: 0 0 16px;
      color: var(--accent);
      font-size: 13px;
      font-weight: 750;
      letter-spacing: .12em;
      text-transform: uppercase;
    }
    .eyebrow::before {
      content: "";
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: #27a36c;
      box-shadow: 0 0 0 4px #dff3e7;
    }
    h1 {
      margin: 0;
      max-width: 720px;
      font-size: clamp(38px, 6vw, 58px);
      line-height: 1.04;
      letter-spacing: -.045em;
      font-weight: 760;
    }
    .lede { margin: 16px 0 25px; color: var(--muted); max-width: 66ch; font-size: 17px; }
    .steps {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 26px;
    }
    .steps span {
      padding: 6px 11px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: rgba(255,255,255,.62);
      color: #43564a;
      font-size: 12px;
      font-weight: 650;
    }
    form, .result {
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 20px;
      padding: clamp(20px, 4vw, 34px);
      box-shadow: 0 18px 50px rgba(32, 73, 49, .08);
    }
    label { display: block; margin-bottom: 10px; font-size: 14px; font-weight: 750; }
    .helper { margin: 8px 0 0; color: var(--muted); font-size: 12px; }
    textarea {
      width: 100%;
      min-height: 145px;
      resize: vertical;
      padding: 16px 18px;
      border: 1px solid #cbd9ce;
      border-radius: 13px;
      background: #fbfdfb;
      color: var(--ink);
      font: inherit;
      font-size: 17px;
      transition: border-color .15s, box-shadow .15s;
    }
    textarea:focus { outline: none; border-color: #51a477; box-shadow: 0 0 0 4px #e0f2e6; }
    button:focus-visible { outline: 3px solid #8bc9a2; outline-offset: 3px; }
    .examples { display: flex; flex-wrap: wrap; gap: 9px; margin: 14px 0 22px; }
    .examples button {
      border: 1px solid #dce7df;
      border-radius: 999px;
      cursor: pointer;
      background: #f5f9f5;
      color: #3a5545;
      padding: 8px 13px;
      font: inherit;
      font-size: 13px;
      font-weight: 650;
      transition: background .15s, transform .15s;
    }
    .examples button:hover { background: #e9f4ec; transform: translateY(-1px); }
    .row { display: flex; align-items: center; justify-content: space-between; gap: 16px; }
    .ask {
      display: inline-flex;
      align-items: center;
      gap: 10px;
      border: 0;
      border-radius: 11px;
      cursor: pointer;
      background: var(--accent);
      color: #fff;
      padding: 13px 20px;
      font: inherit;
      font-size: 14px;
      font-weight: 750;
      box-shadow: 0 7px 16px rgba(23,107,75,.18);
      transition: background .15s, transform .15s;
    }
    .ask:hover:not(:disabled) { background: var(--accent-dark); transform: translateY(-1px); }
    .ask:disabled { cursor: wait; opacity: .76; }
    .new-conversation {
      border: 0;
      background: transparent;
      color: var(--accent);
      padding: 8px 0;
      cursor: pointer;
      font: inherit;
      font-size: 13px;
      font-weight: 700;
    }
    .count { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
    .result { margin-top: 20px; border-left: 5px solid var(--accent); }
    .badge {
      display: inline-block;
      margin: 0 0 14px;
      padding: 6px 11px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 750;
    }
    .badge.policy { background: var(--policy); }
    .badge.model { background: var(--model); }
    .badge.ticket { background: var(--ticket); }
    .badge.error { background: var(--error); color: #963c2b; }
    .badge.limited { background: var(--limited); color: #475569; }
    h2 { margin: 0 0 8px; font-size: 25px; letter-spacing: -.02em; }
    .topic, .reason { margin: 0 0 10px; color: var(--muted); }
    .reply { margin: 0; white-space: pre-wrap; font-size: 16px; }
    .progress {
      display: flex;
      align-items: center;
      gap: 10px;
      margin: 16px 2px 0;
      color: var(--muted);
      font-size: 13px;
    }
    .progress[hidden] { display: none; }
    .spinner {
      width: 15px;
      height: 15px;
      border: 2px solid #cfe1d4;
      border-top-color: var(--accent);
      border-radius: 50%;
      animation: spin .8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after { animation-duration: .01ms !important; transition-duration: .01ms !important; }
    }
    footer { margin-top: 19px; color: var(--muted); font-size: 12px; }
    @media (max-width: 540px) {
      main { padding-top: 34px; }
      .row { align-items: flex-start; flex-direction: column-reverse; }
      .ask { width: 100%; justify-content: center; }
      .count { align-self: flex-end; }
    }
  </style>
</head>
<body>
  <main>
    <p class="eyebrow">Internal IT · Support desk</p>
    <h1>IT Support Assistant</h1>
    <p class="lede">Get trusted answers from company policy first. Ask follow-up questions in this conversation; if your request needs a person, we’ll record it for IT review.</p>
    <div class="steps" aria-label="How the assistant works">
      <span>01 · Check policy</span><span>02 · Ask AI if needed</span><span>03 · Record for IT</span>
    </div>
    <form id="ask-form">
      <label for="question">Your question</label>
      <textarea id="question" name="question" maxlength="400" required placeholder="For example, what are the password requirements?"></textarea>
      <p class="helper">You can ask a follow-up here. Use “Start a new conversation” to clear the context.</p>
      <div class="examples">
        <button type="button" data-question="What are the password requirements?">Password rules</button>
        <button type="button" data-question="My account is locked and I cannot sign in.">Account locked</button>
        <button type="button" data-question="How do I book a meeting room?">Book a room</button>
      </div>
      <div class="row">
        <button class="ask" type="submit">Ask</button>
        <span class="count" id="count">0/400</span>
      </div>
      <button class="new-conversation" id="new-conversation" type="button">Start a new conversation</button>
      <p class="progress" id="progress" role="status" aria-live="polite" hidden>
        <span class="spinner" aria-hidden="true"></span>
        <span id="progress-message">Checking company guidance…</span>
      </p>
    </form>
    <section class="result" id="result" aria-live="polite" hidden>
      <p class="badge" id="badge"></p>
      <h2 id="heading"></h2>
      <p class="topic" id="topic"></p>
      <p class="reply" id="reply"></p>
      <p class="reason" id="reason" hidden></p>
    </section>
    <footer>Questions covered by policy do not use AI. AI-assisted requests are rate-limited to protect service availability. Follow-up requests are recorded locally for IT review; urgent issues should also be reported through your usual Helpdesk channel.</footer>
  </main>
  <script>
    const form = document.querySelector("#ask-form");
    const question = document.querySelector("#question");
    const count = document.querySelector("#count");
    const submit = form.querySelector(".ask");
    const progress = document.querySelector("#progress");
    const progressMessage = document.querySelector("#progress-message");
    const result = document.querySelector("#result");
    const badge = document.querySelector("#badge");
    const heading = document.querySelector("#heading");
    const topic = document.querySelector("#topic");
    const reply = document.querySelector("#reply");
    const reason = document.querySelector("#reason");
    const badges = {
      policy: "Company policy",
      model: "Checked with the model",
      ticket: "Recorded for IT review",
      followup: "Follow-up information",
      error: "Could not record request",
      limited: "Please wait",
      guardrail: "IT support assistant"
    };
    const headings = {
      ANSWER: "Answer",
      ESCALATE: "We’ve recorded your request",
      ERROR: "Your request wasn’t recorded",
      LIMITED: "Please wait and try again",
      DECLINE: "I can’t help with that request"
    };
    const REQUEST_TIMEOUT_MS = 27000;

    function showCount() {
      count.textContent = question.value.length + "/400";
    }
    question.addEventListener("input", showCount);
    document.querySelector("#new-conversation").addEventListener("click", async () => {
      try {
        const response = await fetch("/new-conversation", { method: "POST" });
        if (!response.ok) throw new Error("Could not start a new conversation.");
        question.value = "";
        showCount();
        result.hidden = true;
        question.focus();
      } catch (error) {
        show({
          status: "ERROR",
          route: "error",
          response: "Could not start a new conversation. Please reload this page."
        });
      }
    });
    document.querySelectorAll("[data-question]").forEach((button) => {
      button.addEventListener("click", () => {
        question.value = button.dataset.question;
        showCount();
        question.focus();
      });
    });

    function show(data) {
      const route = data.route || "policy";
      result.hidden = false;
      badge.className = "badge " + route;
      badge.textContent = badges[route] || "Result";
      heading.textContent = headings[data.status] || "Result";
      topic.textContent = data.topic_label || data.topic || "";
      reply.textContent = data.response || data.error || "";
      reason.hidden = !data.reason;
      reason.textContent = data.reason ? "Why: " + data.reason : "";
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const controller = new AbortController();
      const abortTimer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
      const progressTimer = setTimeout(() => {
        progressMessage.textContent = "Still checking. Please keep this page open…";
      }, 4000);
      submit.disabled = true;
      submit.textContent = "Checking…";
      progress.hidden = false;
      progressMessage.textContent = "Checking company guidance…";
      try {
        const response = await fetch("/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: question.value }),
          signal: controller.signal
        });
        const data = await response.json();
        if (!response.ok) {
          const limited = response.status === 429;
          show({
            status: limited ? "LIMITED" : "ERROR",
            route: limited ? "limited" : "error",
            response: data.error || "The assistant could not complete that request."
          });
        } else {
          show(data);
        }
      } catch (error) {
        if (error.name === "AbortError") {
          show({
            status: "ERROR",
            route: "error",
            response: "This request timed out. It may still be processing or recorded; please check with the IT Helpdesk before submitting it again."
          });
        } else {
          show({ status: "ERROR", route: "error", response: "The assistant could not be reached. Please try again." });
        }
      } finally {
        clearTimeout(abortTimer);
        clearTimeout(progressTimer);
        progress.hidden = true;
        submit.disabled = false;
        submit.textContent = "Ask";
      }
    });
  </script>
</body>
</html>
"""


class WindowLimiter:
    def __init__(self, limit: int, window_seconds: int):
        self.limit = limit
        self.window_seconds = window_seconds
        self._events = deque()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        now = time.monotonic()
        with self._lock:
            while self._events and now - self._events[0] > self.window_seconds:
                self._events.popleft()
            if len(self._events) >= self.limit:
                return False
            self._events.append(now)
            return True


request_limiter = WindowLimiter(REQUEST_LIMIT, REQUEST_WINDOW_SECONDS)


class ConversationStore:
    def __init__(self):
        self._sessions = {}
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str | None) -> tuple[str, list[dict], bool]:
        now = time.monotonic()
        valid_id = bool(
            session_id
            and re.fullmatch(r"[A-Za-z0-9_-]{32,64}", session_id)
        )
        with self._lock:
            expired = [
                key for key, (last_seen, _) in self._sessions.items()
                if now - last_seen > SESSION_TTL_SECONDS
            ]
            for key in expired:
                del self._sessions[key]

            if valid_id and session_id in self._sessions:
                _, history = self._sessions[session_id]
                self._sessions[session_id] = (now, history)
                return session_id, list(history), False

            while len(self._sessions) >= MAX_CONVERSATIONS:
                oldest = min(self._sessions, key=lambda key: self._sessions[key][0])
                del self._sessions[oldest]

            new_id = secrets.token_urlsafe(32)
            self._sessions[new_id] = (now, [])
            return new_id, [], True

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        now = time.monotonic()
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = (now, [])
            _, history = self._sessions[session_id]
            history.extend(
                [
                    {"role": "user", "content": question[:400]},
                    {"role": "assistant", "content": answer[:1600]},
                ]
            )
            self._sessions[session_id] = (
                now,
                history[-SESSION_HISTORY_MESSAGES:],
            )

    def reset(self, session_id: str) -> str:
        with self._lock:
            self._sessions.pop(session_id, None)
            new_id = secrets.token_urlsafe(32)
            self._sessions[new_id] = (time.monotonic(), [])
            return new_id


conversation_store = ConversationStore()


class SupportHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        if not self._host_allowed():
            self._send(403, {"error": "This page is only available on this computer."})
            return
        if self.path.split("?", 1)[0] != "/":
            self._send(404, {"error": "Not found."})
            return
        body = PAGE.encode("utf-8")
        session_id, _, is_new = conversation_store.get_or_create(
            self._session_cookie()
        )
        headers = (
            [( "Set-Cookie", self._session_cookie_header(session_id))]
            if is_new else None
        )
        self._send_bytes(200, body, "text/html; charset=utf-8", headers)

    def do_POST(self):
        if not self._host_allowed() or self.client_address[0] != "127.0.0.1":
            self._send(403, {"error": "This page is only available on this computer."})
            return
        if self.path == "/new-conversation":
            session_id, _, is_new = conversation_store.get_or_create(
                self._session_cookie()
            )
            if not is_new:
                session_id = conversation_store.reset(session_id)
            self._send(
                200,
                {"status": "OK"},
                [("Set-Cookie", self._session_cookie_header(session_id))],
            )
            return
        if self.path != "/ask":
            self._send(404, {"error": "Not found."})
            return
        if not request_limiter.allow():
            self._send(429, {
                "error": "Too many questions just now. Wait a minute and try again.",
            })
            return
        try:
            payload = self._read_json()
            question = payload.get("question")
            session_id, history, is_new = conversation_store.get_or_create(
                self._session_cookie()
            )
            result = router.route_question(question, history=history)
            conversation_store.add_turn(
                session_id, question, result.get("response", "")
            )
        except ValueError as error:
            self._send(400, {"error": str(error)})
            return
        except (KeyError, TypeError, json.JSONDecodeError):
            self._send(400, {"error": "Enter a question and try again."})
            return
        except Exception:
            self._send(500, {"error": "The assistant could not complete that request."})
            return
        headers = (
            [("Set-Cookie", self._session_cookie_header(session_id))]
            if is_new else None
        )
        self._send(200, {
            "status": result.get("status", ""),
            "topic": result.get("topic", ""),
            "topic_label": result.get("topic_label", ""),
            "response": result.get("response", ""),
            "reason": result.get("reason", "") if result.get("status") == "ANSWER" else "",
            "route": result.get("route", ""),
        }, headers)

    def _session_cookie(self) -> str | None:
        for item in self.headers.get("Cookie", "").split(";"):
            name, separator, value = item.strip().partition("=")
            if separator and name == SESSION_COOKIE:
                return value
        return None

    @staticmethod
    def _session_cookie_header(session_id: str) -> str:
        return (
            f"{SESSION_COOKIE}={session_id}; Path=/; HttpOnly; "
            "SameSite=Strict; Max-Age=1800"
        )

    def _host_allowed(self) -> bool:
        port = self.server.server_address[1]
        host = self.headers.get("Host", "")
        return host in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _read_json(self) -> dict:
        length_header = self.headers.get("Content-Length")
        if length_header is None or not length_header.isdigit():
            raise ValueError("Enter a question and try again.")
        length = int(length_header)
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError("That request is too large.")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Enter a question and try again.")
        return data

    def _send(self, status: int, payload: dict, extra_headers=None):
        body = json.dumps(payload).encode("utf-8")
        self._send_bytes(
            status, body, "application/json; charset=utf-8", extra_headers
        )

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers=None,
    ):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        for name, value in extra_headers or []:
            self.send_header(name, value)
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; "
            "script-src 'unsafe-inline'; connect-src 'self'; "
            "form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print("request", self.command, self.path.split("?", 1)[0], flush=True)


def make_server(host: str = HOST, port: int = PORT) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), SupportHandler)
    server.daemon_threads = True
    return server


def main() -> None:
    server = make_server()
    print(f"IT Support Assistant is at http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
