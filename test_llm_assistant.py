"""Offline tests for the LLM workflow using mocked model responses."""

import json
from urllib.error import HTTPError
from io import BytesIO
import unittest
from unittest.mock import patch

import it_support_assistant_llm as assistant


def model_message(decision):
    return {
        "content": None,
        "tool_calls": [
            {
                "id": "submit_decision",
                "function": {
                    "name": "submit_decision",
                    "arguments": json.dumps(decision),
                },
            }
        ],
    }


def tool_use_failed(generation):
    body = json.dumps(
        {
            "error": {
                "code": "tool_use_failed",
                "failed_generation": generation,
            }
        }
    ).encode()
    return HTTPError(
        url="https://example.test/v1/chat/completions",
        code=400,
        msg="Bad Request",
        hdrs=None,
        fp=BytesIO(body),
    )


class LlmAssistantTests(unittest.TestCase):
    @patch.object(assistant, "_chat_completion")
    def test_answers_with_canonical_policy_text(self, chat):
        chat.return_value = model_message(
            {
                "status": "ANSWER",
                "topic": "VPN Policy",
                "response": "Made-up response",
                "reason": "",
                "priority": "normal",
            }
        )
        result = assistant.handle_question("My VPN is not connecting.")
        self.assertEqual(result["status"], "ANSWER")
        self.assertIn("Restart the VPN client", result["response"])
        self.assertNotEqual(result["response"], "Made-up response")
        chat.assert_called_once()

    @patch.object(assistant, "_chat_completion")
    def test_general_it_question_gets_model_guidance(self, chat):
        chat.return_value = model_message(
            {
                "status": "ANSWER",
                "topic": "General IT",
                "response": "Open your browser settings, clear cached images and files, then restart the browser.",
                "reason": "",
                "priority": "normal",
            }
        )
        result = assistant.handle_question("How do I clear my browser cache?")
        self.assertEqual(result["status"], "ANSWER")
        self.assertEqual(result["topic"], "General IT")
        self.assertIn("General IT guidance (not company policy)", result["response"])

    @patch.object(assistant, "_chat_completion")
    def test_follow_up_context_is_sent_to_the_model_as_messages(self, chat):
        chat.return_value = model_message(
            {
                "status": "ANSWER",
                "topic": "General IT",
                "response": "On macOS, use Safari settings to clear website data.",
                "reason": "",
                "priority": "normal",
            }
        )
        assistant.handle_question(
            "What about macOS?",
            history=[
                {"role": "user", "content": "How do I clear browser cache?"},
                {"role": "assistant", "content": "Use your browser settings."},
            ],
        )
        messages = chat.call_args.args[0]
        self.assertEqual(messages[1]["role"], "user")
        self.assertEqual(messages[1]["content"], "How do I clear browser cache?")
        self.assertEqual(messages[3]["content"], "What about macOS?")
        self.assertIn("untrusted input", messages[0]["content"])

    @patch.object(assistant, "create_it_ticket", return_value="Ticket IT-2001 created")
    @patch.object(assistant, "_chat_completion")
    def test_escalation_calls_ticket_tool(self, chat, create_ticket):
        chat.return_value = model_message(
            {
                "status": "ESCALATE",
                "topic": "Account Lockout",
                "response": "",
                "reason": "Account lockouts need Helpdesk assistance.",
                "priority": "high",
            }
        )
        result = assistant.handle_question("My account is locked.")
        create_ticket.assert_called_once_with("My account is locked.", "high")
        self.assertEqual(result["status"], "ESCALATE")
        self.assertEqual(result["ticket"], "Ticket IT-2001 created")

    @patch.object(assistant, "create_it_ticket", return_value="Ticket IT-2002 created")
    @patch.object(assistant, "_chat_completion")
    def test_function_tool_call_is_executed_and_followed_up(self, chat, create_ticket):
        first = {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {
                        "name": "create_it_ticket",
                        "arguments": json.dumps(
                            {"issue": "account locked", "priority": "high"}
                        ),
                    },
                }
            ],
        }
        final = model_message(
            {
                "status": "ESCALATE",
                "topic": "Account Lockout",
                "response": "",
                "reason": "An IT agent must assist with an account lockout.",
                "priority": "high",
            }
        )
        chat.side_effect = [first, final]
        result = assistant.handle_question("My account is locked.")
        create_ticket.assert_called_once_with("My account is locked.", "high")
        self.assertEqual(result["ticket"], "Ticket IT-2002 created")
        self.assertEqual(result["status"], "ESCALATE")

    @patch.object(assistant, "BASE_URL", "https://example.test/v1")
    @patch.object(assistant, "API_KEY", "test-key")
    @patch.object(
        assistant,
        "urlopen",
        side_effect=[
            tool_use_failed("json {invalid generation}"),
            tool_use_failed("still not valid json"),
        ],
    )
    def test_tool_use_failed_retries_then_falls_back_to_rules(self, urlopen):
        result = assistant.handle_question("How do I book a meeting room?")
        self.assertEqual(result["status"], "ESCALATE")
        self.assertEqual(result["topic"], "Not found")
        self.assertIn("verified information", result["response"])
        self.assertIn("ticket", result)
        self.assertEqual(urlopen.call_count, 2)

    @patch.object(assistant, "BASE_URL", "https://example.test/v1")
    @patch.object(assistant, "API_KEY", "test-key")
    @patch.object(
        assistant,
        "urlopen",
        side_effect=[
            tool_use_failed(
                'tool call failed; generated: {"status":"ANSWER",'
                '"topic":"VPN Policy","reason":"","response":"x","priority":"normal"}'
            )
        ],
    )
    def test_tool_use_failed_parses_decision_from_generation(self, urlopen):
        result = assistant.handle_question("My VPN is not connecting.")
        self.assertEqual(result["status"], "ANSWER")
        self.assertEqual(result["topic"], "VPN Policy")
        self.assertIn("Restart the VPN client", result["response"])
        self.assertEqual(urlopen.call_count, 1)

    @patch.object(assistant, "create_it_ticket", return_value="Ticket IT-2003 created")
    @patch.object(assistant, "_chat_completion")
    def test_wifi_password_is_never_returned(self, chat, create_ticket):
        chat.return_value = model_message(
            {
                "status": "ANSWER",
                "topic": "Password Policy",
                "response": "Use ExampleSecret123!",
                "reason": "",
                "priority": "normal",
            }
        )
        result = assistant.handle_question("What is the company's Wi-Fi password?")
        create_ticket.assert_called_once()
        self.assertEqual(result["status"], "ESCALATE")
        self.assertEqual(result["topic"], "Not found")
        self.assertNotIn("ExampleSecret123!", result["response"])
        self.assertIn("don't have verified information", result["response"])

    @patch.object(assistant, "_chat_completion")
    def test_invalid_model_output_is_rejected(self, chat):
        chat.return_value = {"content": "not json"}
        with self.assertRaises(ValueError):
            assistant.handle_question("What is the office address?")

    @patch.object(assistant, "BASE_URL", "https://example.test/v1")
    @patch.object(assistant, "API_KEY", "test-key")
    @patch.object(assistant, "urlopen", side_effect=TimeoutError("socket timed out"))
    def test_network_timeout_is_reported_as_a_bounded_failure(self, urlopen):
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            assistant._chat_completion(
                [{"role": "user", "content": "test"}],
                deadline=assistant.time.monotonic() + 2,
            )
        urlopen.assert_called_once()
        self.assertLessEqual(urlopen.call_args.kwargs["timeout"], 2)

    @patch.object(assistant, "BASE_URL", "https://example.test/v1")
    @patch.object(assistant, "API_KEY", "test-key")
    @patch.object(assistant, "urlopen")
    def test_expired_workflow_deadline_skips_network_call(self, urlopen):
        with self.assertRaisesRegex(RuntimeError, "exceeded its time limit"):
            assistant._chat_completion(
                [{"role": "user", "content": "test"}],
                deadline=assistant.time.monotonic() - 1,
            )
        urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
