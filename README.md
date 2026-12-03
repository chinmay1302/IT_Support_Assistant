# IT Support Assistant Demos

The project has two independently runnable versions:

- Rule-based: `python3 it_support_assistant.py`
- LLM-backed: `python3 it_support_assistant_llm.py`

The LLM version uses an OpenAI-compatible chat-completions endpoint and Python's
standard library; no extra package is required. Put the API key, model, and
endpoint in a `.env` file next to the script (this file is gitignored):

```sh
cp .env.example .env
```

```sh
IT_LLM_API_KEY=your-api-key
IT_LLM_MODEL=openai/gpt-oss-120b
IT_LLM_BASE_URL=https://api.groq.com/openai/v1
```

```sh
python3 it_support_assistant_llm.py "My account is locked and I cannot sign in."
```

The loader only reads `IT_LLM_API_KEY`, `IT_LLM_MODEL`, and `IT_LLM_BASE_URL`.
Values already set in the shell override the file. A remote endpoint requires
an API key. For a server on `localhost`, set `IT_LLM_BASE_URL` to its `/v1`
URL and `IT_LLM_MODEL` to a model it serves; the API key may be omitted. The
assistant sends the question and the sample IT policies to the configured
endpoint. Only use an endpoint approved for the information you submit.

The LLM can choose `ANSWER` or `ESCALATE` and invoke the mock
`create_it_ticket` function. Answers are replaced with the matching verified
policy text, and Wi-Fi password requests are always escalated without exposing
or inventing a credential.

Run the existing rule-based checks and offline LLM workflow tests with:

```sh
python3 test.py
python3 -m unittest test_llm_assistant.py
```
