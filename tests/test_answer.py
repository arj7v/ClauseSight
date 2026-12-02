"""Grounded answer generation: validation rules, schema, retries. Offline: a fake model client."""

import json

import pytest

from clausesight.answer import _with_retry, answer, response_schema, validate
from clausesight.search import Hit
from tests.test_drafting import sample

IDS = ["doc|body|1", "doc|body|2"]


def test_supported_when_every_sentence_cites_a_retrieved_clause():
    a = validate("q", {"found": True, "sentences": [{"text": "Fees are due in 30 days.", "clause_ids": ["doc|body|2"]}]}, IDS)
    assert a.status == "supported" and a.cited == ["doc|body|2"]


def test_partial_when_a_sentence_cites_nothing():
    a = validate("q", {"found": True, "sentences": [{"text": "A.", "clause_ids": ["doc|body|1"]},
                                                    {"text": "B.", "clause_ids": []}]}, IDS)
    assert a.status == "partial" and a.uncited == 1


def test_invalid_when_a_citation_was_not_retrieved():
    a = validate("q", {"found": True, "sentences": [{"text": "A.", "clause_ids": ["doc|body|9"]}]}, IDS)
    assert a.status == "invalid" and a.invalid == ("doc|body|9",)


def test_found_false_is_an_answer_not_an_error():
    assert validate("q", {"found": False, "sentences": []}, IDS).status == "not_found"
    assert validate("q", {"found": True, "sentences": []}, IDS).status == "not_found"


def test_schema_only_admits_the_retrieved_ids():
    m = response_schema(IDS)
    m.model_validate({"found": True, "sentences": [{"text": "x", "clause_ids": ["doc|body|1"]}]})
    with pytest.raises(ValueError):
        m.model_validate({"found": True, "sentences": [{"text": "x", "clause_ids": ["doc|body|9"]}]})


class _Resp:
    def __init__(self, text):
        self.text = text


class _Server503(Exception):
    code = 503


class FakeClient:
    """Records what the model was shown; fails `fail` times with 503 first."""

    def __init__(self, reply, fail=0):
        self.reply, self.fail, self.prompts = reply, fail, []
        self.models = self

    def generate_content(self, model, contents, config):
        self.prompts.append(contents)
        if self.fail:
            self.fail -= 1
            raise _Server503("503 UNAVAILABLE")
        return _Resp(json.dumps(self.reply))


def _hits():
    return [Hit(i + 1, c, 1.0) for i, c in enumerate(sample()[:2])]


def test_the_model_sees_only_the_retrieved_clauses():
    hits = _hits()
    fake = FakeClient({"found": True, "sentences": [{"text": "x", "clause_ids": [hits[0].clause.id]}]})
    a = answer("What are the definitions?", hits, client=fake, model="m", sleep=lambda s: None)
    shown = fake.prompts[0]
    assert a.status == "supported"
    assert all(h.clause.id in shown for h in hits)
    assert sample()[2].text not in shown and sample()[3].text not in shown   # unretrieved clauses never sent


def test_overload_is_retried_then_succeeds():
    hits = _hits()
    fake = FakeClient({"found": False, "sentences": []}, fail=2)
    a = answer("q", hits, client=fake, model="m", fallbacks=(), sleep=lambda s: None)   # pinned model
    assert a.status == "not_found" and a.attempts == 3 and a.model == "m"


def test_non_retryable_errors_are_reported_not_retried():
    calls = []

    def boom():
        calls.append(1)
        raise ValueError("400 INVALID_ARGUMENT")

    with pytest.raises(ValueError):
        _with_retry(boom, sleep=lambda s: None)
    assert len(calls) == 1


def test_errors_become_status_error():
    fake = FakeClient({}, fail=99)
    a = answer("q", _hits(), client=fake, model="m", sleep=lambda s: None)
    assert a.status == "error" and "503" in a.error


class PerModelClient(FakeClient):
    """Model 'busy' is always overloaded; any other model answers."""

    def generate_content(self, model, contents, config):
        self.prompts.append(model)
        if model == "busy":
            raise _Server503("503 UNAVAILABLE")
        return _Resp(json.dumps(self.reply))


def test_interactive_use_falls_back_and_records_the_model_that_answered():
    fake = PerModelClient({"found": False, "sentences": []})
    a = answer("q", _hits(), client=fake, model="busy", fallbacks=("spare",), sleep=lambda s: None)
    assert a.status == "not_found" and a.model == "spare"


def test_evaluation_pins_one_model_and_never_falls_back():
    fake = PerModelClient({"found": False, "sentences": []})
    a = answer("q", _hits(), client=fake, model="busy", fallbacks=(), sleep=lambda s: None)
    assert a.status == "error" and set(fake.prompts) == {"busy"}


def test_ollama_client_translates_tool_calls_both_ways(monkeypatch):
    """The local backend must speak the same protocol as Gemini: tool calls out, tool results in."""
    import io
    import urllib.request

    from google.genai import types

    from clausesight.answer import OllamaClient

    sent = []

    def fake_urlopen(req, timeout):
        sent.append(json.loads(req.data))
        reply = {"message": {"role": "assistant", "content": "",
                             "tool_calls": [{"function": {"name": "search_clauses", "arguments": {"query": "law"}}}]}}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    contents = [types.Content(role="user", parts=[types.Part(text="What law?")]),
                types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name="search_clauses", args={"query": "x"}))]),
                types.Content(role="user", parts=[types.Part.from_function_response(name="search_clauses", response={"clauses": []})])]
    cfg = types.GenerateContentConfig(system_instruction="sys", tools=[types.Tool(function_declarations=[
        types.FunctionDeclaration(name="search_clauses", description="d", parameters_json_schema={"type": "object"})])])
    resp = OllamaClient().generate_content("qwen", contents, cfg)
    body = sent[0]
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool"]
    assert body["messages"][3]["tool_name"] == "search_clauses"
    assert body["tools"][0]["function"]["name"] == "search_clauses"
    assert body["options"] == {"temperature": 0, "seed": 0} and body["think"] is False
    assert resp.function_calls[0].name == "search_clauses" and resp.function_calls[0].args == {"query": "law"}
