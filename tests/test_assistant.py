"""The assistant's agent loop, offline: a scripted fake model drives real tool code."""

import json

from google.genai import types

from clausesight.assistant import ContractTools, ask
from clausesight.drafting.render import Edits
from clausesight.drafting.working import working_contract
from clausesight.search import Hit
from tests.test_drafting import sample


def call(name, **args):
    fc = types.FunctionCall(name=name, args=args)
    return types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=[types.Part(function_call=fc)]))])


def done():
    """The model's reply once it has stopped calling tools (no function call)."""
    return types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=[types.Part(text="I have what I need.")]))])


def final(obj):
    return types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=[types.Part(text=json.dumps(obj))]))])


class Scripted:
    """Returns the scripted responses in order and records every request."""

    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []
        self.models = self

    def generate_content(self, model, contents, config):
        self.requests.append((model, contents, config))
        return self.responses.pop(0)


def tools(flags=()):
    w = working_contract(sample(), Edits())
    search = lambda q, k: [Hit(i + 1, x, 1.0) for i, x in enumerate(w[2:3])]   # always returns § 2
    return ContractTools(w, search, list(flags)), w


def test_answer_cites_the_clauses_the_tools_returned():
    t, w = tools()
    pay = w[2].id
    fake = Scripted(call("search_clauses", query="payment terms"), done(),
                    final({"found": True, "sentences": [{"text": "Fees are due in thirty days.", "clause_ids": [pay]}]}))
    turn = ask("When are fees due?", t, client=fake, model="m", fallbacks=(), sleep=lambda s: None)
    assert turn.answer.status == "supported" and turn.answer.cited == [pay]
    assert [s.tool for s in turn.steps] == ["search_clauses"] and turn.steps[0].clause_ids == (pay,)


def test_the_model_never_sees_clauses_no_tool_returned():
    t, w = tools()
    fake = Scripted(call("search_clauses", query="payment"), done(),
                    final({"found": True, "sentences": [{"text": "x", "clause_ids": [w[2].id]}]}))
    ask("q", t, client=fake, model="m", fallbacks=(), sleep=lambda s: None)
    sent = " ".join(c.model_dump_json() for _, contents, _ in fake.requests for c in contents)
    assert "Fees are due" in sent                                   # § 2 was retrieved
    assert "Terms have these meanings" not in sent                  # § 1 was not


def test_citing_a_clause_that_was_not_fetched_is_invalid():
    t, w = tools()
    fake = Scripted(call("search_clauses", query="payment"), done(),
                    final({"found": True, "sentences": [{"text": "x", "clause_ids": [w[0].id]}]}))
    turn = ask("q", t, client=fake, model="m", fallbacks=(), sleep=lambda s: None)
    assert turn.answer.status == "invalid"


def test_no_tool_call_means_nothing_to_cite():
    t, _ = tools()
    fake = Scripted(final({"found": True, "sentences": [{"text": "From memory.", "clause_ids": []}]}))
    turn = ask("q", t, client=fake, model="m", fallbacks=(), sleep=lambda s: None)
    assert turn.answer.status == "not_found" and len(fake.requests) == 1   # no final call made


def test_absence_findings_cite_the_risk_rule():
    flag = {"flag": "MISSING_LIABILITY_CAP", "severity": "high", "basis": "Cap On Liability",
            "mode": "absent", "citations": [], "rules_version": "risk-rules-0.2.0"}
    t, _ = tools([flag])
    fake = Scripted(call("risk_flags"), done(),
                    final({"found": True, "sentences": [{"text": "No liability cap was found.",
                                                         "clause_ids": ["risk:MISSING_LIABILITY_CAP"]}]}))
    turn = ask("What are the risks?", t, client=fake, model="m", fallbacks=(), sleep=lambda s: None)
    assert turn.answer.status == "supported" and turn.answer.cited == ["risk:MISSING_LIABILITY_CAP"]


def test_the_tool_loop_is_bounded():
    t, w = tools()
    fake = Scripted(*[call("search_clauses", query=f"try {i}") for i in range(10)],
                    final({"found": True, "sentences": [{"text": "x", "clause_ids": [w[2].id]}]}))
    fake.responses = fake.responses[:3] + [fake.responses[-1]]
    turn = ask("q", t, client=fake, model="m", fallbacks=(), max_rounds=3, sleep=lambda s: None)
    assert len(turn.steps) == 3 and turn.answer.status == "supported"


def test_get_clause_accepts_a_section_number():
    t, w = tools()
    result, ids, _ = t.run("get_clause", {"clause": "§ 1(a)"})
    assert ids == (w[1].id,) and "Affiliate" in result["text"]
