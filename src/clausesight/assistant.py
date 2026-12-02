"""The contract assistant: agentic RAG with ONE agent and deterministic tools (Layer 4).

Loop:  question -> the model picks tools -> code runs them over the working contract ->
       results go back -> ... (at most MAX_ROUNDS) -> a final structured, cited answer.

Rules that keep it grounded (the project's architectural principle):
  - The model never sees the contract. It sees only what the tools return: retrieved clauses,
    clause lookups, rule-based risk flags. Every tool is deterministic code.
  - Evidence = the clauses whose FULL TEXT a tool returned during this turn, plus the risk-rule
    results it returned (cited as "risk:<FLAG>"). The final answer may cite only those
    (enum-constrained), and `validate` re-checks it deterministically. A clause the model only saw
    a heading of, or remembered from an earlier turn, is not evidence. A rule result is citable
    because it is deterministic output with a version -- that is how "no liability cap was found"
    gets a source even though no clause can show an absence.
  - The loop is bounded and every tool call is logged, so each answer has a visible trace.
  - Tool calls are run by this code, not by the SDK (automatic function calling is disabled).
"""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from clausesight.answer import (
    FALLBACK_MODELS,
    GroundedAnswer,
    _retryable,
    _where,
    _with_retry,
    api_key,
    model_name,
    response_schema,
    validate,
)
from clausesight.labels import section_ref, type_label

MAX_ROUNDS = 4          # tool-calling rounds per question
TEXT_LIMIT = 1500       # characters of clause text per tool result

SYSTEM = """You are ClauseSight, an assistant that answers questions about ONE contract.
You cannot see the contract. Use the tools to find the relevant clauses, then answer.
- Start with search_clauses. Search again with different words if the results do not answer.
- Use get_clause to read a clause another clause refers to (for example "Section 11").
- Use risk_flags for questions about risks or missing protections.
- Base every statement only on clause text the tools returned. Quote amounts, periods and names exactly.
- If the clauses you found do not answer the question, say so. Do not guess or use outside knowledge.
- Describe what the contract says; do not give legal advice."""

FINAL = ("Now give your final answer as JSON. Every sentence must cite, in clause_ids, the id(s) of "
         "the clause(s) whose text supports it. If the clauses you found do not answer the question, "
         "set found=false.")

TOOLS = [
    {"name": "search_clauses",
     "description": "Hybrid search (BM25 + embeddings + learned reranker) over the contract's clauses. "
                    "Returns the top matching clauses with their full text.",
     "parameters_json_schema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "What to look for, in plain words."}},
         "required": ["query"]}},
    {"name": "get_clause",
     "description": "Full text of one clause by its id, or by its section number (e.g. '11.6' or '10.3(c)'), "
                    "with the ids of its sub-clauses.",
     "parameters_json_schema": {"type": "object", "properties": {
         "clause": {"type": "string", "description": "A clause id or a section number."}},
         "required": ["clause"]}},
    {"name": "risk_flags",
     "description": "Rule-based risk flags for this contract (e.g. missing liability cap), each with "
                    "severity and the ids of the clauses that triggered it.",
     "parameters_json_schema": {"type": "object", "properties": {}}},
    {"name": "list_clauses_by_type",
     "description": "Section numbers and headings (no text) of clauses classified as a type, e.g. "
                    "'termination', 'confidentiality', 'governing_law'.",
     "parameters_json_schema": {"type": "object", "properties": {
         "clause_type": {"type": "string"}}, "required": ["clause_type"]}},
]


@dataclass(frozen=True)
class Step:
    tool: str
    args: dict
    clause_ids: tuple[str, ...]     # clauses whose full text this call returned (evidence)
    summary: str


@dataclass
class Turn:
    question: str
    answer: GroundedAnswer
    steps: list[Step] = field(default_factory=list)


class ContractTools:
    """The agent's tools: plain deterministic functions over the working contract."""

    def __init__(self, working: Sequence, search, flags: list[dict]):
        self.working = list(working)
        self.by_id = {w.id: w for w in self.working}
        self.by_ref = {section_ref(w.section_path): w for w in self.working}
        self.search = search
        self.flags = flags

    def _clause(self, w) -> dict:
        return {"id": w.id, "section": section_ref(w.section_path), "heading": w.heading or "",
                "type": type_label(w.clause_type.value), "source": _where(w),
                "text": w.text[:TEXT_LIMIT] + (" …" if len(w.text) > TEXT_LIMIT else "")}

    def run(self, name: str, args: dict) -> tuple[dict, tuple[str, ...], str]:
        """Returns (result for the model, evidence ids, one-line summary for the trace)."""
        if name == "search_clauses":
            hits = self.search(str(args.get("query", "")), 5)
            ws = [h.clause for h in hits]
            return ({"clauses": [self._clause(w) for w in ws]}, tuple(w.id for w in ws),
                    "§ " + ", § ".join(section_ref(w.section_path) for w in ws))
        if name == "get_clause":
            key = str(args.get("clause", "")).strip().lstrip("§ ").strip()
            w = self.by_id.get(key) or self.by_ref.get(key)
            if w is None:
                return {"error": f"No clause '{key}'."}, (), f"'{key}' not found"
            kids = [x.id for x in self.working
                    if x.section_path[:-1] == w.section_path and x.part == w.part]
            return ({**self._clause(w), "sub_clause_ids": kids}, (w.id,),
                    f"§ {section_ref(w.section_path)}")
        if name == "risk_flags":
            out, ids = [], []
            for f in self.flags:
                rule = f"risk:{f['flag']}"
                item = {"rule_id": rule, "flag": f["flag"], "severity": f["severity"], "basis": f["basis"],
                        "finding": ("no matching clause found anywhere in the contract" if f["mode"] == "absent"
                                    else "provision found"), "rules_version": f["rules_version"]}
                first = next((self.by_id[c] for c in f["citations"] if c in self.by_id), None)
                if first is not None:
                    item["triggering_clause"] = self._clause(first)
                    ids.append(first.id)
                out.append(item)
                ids.append(rule)
            return {"flags": out}, tuple(dict.fromkeys(ids)), f"{len(self.flags)} flag(s)"
        if name == "list_clauses_by_type":
            t = str(args.get("clause_type", "")).strip().lower().replace(" ", "_")
            ws = [w for w in self.working if w.clause_type.value == t]
            return ({"clauses": [{"id": w.id, "section": section_ref(w.section_path),
                                  "heading": w.heading or ""} for w in ws]}, (),
                    f"{len(ws)} {type_label(t).lower()} clause(s)")
        return {"error": f"Unknown tool {name}"}, (), "unknown tool"


def _generate(client, models: list[str], used: list[str], sleep, **kw):
    """Call the model already in use this turn, else the next one that answers. A switch (an
    overload or a rate limit mid-turn) is recorded in `used`, so the answer names every model."""
    last = None
    order = list(dict.fromkeys([*used[-1:], *models]))
    for m in order:
        try:
            resp, _ = _with_retry(lambda m=m: client.models.generate_content(model=m, **kw),
                                  attempts=2, sleep=sleep, max_wait=5)
            if not used or used[-1] != m:
                used.append(m)
            return resp
        except Exception as e:
            last = e
            if not _retryable(e):
                raise
    raise last


def ask(question: str, tools: ContractTools, history: Sequence[Turn] = (), *, client=None,
        model: str | None = None, fallbacks: Sequence[str] = FALLBACK_MODELS,
        max_rounds: int = MAX_ROUNDS, sleep: Callable[[float], None] = time.sleep,
        on_step: Callable[[Step], None] | None = None) -> Turn:
    """Answer `question` about the contract behind `tools`. `on_step` is called after every tool
    call, so a UI can show the trace live."""
    from google.genai import types  # lazy: the app runs without the SDK configured
    if client is None:
        from google import genai

        from clausesight.answer import TIMEOUT_MS
        client = genai.Client(api_key=api_key(), http_options=types.HttpOptions(timeout=TIMEOUT_MS))
    models = list(dict.fromkeys([model or model_name(), *fallbacks]))
    used: list[str] = []
    t0 = time.perf_counter()
    turn = Turn(question, GroundedAnswer(question, "error"))

    # Short conversational memory: earlier questions and answers as text. Their citations are NOT
    # carried over -- this turn's answer must be grounded in clauses fetched in this turn.
    contents = []
    for h in list(history)[-3:]:
        contents += [types.Content(role="user", parts=[types.Part(text=h.question)]),
                     types.Content(role="model", parts=[types.Part(text=h.answer.text or "Not found.")])]
    contents.append(types.Content(role="user", parts=[types.Part(text=question)]))

    tool_config = types.GenerateContentConfig(
        system_instruction=SYSTEM, temperature=0.0,
        tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**t) for t in TOOLS])],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
    evidence: dict[str, None] = {}
    try:
        for _ in range(max_rounds):
            resp = _generate(client, models, used, sleep, contents=contents, config=tool_config)
            calls = resp.function_calls or []
            if not calls:
                break
            contents.append(resp.candidates[0].content)
            parts = []
            for fc in calls:
                args = dict(fc.args or {})
                result, ids, summary = tools.run(fc.name, args)
                evidence.update(dict.fromkeys(ids))
                turn.steps.append(Step(fc.name, args, ids, summary))
                if on_step:
                    on_step(turn.steps[-1])
                parts.append(types.Part.from_function_response(name=fc.name, response=result))
            contents.append(types.Content(role="user", parts=parts))

        ids = list(evidence)
        if not ids:   # nothing was retrieved, so nothing can be cited
            turn.answer = GroundedAnswer(question, "not_found", model=used[0] if used else models[0],
                                         latency_s=time.perf_counter() - t0)
            return turn
        contents.append(types.Content(role="user", parts=[types.Part(text=FINAL)]))
        final = _generate(client, models, used, sleep, contents=contents, config=types.GenerateContentConfig(
            system_instruction=SYSTEM, temperature=0.0, response_mime_type="application/json",
            response_schema=response_schema(ids)))
        out = validate(question, json.loads(final.text or "{}"), ids)
        turn.answer = GroundedAnswer(**{**out.__dict__, "model": " → ".join(used), "attempts": len(turn.steps) + 1,
                                        "latency_s": time.perf_counter() - t0})
    except Exception as e:  # noqa: BLE001 -- surfaced in the UI as status="error"
        turn.answer = GroundedAnswer(question, "error", context_ids=tuple(evidence),
                                     model=" → ".join(models), latency_s=time.perf_counter() - t0,
                                     error=str(e)[:300])
    return turn
