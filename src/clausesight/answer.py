"""Grounded answer generation: the "AG" in RAG.

The model sees ONLY the clauses retrieval returned for this question -- never the contract --
and must answer as structured data:  {found, sentences: [{text, clause_ids}]}.

  1. Constrained decoding: `clause_ids` is an enum of exactly the retrieved ids, so the model
     cannot emit any other id.
  2. Deterministic validation anyway (`validate`): every sentence must cite at least one
     retrieved clause, or the answer is "partial"; an id outside the context makes it "invalid".
  3. Abstention is an answer: `found=false` -> "not_found". Saying "the clauses don't say" is
     correct behaviour, and it is measured by the answer evaluation.

The model interprets; code decides what counts as supported. Temperature 0. Overload errors
(503) and rate limits (429) are retried with backoff; anything else is reported, not retried.
"""

import json
import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import create_model

from clausesight.search import Hit

Status = Literal["supported", "partial", "invalid", "not_found", "error"]

SYSTEM = """You answer questions about ONE contract using ONLY the numbered clauses provided.
Rules:
- Use only facts stated in the provided clauses. No outside knowledge, no assumptions.
- Every sentence must list, in clause_ids, the id(s) of the clause(s) that state it.
- Quote amounts, periods, dates and party names exactly as written.
- If the clauses do not answer the question, set found=false and return no sentences.
- At most 4 short sentences. Describe what the contract says; do not give legal advice."""


@dataclass(frozen=True)
class Cited:
    text: str
    clause_ids: tuple[str, ...]


@dataclass(frozen=True)
class GroundedAnswer:
    question: str
    status: Status
    sentences: tuple[Cited, ...] = ()
    context_ids: tuple[str, ...] = ()
    invalid: tuple[str, ...] = ()   # cited ids NOT in the context (constrained decoding should make this empty)
    uncited: int = 0                # sentences that cite nothing
    model: str = ""
    attempts: int = 0
    latency_s: float = 0.0
    error: str | None = None
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences)

    @property
    def cited(self) -> list[str]:
        return list(dict.fromkeys(i for s in self.sentences for i in s.clause_ids if i in self.context_ids))

    @property
    def supported(self) -> bool:
        return self.status == "supported"


def _where(c) -> str:
    """Provenance as the model sees it -- never a location the clause does not have."""
    prov = getattr(c, "provenance", "original")
    if prov == "added":
        return "added by the user; not in the original PDF"
    pages = f"pages {c.page_start}-{c.page_end}"
    return f"{pages}; wording edited by the user" if prov == "edited" else pages


def context_block(hits: Sequence[Hit]) -> str:
    """The only contract text the model ever sees: the retrieved clauses, with their ids,
    section path, provenance and heading."""
    parts = []
    for h in hits:
        c = h.clause
        path = " > ".join([*c.ancestor_headings, c.heading or ""]).strip(" >")
        parts.append(f"[{c.id}] (§ {' > '.join(c.section_path)}; {_where(c)}) {path}\n{c.text}")
    return "\n\n".join(parts)


def response_schema(context_ids: Sequence[str]):
    """Pydantic schema whose clause_ids field only admits the retrieved ids (an enum)."""
    ids = Literal[tuple(context_ids)] if context_ids else str
    sentence = create_model("Sentence", text=(str, ...), clause_ids=(list[ids], ...))
    return create_model("GroundedReply", found=(bool, ...), sentences=(list[sentence], ...))


def validate(question: str, raw: dict, context_ids: Sequence[str]) -> GroundedAnswer:
    """Deterministic: decides the status from the model's structured reply."""
    allowed = set(context_ids)
    sentences = tuple(Cited(str(s.get("text", "")).strip(), tuple(dict.fromkeys(s.get("clause_ids") or ())))
                      for s in raw.get("sentences") or () if str(s.get("text", "")).strip())
    if not raw.get("found") or not sentences:
        return GroundedAnswer(question, "not_found", context_ids=tuple(context_ids), raw=raw)
    invalid = tuple(dict.fromkeys(i for s in sentences for i in s.clause_ids if i not in allowed))
    uncited = sum(1 for s in sentences if not any(i in allowed for i in s.clause_ids))
    status: Status = "invalid" if invalid else ("partial" if uncited else "supported")
    return GroundedAnswer(question, status, sentences, tuple(context_ids), invalid, uncited, raw=raw)


TIMEOUT_MS = 30_000
# Interactive use only: if the primary model is overloaded, try these in order. The model that
# actually answered is recorded on the answer. Evaluation passes fallbacks=() and pins one model,
# because a score produced by a silent mix of models is neither reproducible nor defensible.
FALLBACK_MODELS = ("gemini-3.1-flash-lite", "gemini-3.8-flash")


def _retryable(e: Exception) -> bool:
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    text = f"{type(e).__name__} {e}".lower()
    return (code in (429, 500, 503, 504) or "unavailable" in text or "resource_exhausted" in text
            or "timeout" in text or "timed out" in text or "deadline" in text)


def retry_delay(e: Exception) -> float:
    """Seconds Google asks us to wait on a 429 (its RetryInfo), or 0 if it gives none."""
    m = re.search(r"retryDelay'?\W+(\d+(?:\.\d+)?)s", str(e))
    return float(m.group(1)) if m else 0.0


def _with_retry(fn: Callable[[], object], attempts: int = 4, base: float = 2.0,
                sleep: Callable[[float], None] = time.sleep, max_wait: float = 60.0) -> tuple[object, int]:
    """Retry overloads and rate limits with backoff. A 429 whose requested wait exceeds `max_wait`
    is re-raised at once: interactive callers would rather switch model than make the user wait."""
    for k in range(1, attempts + 1):
        try:
            return fn(), k
        except Exception as e:
            if k == attempts or not _retryable(e):
                raise
            wait = max(retry_delay(e), base * 2 ** (k - 1))   # 2s, 4s, 8s, or Google's RetryInfo
            if wait > max_wait:
                raise
            sleep(wait)
    raise AssertionError("unreachable")


class OllamaClient:
    """A local model behind the same `client.models.generate_content(...)` call the Gemini SDK
    uses, so answer() runs unchanged on either backend. Free, no quota, nothing leaves the
    machine, and the weights are pinned by digest, which makes an evaluation exactly repeatable.
    Structured output uses Ollama's `format` (a JSON schema), so the enum constraint on clause
    ids carries over. Standard library only: no new dependency."""

    def __init__(self, host: str = "http://localhost:11434", timeout_s: float = 300.0):
        self.host, self.timeout_s = host.rstrip("/"), timeout_s
        self.models = self

    def digest(self, model: str) -> str:
        import urllib.request
        with urllib.request.urlopen(f"{self.host}/api/tags", timeout=10) as r:
            tags = json.load(r)["models"]
        return next((m["digest"] for m in tags if m["name"] == model), "unknown")

    def generate_content(self, model: str, contents, config):
        """Accepts what the Gemini SDK accepts here -- a prompt string, or the assistant's list of
        types.Content with tool calls/results -- and returns a real types.GenerateContentResponse,
        so callers can't tell which backend answered."""
        import urllib.request

        from google.genai import types
        msgs = [{"role": "system", "content": config.system_instruction or ""}]
        for c in ([types.Content(role="user", parts=[types.Part(text=contents)])]
                  if isinstance(contents, str) else contents):
            for part in c.parts or []:
                if part.function_call:
                    msgs.append({"role": "assistant", "content": "", "tool_calls": [
                        {"function": {"name": part.function_call.name, "arguments": dict(part.function_call.args or {})}}]})
                elif part.function_response:
                    msgs.append({"role": "tool", "tool_name": part.function_response.name,
                                 "content": json.dumps(part.function_response.response)})
                elif part.text:
                    msgs.append({"role": "assistant" if c.role == "model" else "user", "content": part.text})
        body = {"model": model, "stream": False, "think": False, "messages": msgs,
                "options": {"temperature": 0, "seed": 0}}
        if getattr(config, "response_schema", None):
            body["format"] = _inline_refs(config.response_schema.model_json_schema())
        if getattr(config, "tools", None):
            body["tools"] = [{"type": "function", "function": {
                "name": f.name, "description": f.description, "parameters": f.parameters_json_schema}}
                for t in config.tools for f in (t.function_declarations or [])]
        req = urllib.request.Request(f"{self.host}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            msg = json.load(r)["message"]
        parts = [types.Part(function_call=types.FunctionCall(
                     name=tc["function"]["name"], args=tc["function"].get("arguments") or {}))
                 for tc in msg.get("tool_calls") or []]
        if msg.get("content") and not parts:
            parts.append(types.Part(text=msg["content"]))
        return types.GenerateContentResponse(candidates=[types.Candidate(
            content=types.Content(role="model", parts=parts or [types.Part(text="")]))])


def _inline_refs(schema: dict) -> dict:
    """Pydantic emits $defs/$ref; inline them so any JSON-schema consumer can use the schema."""
    defs = schema.get("$defs", {})

    def walk(x):
        if isinstance(x, dict):
            if "$ref" in x:
                return walk(defs[x["$ref"].split("/")[-1]])
            return {k: walk(v) for k, v in x.items() if k != "$defs"}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x
    return walk(schema)


def model_name() -> str:
    return os.environ.get("GEMINI_MODEL") or os.environ.get("CLAUSESIGHT_LLM_MODEL", "gemini-3.8-flash")


def api_key() -> str | None:
    """The assistant key if set (separate quota for the interactive demo), else the main key."""
    return os.environ.get("GEMINI_ASSISTANT_API_KEY") or os.environ.get("GEMINI_API_KEY")


def available() -> bool:
    return bool(api_key())


def answer(question: str, hits: Sequence[Hit], *, client=None, model: str | None = None,
           key: str | None = None, fallbacks: Sequence[str] = FALLBACK_MODELS,
           sleep: Callable[[float], None] = time.sleep) -> GroundedAnswer:
    """Grounded answer to `question` from the retrieved `hits` only."""
    model = model or model_name()
    ids = [h.clause.id for h in hits]
    if not hits:
        return GroundedAnswer(question, "not_found", model=model)
    from google.genai import types  # lazy: the app runs without the SDK configured
    if client is None:
        from google import genai
        # A hard timeout: one hung request must not freeze the app (a timeout is retried).
        client = genai.Client(api_key=key or api_key(),
                              http_options=types.HttpOptions(timeout=TIMEOUT_MS))
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM, temperature=0.0, response_mime_type="application/json",
        response_schema=response_schema(ids))
    prompt = f"Question: {question}\n\nClauses:\n{context_block(hits)}"
    t0 = time.perf_counter()
    tried, last_error, total = [], "", 0
    for m in dict.fromkeys([model, *fallbacks]):
        tried.append(m)
        try:
            resp, attempts = _with_retry(
                lambda m=m: client.models.generate_content(model=m, contents=prompt, config=config),
                attempts=2 if fallbacks else 4, sleep=sleep, max_wait=5 if fallbacks else 60)
            raw = json.loads(resp.text or "{}")
        except Exception as e:  # noqa: BLE001 -- retryable -> next model; otherwise reported
            total += 1
            last_error = str(e)[:300]
            if not _retryable(e):
                break
            continue
        out = validate(question, raw, ids)
        return GroundedAnswer(**{**out.__dict__, "model": m, "attempts": total + attempts,
                                 "latency_s": time.perf_counter() - t0})
    return GroundedAnswer(question, "error", context_ids=tuple(ids), model=" → ".join(tried),
                          latency_s=time.perf_counter() - t0, error=last_error)


# ------------------------------------------------------------------ legacy free-text citation check
# Kept for the free-text format (and its tests); the grounded path above uses structured output.
PROMPT_LEGACY = "Cite clause ids in square brackets after every sentence."
_CITE = re.compile(r"\[([^\[\]]+)\]")


@dataclass(frozen=True)
class Answer:
    text: str
    cited: list[str]          # ids cited that WERE in the context
    invalid: list[str]        # ids cited that were NOT in the context -> do not trust
    model: str

    @property
    def supported(self) -> bool:
        return bool(self.cited) and not self.invalid


def check(text: str, context_ids: list[str], model: str = "") -> Answer:
    """Deterministic citation check. '[a, b]' yields two ids -- unless the whole bracket is
    itself a valid id (a few clause ids contain commas, from defined-term labels)."""
    allowed = set(context_ids)
    raw = []
    for m in _CITE.findall(text):
        m = m.strip()
        raw += [m] if m in allowed else [p.strip() for p in m.split(",") if p.strip()]
    cited = [c for c in dict.fromkeys(raw) if c in allowed]
    invalid = [c for c in dict.fromkeys(raw) if c not in allowed]
    return Answer(text, cited, invalid, model)
