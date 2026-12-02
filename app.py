"""ClauseSight demo front end (Phase 2).

Run:  streamlit run app.py

Everything shown is computed live by the tested layers (ingestion, hybrid retrieval,
learned reranker, risk rules). The only optional piece is the Gemini answer, which runs
only when GEMINI_API_KEY is set and is labelled as a Phase 3 preview.
"""

import hashlib
import re
import json
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
EXAMPLES = ROOT / "examples"
RESULTS = ROOT / "results"
RERANKER = RESULTS / "reranker.pkl"

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    pass

from clausesight import answer as llm                     # noqa: E402
from clausesight.assistant import ContractTools, ask       # noqa: E402
from clausesight.drafting.library import suggest           # noqa: E402
from clausesight.drafting.render import (                  # noqa: E402
    Added, Edits, front_matter, render_pdf,
)
from clausesight.ingestion.pipeline import ingest          # noqa: E402
from clausesight.labels import section_ref, type_label     # noqa: E402
from clausesight.drafting.working import (  # noqa: E402
    apply_table_changes, fingerprint, hidden_additions, to_blocks, working_contract,
)
from clausesight.search import METHODS, CachedEmbedder, ContractSearch  # noqa: E402

st.set_page_config(page_title="ClauseSight", page_icon=":material/gavel:", layout="wide")

# Look and feel come from .streamlit/config.toml (navy/amber/slate, EB Garamond + Lato), not CSS.
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|~<>$:])")


def md(text: str) -> str:
    """Escape text so st.markdown shows it literally (contract text is full of [ ] ( ) and $)."""
    return _MD_SPECIAL.sub(r"\\\1", text)


SEVERITY = {"high": (":red-badge[:material/error: High]"), "medium": (":orange-badge[:material/warning: Medium]"),
            "low": (":gray-badge[:material/info: Low]")}


# ---------------------------------------------------------------- cached heavy objects
# Two caches, because the two things change at different rates:
#   parse_contract  -- keyed by the PDF (hash + file name, which sets the document id). Parsing is
#                      the expensive, deterministic step; edits never invalidate it.
#   build_search    -- keyed by (PDF, fingerprint of the working contract). Any edit that could
#                      change a ranking changes the fingerprint; an unedited contract always hits
#                      the same entry. The working contract is passed as `_working`: the leading
#                      underscore tells Streamlit not to hash it -- the fingerprint is the key.
@st.cache_resource(show_spinner="Loading the embedding model…")
def embedder():
    from wordllama import WordLlama
    return CachedEmbedder(WordLlama.load())   # vectors cached by text hash across rebuilds


@st.cache_resource(show_spinner=False, max_entries=8)
def parse_contract(doc_hash: str, name: str, _pdf_bytes: bytes):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d, name)
        p.write_bytes(_pdf_bytes)
        t0 = time.perf_counter()
        doc, clauses = ingest(p)
    return doc, clauses, time.perf_counter() - t0


@st.cache_resource(show_spinner=False, max_entries=32)
def build_search(doc_hash: str, edits_fp: str, _working):
    t0 = time.perf_counter()
    cs = ContractSearch(_working, embedder(), RERANKER)   # BM25 rebuilt; dense mostly cache hits
    return cs, time.perf_counter() - t0


def short(text: str, n: int = 420) -> str:
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


def sync_table_edits(doc_key: str, row_ids: list[str], added_index: dict[str, int]) -> None:
    """on_change callback for the clause table. Streamlit runs callbacks BEFORE the script, so the
    working contract built at the top of the next run already reflects the tick. (Writing
    state.removed from the editor's return value lower in the script lagged one interaction:
    the Ask tab above it had already run.) The logic itself is the pure, tested
    working.apply_table_changes."""
    apply_table_changes(st.session_state["edits"][doc_key],
                        st.session_state[f"tbl-{doc_key}"]["edited_rows"], row_ids, added_index)


@st.cache_data(ttl=30, show_spinner=False)
def ollama_up() -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen("http://localhost:11434/api/version", timeout=1):
            return True
    except OSError:
        return False


BACKENDS = {"Gemini (hosted)": "gemini", "Qwen 3.5 9B (local)": "ollama"}
LOCAL_MODEL = "qwen3.5:9b"


def llm_backend(choice: str):
    """(client, model, fallbacks) for the chosen backend. Local: pinned weights, no fallback."""
    if BACKENDS[choice] == "ollama":
        return llm.OllamaClient(), LOCAL_MODEL, ()
    return None, None, llm.FALLBACK_MODELS


STATUS = {
    "supported": ":green-badge[:material/check_circle: Grounded in the contract]",
    "partial": ":orange-badge[:material/warning: Partly supported: a sentence cites nothing]",
    "invalid": ":red-badge[:material/error: Cited a clause it was not shown]",
    "not_found": ":gray-badge[:material/search_off: Not found in the retrieved clauses]",
    "error": ":red-badge[:material/cloud_off: Model unavailable]",
}


def cite_badge(cid: str, by_id: dict) -> str:
    if cid.startswith("risk:"):
        return f":violet-badge[:material/rule: rule · {cid[5:].replace('_', ' ').lower()}]"
    w = by_id.get(cid)
    if w is None:
        return ":gray-badge[§ ? · since removed]"
    extra = " · added" if w.provenance == "added" else " · edited" if w.provenance == "edited" else ""
    return f":blue-badge[§ {md(section_ref(w.section_path))}{extra}]"


def render_answer(a, by_id: dict) -> None:
    """A grounded answer: status, each sentence with its citations, the cited clauses, provenance."""
    st.markdown(STATUS[a.status])
    if a.status == "error":
        quota = "429" in (a.error or "") or "RESOURCE_EXHAUSTED" in (a.error or "")
        st.caption("Gemini's free-tier quota is used up for today; switch the answer model to the local "
                   "Qwen in the sidebar." if quota else f"{md((a.error or '')[:200])}")
        return
    if a.status == "not_found":
        st.markdown("The clauses that were retrieved don't answer this, so no answer is given.")
    for snt in a.sentences:
        st.markdown(md(snt.text) + " " + " ".join(cite_badge(i, by_id) for i in snt.clause_ids))
    cited = [i for i in a.cited if i in by_id]
    if cited:
        with st.expander(f"Cited clauses ({len(cited)})", icon=":material/description:"):
            for i in cited:
                w = by_id[i]
                st.markdown(f"**§ {md(section_ref(w.section_path))}&nbsp; {md(w.heading or '')}**")
                st.caption(md(short(w.text, 600)))
    st.caption(f"{a.model} · {a.latency_s:.0f} s · citations checked by code, not by the model")


def pages_of(c) -> str:
    if c.page_start is None:
        return "—"
    return f"p. {c.page_start}" if c.page_start == c.page_end else f"pp. {c.page_start}–{c.page_end}"


def clause_card(rank, c, score=None, highlight=None):
    """`c` is a WorkingClause. Its citation is built only from fields it actually has: an added
    clause has no page or offsets, so none are shown -- it is cited as an addition instead."""
    prov = getattr(c, "provenance", "original")
    head = c.heading or f"Section {section_ref(c.section_path)}"
    path = " › ".join(c.ancestor_headings)   # parent headings only; the heading itself is shown above
    ctype = type_label(c.clause_type.value) + (" (inherited)" if c.type_inherited_from else "")
    if highlight and highlight in c.text:
        i = c.text.index(highlight)
        body = md(c.text[:i]) + ":orange-background[" + md(highlight) + "]" + md(c.text[i + len(highlight):])
    else:
        body = md(short(c.text))
    with st.container(border=True):
        st.markdown(f"**{rank}.&nbsp; {md(head)}**")
        if path:
            st.caption(md(path))
        badges = f":gray-badge[§ {md(section_ref(c.section_path))}] "
        if prov == "added":
            badges += ":orange-badge[:material/add_circle: added · not in original PDF] "
        else:
            badges += f":gray-badge[{pages_of(c)}] "
            if prov == "edited":
                badges += ":violet-badge[:material/edit: edited] "
        badges += f":blue-badge[{md(ctype)}]"
        if score is not None and score > -1e8:
            badges += f" :gray[score {score:.3f}]"
        st.markdown(badges)
        st.markdown(body)
        if prov == "added":
            st.caption(f"Citation `{c.id}` · added · template: {c.template} · not in original PDF")
        elif prov == "edited":
            st.caption(f"Citation `{c.id}` · original location: characters {c.char_start}–{c.char_end} "
                       "· wording edited")
        else:
            st.caption(f"Citation `{c.id}` · characters {c.char_start}–{c.char_end}")


# ---------------------------------------------------------------- header + source
with st.container(horizontal=True, vertical_alignment="bottom"):
    st.title("ClauseSight", anchor=False, width="stretch")
    st.badge("Phase 2 · deterministic pipeline", icon=":material/verified:", color="blue")
st.caption("Contract analysis with hybrid retrieval. Every result and every risk flag cites the exact "
           "clause it came from.")

with st.sidebar:
    st.header("Contract")
    examples = sorted(EXAMPLES.glob("*.pdf"))
    src = st.segmented_control("Source", ["Example contract", "Upload a PDF"], default="Example contract",
                               required=True, label_visibility="collapsed", width="stretch")
    if src == "Example contract":
        if not examples:
            st.error("No PDFs in examples/.")
            st.stop()
        pick = st.selectbox("Example", examples, format_func=lambda p: p.stem.split("_", 1)[-1].replace("_", " "))
        pdf_bytes, name = pick.read_bytes(), pick.name
    else:
        up = st.file_uploader("Contract PDF", type=["pdf"])
        if not up:
            st.caption("Upload a contract PDF to begin.")
            st.stop()
        pdf_bytes, name = up.getvalue(), up.name

    st.subheader("How it works", anchor=False)
    st.markdown("1. PDF parsed into a clause tree with stable IDs, headings, pages and offsets\n"
                "2. BM25 and WordLlama dense scores fused by rank (RRF)\n"
                "3. Learned reranker reorders the top 50 using the clause type\n"
                "4. Deterministic risk rules, each citing the clause that triggered it")
    st.subheader("Answer model", anchor=False)
    options = [b for b, v in BACKENDS.items() if (v == "gemini" and llm.available()) or (v == "ollama" and ollama_up())]
    backend = st.segmented_control("Answer model", options or list(BACKENDS), default=(options or list(BACKENDS))[0],
                                   required=True, label_visibility="collapsed", width="stretch", key="backend")
    st.caption("Free tier: 20 requests a day per model; falls back across Flash models when one is busy."
               if BACKENDS[backend] == "gemini" else
               "Runs on this Mac through Ollama: no quota and nothing leaves the machine, but slower.")
    if not RERANKER.exists():
        st.warning("results/reranker.pkl missing — run scripts/eval_retrieval.py. "
                   "Learned reranker disabled.")

doc_hash = hashlib.sha1(pdf_bytes).hexdigest()
key = doc_hash[:12]
state = st.session_state.setdefault("edits", {}).setdefault(key, Edits())

with st.spinner(f"Parsing {name}…"):
    try:
        doc, clauses, t_parse = parse_contract(doc_hash, name, pdf_bytes)
    except Exception as e:  # surface parser failures instead of a stack trace on stage
        st.error(f"Could not parse this PDF: {e}")
        st.stop()

if not clauses:
    try:
        _L = json.loads((RESULTS / "layer1_eval.json").read_text())
        _known = f"{_L['documents_with_zero_clauses']} of {_L['pdfs_ingested']} CUAD contracts behave this way"
    except Exception:
        _known = "some CUAD contracts behave this way"
    st.warning("No numbered clause structure found in this PDF. "
               f"This is a known Phase 2 limitation, cause not yet diagnosed: {_known}.")
    st.stop()

working = working_contract(clauses, state)   # the single source of truth for every view
cs, t_index = build_search(doc_hash, fingerprint(working), working) if working else (None, 0.0)
flags, detections = cs.risks() if cs else ([], {})
n_added = sum(w.provenance == "added" for w in working)
n_removed = len(clauses) - (len(working) - n_added)
from_pdf = [w for w in working if w.provenance != "added"]   # "by rules" excludes template-typed additions
classified = sum(w.clause_type.value != "unclassified" for w in from_pdf)
change = " · ".join(x for x in (f"+{n_added} added" if n_added else "",
                                f"−{n_removed} removed" if n_removed else "") if x)
m = st.columns(5)
m[0].metric("Pages", doc.page_count, border=True, height="stretch")
m[1].metric("Clauses", len(working), delta=f"{len(clauses)} original · {change}" if change else None,
            delta_color="off", delta_arrow="off", border=True, height="stretch")
m[2].metric("Classified by rules", f"{classified / max(1, len(from_pdf)):.0%}", border=True, height="stretch")
m[3].metric("Risk flags", len(flags), border=True, height="stretch")
m[4].metric("Parse + index", f"{t_parse + t_index:.1f} s", border=True, height="stretch")

tab_chat, tab_ask, tab_risk, tab_tree, tab_edit, tab_eval = st.tabs(
    [":material/forum: Assistant", ":material/search: Search clauses", ":material/flag: Risk flags",
     ":material/account_tree: Clause structure", ":material/edit_document: Edit & export",
     ":material/monitoring: Evaluation"])

# ---------------------------------------------------------------- assistant (agentic RAG)
by_id = {w.id: w for w in working}
with tab_chat:
    st.caption("Ask in plain English. The assistant searches this contract with deterministic tools, "
               "then answers citing the clauses it read. It never sees the whole contract, and code "
               "rejects any citation to a clause it was not shown.")
    if cs is None:
        st.caption("Every clause has been removed in Edit & export, so there is nothing to ask about.")
    else:
        history = st.session_state.setdefault("chat", {}).setdefault(key, [])
        for t in history:
            with st.chat_message("user"):
                st.markdown(md(t.question))
            with st.chat_message("assistant", avatar=":material/gavel:"):
                if t.steps:
                    with st.expander(f"Used {len(t.steps)} tool call(s)", type="compact"):
                        for stp in t.steps:
                            with st.expander(f"{stp.tool.replace('_', ' ')} → {md(stp.summary)}", type="step"):
                                st.caption(md(json.dumps(stp.args)))
                render_answer(t.answer, by_id)
        new_turn = st.container()   # the new exchange renders here, above the input box
        chips = st.empty()
        picked = None
        if not history:
            picked = chips.pills("Try asking", ["What law governs this agreement?",
                                                "What happens to confidential information when it ends?",
                                                "Can either party terminate early?",
                                                "What are the biggest risks in this contract?"],
                                 key=f"chips-{key}")
        typed = st.chat_input("Ask about this contract", submit_mode="disable", key=f"chat-{key}")
        prompt = typed or picked
        if prompt:
            chips.empty()
            with new_turn.chat_message("user"):
                st.markdown(md(prompt))
            with new_turn.chat_message("assistant", avatar=":material/gavel:"):
                tools = ContractTools(working, lambda q_, k_: cs.search(q_, k=k_), flags)
                client, model, fallbacks = llm_backend(backend)
                with st.status(":shimmer[Searching the contract]", type="compact") as status:
                    def show(stp):
                        st.status(f"{stp.tool.replace('_', ' ')} → {stp.summary}", type="step", state="complete")
                    turn = ask(prompt, tools, history, client=client, model=model,
                               fallbacks=fallbacks, on_step=show)
                    status.update(label=f"Used {len(turn.steps)} tool call(s) · {turn.answer.latency_s:.0f} s",
                                  state="error" if turn.answer.status == "error" else "complete")
                render_answer(turn.answer, by_id)
            history.append(turn)

# ---------------------------------------------------------------- search
SAMPLES = [
    "What law governs this agreement?",
    "Can either party terminate for convenience, and with what notice?",
    "Is there a cap on liability?",
    "Is there an exclusivity obligation?",
    "Can the agreement be assigned or transferred on a change of control?",
    "What are the confidentiality obligations?",
    "Who owns the intellectual property?",
    "Is there an indemnification clause?",
]
with tab_ask:
    c1, c2 = st.columns([3, 2])
    sample = c2.selectbox("Sample questions", SAMPLES, index=None, placeholder="Choose a sample question")
    q = c1.text_input("Question", value=sample or "", key="question",
                      placeholder="e.g. What is the governing law?")
    if cs is None:
        st.caption("Every clause has been removed in Edit & export, so there is nothing to search.")
        st.stop()
    methods = [mth for mth in METHODS if mth != "Learned reranker" or cs.model is not None]
    method = st.segmented_control("Ranking", methods, default=methods[-1], required=True)
    if q.strip():
        t0 = time.perf_counter()
        hits = cs.search(q, method, k=5)
        ms = (time.perf_counter() - t0) * 1000
        qt = cs.query_type(q)
        st.caption(f"Question type from Layer 1 rules: **{type_label(qt) if qt else 'none detected'}** · "
                   f"{ms:.0f} ms · top 5 of {len(working)} clauses")

        if st.button("Answer from these 5 clauses", icon=":material/auto_awesome:", key="rag-answer"):
            client, model, fallbacks = llm_backend(backend)
            with st.spinner("Answering from the 5 retrieved clauses only…"):
                a = llm.answer(q, hits, client=client, model=model, fallbacks=fallbacks)
            with st.container(border=True):
                render_answer(a, by_id)

        for h in hits:
            clause_card(h.rank, h.clause, h.score)

        with st.expander("Compare ranking methods side by side"):
            rows = {mth: [f"§ {section_ref(x.clause.section_path)} · {x.clause.heading or ''}"[:60]
                          for x in cs.search(q, mth, k=5)] for mth in methods}
            st.dataframe(pd.DataFrame(rows, index=[f"#{i}" for i in range(1, 6)]),
                         width="stretch")
            try:
                _ov = json.loads((RESULTS / "retrieval_eval.json").read_text())["overall_test"]
                st.caption("Same index, same question. Held-out test MRR: " + " · ".join(
                    f"{lbl} {_ov[key]['MRR']:.3f}" for lbl, key in (
                        ("BM25", "BM25"), ("Dense", "Dense (WordLlama)"), ("Hybrid RRF", "Hybrid RRF"),
                        ("Learned reranker", "Hybrid + learned reranker"))) + ".")
            except Exception:
                st.caption("Same index, same question.")

# ---------------------------------------------------------------- risk
with tab_risk:
    st.caption("Deterministic regex detectors (risk-rules-0.2.0). Some flags fire on ABSENCE — "
               "e.g. no liability cap found anywhere is itself the risk.")
    if not flags:
        st.info("No risk flags fired for this contract.")
    order = {"high": 0, "medium": 1, "low": 2}
    for f in sorted(flags, key=lambda f: order[f["severity"]]):
        label = f["flag"].replace("_", " ").capitalize()
        mode = "not found in contract" if f["mode"] == "absent" else "found"
        st.markdown(f'{SEVERITY[f["severity"]]} &nbsp;**{label}** &nbsp;:gray[{md(f["basis"])}: {mode}]')
        dets = detections.get(f["basis"], [])
        if dets:
            with st.expander(f"Evidence: {len(dets)} clause(s)", icon=":material/description:"):
                for i, d in enumerate(dets[:5], 1):
                    clause_card(i, cs.clause(d.clause_id), highlight=d.matched_text)
        else:
            st.caption("No clause matched any detector for this category — the absence is the finding.")
    with st.expander("All detections (including ones that are not risks)"):
        st.dataframe(pd.DataFrame([{"category": k, "clauses": len(v),
                                    "first citation": v[0].clause_id} for k, v in detections.items()]),
                     width="stretch", hide_index=True)

# ---------------------------------------------------------------- tree
with tab_tree:
    df = pd.DataFrame([{
        "section": w.path_str, "depth": len(w.section_path), "heading": w.heading or "",
        "type": w.clause_type.value,
        "type source": ("template" if w.provenance == "added" else
                        "inherited" if w.type_inherited_from else (w.source.type_source or "")),
        "status": w.provenance, "pages": pages_of(w), "text": short(w.text, 140), "id": w.id,
    } for w in working])
    types = sorted(df["type"].unique(), key=type_label)
    sel = st.multiselect("Filter by clause type", types, format_func=type_label)  # returns raw keys
    view = df[df["type"].isin(sel)] if sel else df          # filter on raw keys
    display_df = view.copy()
    display_df["type"] = display_df["type"].map(type_label)   # labels on the displayed copy only
    st.dataframe(display_df, width="stretch", hide_index=True, height=520, column_config={
        "section": st.column_config.TextColumn(width="small"),
        "depth": st.column_config.NumberColumn(width="small"),
        "heading": st.column_config.TextColumn(width="medium"),
        "type": st.column_config.TextColumn(width="medium"),
        "text": st.column_config.TextColumn(width="large"),
    })
    st.caption(f"{len(view)} of {len(working)} clauses. IDs are derived from structure, so the "
               "same contract always yields the same IDs — that is what makes citations stable.")

# ---------------------------------------------------------------- edit & export
with tab_edit:
    d_title, d_pre, d_a, d_b = front_matter(doc.full_text, clauses)

    st.caption("Remove clauses, edit their wording, add standard clauses, and download the result as a "
               "contract PDF. Existing clauses keep their numbers so the contract's own cross-references "
               "stay valid; added clauses are numbered after the last section. Template language is for "
               "discussion, not legal advice.")

    st.subheader("Document details", anchor=False)
    c1, c2, c3 = st.columns([2, 1, 1])
    title = c1.text_input("Title", d_title, key=f"title-{key}")
    party_a = c2.text_input("First party", d_a, key=f"pa-{key}")
    party_b = c3.text_input("Second party", d_b, key=f"pb-{key}")
    preamble = st.text_area("Preamble", d_pre, height=90, key=f"pre-{key}")

    st.subheader("Clauses in this contract", anchor=False)
    # Every original clause stays listed (so a removed one can be ticked back), then the additions.
    by_id = {w.id: w for w in working}
    added_ws = [w for w in working if w.provenance == "added"]
    rows = []
    for c in clauses:
        w = by_id.get(c.id)
        status = w.provenance if w else ("removed" if c.id in state.removed else "removed with parent")
        rows.append({"include": c.id not in state.removed, "status": status, "section": c.path_str,
                     "heading": c.heading or "", "type": type_label(c.clause_type.value),
                     "text": short(w.text if w else c.text, 160), "id": c.id})
    rows += [{"include": True, "status": "added", "section": w.path_str, "heading": w.heading or "",
              "type": type_label(w.clause_type.value), "text": short(w.text, 160), "id": w.id} for w in added_ws]
    st.data_editor(
        pd.DataFrame(rows), key=f"tbl-{key}", hide_index=True, width="stretch", height=320,
        disabled=["status", "section", "heading", "type", "text", "id"],
        on_change=sync_table_edits,
        args=(key, [r["id"] for r in rows], {w.id: w.added_index for w in added_ws}),
        column_config={"include": st.column_config.CheckboxColumn(width="small"),
                       "status": st.column_config.TextColumn(width="small"),
                       "section": st.column_config.TextColumn(width="small"),
                       "text": st.column_config.TextColumn(width="large")})
    st.caption("Unticking a section also removes its sub-clauses; unticking an added clause removes it.")

    with st.expander("Edit a clause's wording"):
        target = st.selectbox("Clause", [w.source for w in working if w.source], key=f"sel-{key}",
                              format_func=lambda c: f"§ {section_ref(c.section_path)} · {(c.heading or short(c.text, 50))}")
        new_text = st.text_area("Text", state.text.get(target.id, target.text), height=160,
                                key=f"txt-{key}-{target.id}")
        b1, b2 = st.columns(2)
        if b1.button("Save wording", key=f"save-{key}"):
            state.text[target.id] = new_text
            st.rerun()
        if b2.button("Revert to original", key=f"rev-{key}", disabled=target.id not in state.text):
            state.text.pop(target.id, None)
            st.rerun()

    PLACES = {"End of contract": "end", "Sub-clause of…": "under", "Directly after…": "after"}
    anchors = {w.id: w for w in working if w.source is not None}   # original / edited clauses

    def placement(prefix: str, heading: str, source: str) -> tuple[str, str | None]:
        """Where the new clause goes, plus a preview of the number it will get. The preview runs
        the same working_contract() the app uses, so it can't disagree with what is added."""
        pos = PLACES[st.segmented_control("Place it", list(PLACES), default="End of contract",
                                          required=True, key=f"{prefix}-pos")]
        anchor = None
        if pos != "end":
            anchor = st.selectbox(
                "Sub-clause of" if pos == "under" else "Insert directly after", list(anchors),
                key=f"{prefix}-anchor",
                format_func=lambda i: f"§ {section_ref(anchors[i].section_path)} · "
                                      f"{anchors[i].heading or short(anchors[i].text, 60)}")
        trial = Edits(removed=set(state.removed), text=dict(state.text),
                      added=[*state.added, Added(heading or "New clause", "", source, pos, anchor)])
        new = next(w for w in working_contract(clauses, trial) if w.added_index == len(state.added))
        where = "at the end" if pos == "end" else (
            f"as a sub-clause of § {section_ref(anchors[anchor].section_path)}" if pos == "under"
            else f"directly after § {section_ref(anchors[anchor].section_path)}")
        st.caption(f"Will be § {section_ref(new.section_path)}, {where}. Existing clauses keep their numbers.")
        return pos, anchor

    st.subheader("Suggested clauses", anchor=False)
    sugg = suggest(working, flags)   # same working contract and flags as every other view
    if not sugg:
        st.caption("No suggestions: no remedy-mapped risk flag fired and every template type is present.")
    for x in sugg:
        t = x.template
        badge = (":orange-badge[:material/flag: risk flag]" if x.evidence == "risk flag"
                 else ":gray-badge[:material/help: type not found]")
        st.markdown(f"{badge} &nbsp;**{md(t.heading)}**")
        st.caption(md(x.reason))
        with st.expander("Review and add"):
            txt = st.text_area("Clause text (fill the [●] blanks)", t.text, height=150, key=f"sg-{key}-{t.key}")
            pos, anchor = placement(f"pl-{key}-{t.key}", t.heading, t.key)
            if st.button(f"Add “{t.heading}”", key=f"add-{key}-{t.key}"):
                state.added.append(Added(t.heading, txt, t.key, pos, anchor))
                st.rerun()
    with st.expander("Add a custom clause"):
        h = st.text_input("Heading", key=f"ch-{key}")
        txt = st.text_area("Text", key=f"ct-{key}", height=120)
        pos, anchor = placement(f"pl-{key}-custom", h.strip(), "custom")
        if st.button("Add clause", key=f"cadd-{key}", disabled=not (h.strip() and txt.strip())):
            state.added.append(Added(h.strip(), txt.strip(), "custom", pos, anchor))
            st.rerun()

    if state.added:
        st.subheader("Added clauses", anchor=False)
        placed = {w.added_index: w for w in working if w.provenance == "added"}
        hidden = set(hidden_additions(working, state))
        for i, a in enumerate(list(state.added)):
            a1, a2 = st.columns([6, 1], vertical_alignment="center")
            if i in hidden:
                where = ":orange[not in the contract: the clause it belongs under is removed]"
            else:
                where = f":gray[§ {md(section_ref(placed[i].section_path))}]"
            a1.markdown(f"**{md(a.heading)}** {where} :gray[({a.source})] — {md(short(a.text, 120))}")
            if a2.button("Remove", key=f"rm-{key}-{i}"):
                state.added.pop(i)
                st.rerun()

    st.subheader("Export", anchor=False)
    body_blocks, exhibit_blocks = to_blocks(working)
    pdf_out = render_pdf(title, preamble, party_a, party_b, body_blocks, exhibit_blocks)
    n_edited = sum(w.provenance == "edited" for w in working)
    st.caption(f"{n_removed} clause(s) removed (incl. sub-clauses) · {n_edited} edited · "
               f"{n_added} added · {len(pdf_out) // 1024} KB")
    st.download_button("Download contract PDF", pdf_out, type="primary", key=f"dl-{key}",
                       icon=":material/download:",
                       file_name=f"{Path(name).stem}_edited.pdf", mime="application/pdf")

# ---------------------------------------------------------------- evaluation
with tab_eval:
    try:
        R = json.loads((RESULTS / "retrieval_eval.json").read_text())
        st.caption(f"Measured on {R['dataset']}: {R['test_queries']} test queries over "
                   f"{R['test_contracts']} contracts. Contracts are split by hash into train/test; "
                   "the reranker and rule revisions saw only train. All numbers below are TEST.")
        K = json.loads((RESULTS / "risk_eval.json").read_text())
        ov = R["overall_test"]
        e = st.columns(4)
        e[0].metric("Hit@5 (reranker)", f'{ov["Hybrid + learned reranker"]["Hit@5"]:.1%}',
                    f'{ov["Hybrid + learned reranker"]["Hit@5"] - ov["BM25"]["Hit@5"]:+.1%} vs BM25', border=True, height="stretch")
        e[1].metric("MRR (reranker)", f'{ov["Hybrid + learned reranker"]["MRR"]:.3f}',
                    f'{ov["Hybrid + learned reranker"]["MRR"] - ov["BM25"]["MRR"]:+.3f} vs BM25', border=True, height="stretch")
        micro = K["test"].get("micro") or K["test"].get("micro_avg") or {}
        f1 = micro.get("f1") or micro.get("F1")
        e[2].metric("Risk detection F1", f"{f1:.3f}" if f1 else "see json", border=True, height="stretch")
        ca = K["test"].get("citation_accuracy_weighted")
        e[3].metric("Citation accuracy", f"{ca:.1%}" if isinstance(ca, (int, float)) else "see json", border=True, height="stretch")
        st.dataframe(pd.DataFrame(ov).T[["Hit@1", "Hit@5", "MRR", "nDCG@10"]].round(3),
                     width="stretch")
        sig = R.get("significance")
        if sig:
            st.caption(f"Paired bootstrap ({sig['bootstrap_resamples']} resamples): reranker − BM25 MRR "
                       f"= {sig['mrr_gain_reranker_vs_bm25']:+.3f}, 95% CI "
                       f"[{sig['ci95'][0]:.3f}, {sig['ci95'][1]:.3f}] — excludes 0. Resamples queries, not "
                       "contracts, so the interval is somewhat narrow.")
    except Exception as ex:
        st.warning(f"Evaluation results not found or unreadable: {ex}")

    st.subheader("Answer quality (RAG)", anchor=False)
    rag_path = RESULTS / "rag_eval.json"
    if not rag_path.exists():
        st.caption("Not measured yet: run `scripts/eval_rag.py`.")
    else:
        G = json.loads(rag_path.read_text())
        A, U = G["summary"]["answerable"], G["summary"]["unanswerable"]
        pct = lambda x: "—" if x is None else f"{x:.0%}"  # noqa: E731
        st.caption(f"{A['n'] + U['n']} CUAD questions on test-split contracts ({A['n']} the experts "
                   f"marked present, {U['n']} marked absent) · {G['pipeline']} · model {G['model']} "
                   f"({G['fallbacks']}) · {G['date']}. Scored against CUAD's labels by code; no model grades "
                   "another model.")
        r = st.columns(4)
        ci = lambda c: f"95% CI {c[0]:.0%}–{c[1]:.0%}" if c else None  # noqa: E731
        r[0].metric("Correct & cites a gold clause", pct(A["correct_and_cites_gold"]), border=True, height="stretch",
                    delta=ci(A.get("correct_and_cites_gold_ci95")), delta_color="off", delta_arrow="off",
                    help="Answered, and at least one cited clause is one CUAD's experts highlighted.")
        r[1].metric("Citation precision vs gold", pct(A["citation_precision_vs_gold"]), border=True, height="stretch",
                    help="Share of all cited clauses that are expert-highlighted clauses.")
        r[2].metric("Correct abstention", pct(U["correct_abstention"]), border=True, height="stretch",
                    delta=ci(U.get("correct_abstention_ci95")), delta_color="off", delta_arrow="off",
                    help="On questions whose answer is absent from the contract, says 'not found'.")
        r[3].metric("Gold clause retrieved (top-k)", pct(A["retrieval_hit_at_k"]), border=True, height="stretch",
                    help="Retrieval ceiling: generation can only cite what retrieval found.")
        st.caption(f"Abstained although the gold clause was retrieved: {pct(A['abstained_although_gold_retrieved'])} "
                   f"(a generation miss) · abstained because retrieval missed it: "
                   f"{pct(A['abstained_because_retrieval_missed'])} (a retrieval miss) · errors: {G['summary']['errors']}. "
                   "The citation check proves each sentence cites a clause the model was shown; it does not prove "
                   "the clause fully supports the sentence (entailment is not measured). Small sample: "
                   f"n = {A['n'] + U['n']}.")
