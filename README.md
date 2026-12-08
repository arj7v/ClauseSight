# ClauseSight

**Contract analysis where every answer and every risk flag cites the exact clause it came from, and
quality is measured against expert labels rather than judged by how fluent the answers sound.**

ClauseSight parses a contract PDF into a tree of clauses, retrieves clauses with hybrid search and a
learned reranker, flags risks with deterministic rules, and answers questions through a single
tool-using agent whose citations are constrained to retrieved clauses and checked by code. It is
evaluated end to end on [CUAD](https://www.atticusprojectai.org/cuad), 510 commercial contracts
annotated by legal experts.

![Architecture](docs/architecture.png)

## Design principle

The language model never sees the whole contract. It works only over clauses that deterministic
tools retrieved, its citations are restricted at decoding time to those clauses, and code validates
every citation. Retrieval, risk decisions and validation are deterministic; the model interprets.

| Layer | What it does |
|---|---|
| 1. Ingestion | PDF → cleaned text → clause tree (stable ids, headings, pages, character offsets) → clause types from heading rules |
| 2–3. Retrieval | Each clause indexed with its ancestor headings; BM25 + dense embeddings fused by reciprocal rank fusion; a learned reranker that also uses the clause type |
| 4. Assistant | One agent, at most four tool rounds; tools: search, read a clause, risk flags, list clauses by type; answers as JSON with enum-constrained clause citations |
| 5. Risk flags | 16 regex detectors → 10 flags, each citing the clause that triggered it; absence findings (e.g. no liability cap) cite the rule result |
| 6. Evaluation | CUAD expert spans aligned to parsed clauses; retrieval, detection, citation and answer metrics on held-out contracts |

## Results

All numbers are on the **test split**: contracts are assigned by a hash of their id, and the
reranker and rule revisions only ever saw training contracts. Everything below is produced by the
scripts in `scripts/` and stored in `results/`.

**Ingestion** (510 CUAD PDFs): 0 crashes, 47,058 clauses, median
0.82 s per contract on a laptop CPU. Heading rules classify 40.8% of clauses; on the
52.8% of expert-labelled clauses they classify, the type agrees with CUAD 54.0% of the time.

**Retrieval** (2,046 queries over 217 contracts):

| Method | Hit@1 | Hit@5 | MRR | nDCG@10 |
|---|---|---|---|---|
| BM25 | 0.490 | 0.759 | 0.611 | 0.605 |
| Dense (WordLlama) | 0.344 | 0.583 | 0.460 | 0.455 |
| Hybrid RRF | 0.419 | 0.695 | 0.548 | 0.546 |
| BM25 + type filter | 0.528 | 0.784 | 0.642 | 0.636 |
| Hybrid RRF + type filter | 0.477 | 0.739 | 0.597 | 0.592 |
| Hybrid + learned reranker | 0.552 | 0.812 | 0.664 | 0.653 |

The learned reranker beats BM25 by 0.053 MRR (95% paired-bootstrap interval
0.045–0.062). Its largest weight is the clause-type match from Layer 1. Naive fusion is
worse than BM25 alone, because the static embedding model is weak.

**Risk detection** (226 contracts): micro precision / recall / F1 0.737 / 0.716 /
0.726, macro-F1 0.675; the first cited clause is expert-highlighted 74.7% of the time.

**Grounded answers** (30 CUAD questions; qwen3.5:9b run locally, pinned weights, temperature 0):

| Measure | Result |
|---|---|
| Answerable questions answered with a citation to an expert-highlighted clause | 16/20 = 80% (95% CI 58–92%) |
| Questions about absent provisions correctly answered "not found" | 8/10 = 80% (95% CI 49–94%) |
| Answers citing a clause the model was not shown | 0% |

### Limitations

- The citation check proves that every sentence cites a clause the model was shown, not that the
  clause fully supports the sentence; entailment is not measured.
- The answer evaluation is small (30 questions), so its intervals are wide, and it covers the
  single-step pipeline, not the multi-step agent.
- The bootstrap interval resamples queries rather than contracts, so it is somewhat narrow.
- 30 contracts produce no clauses (not yet diagnosed). No cross-encoder reranker was evaluated.
- Not built yet: a corpus of standard clauses for comparison, an LLM classification tier, an API.

## Run the demo

Requires Python 3.13.

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e ".[dev,demo]"
cp .env.example .env                 # optional: add a Gemini API key
.venv/bin/streamlit run app.py
```

Three example contracts are included in `examples/`. Answers can come from the Gemini API (set
`GEMINI_API_KEY` in `.env`; the free tier allows 20 requests a day per model) or from a local
model through [Ollama](https://ollama.com) with no quota:

```bash
ollama pull qwen3.5:9b
```

The demo has tabs for the assistant, clause search, risk flags, the clause structure, a clause
editor that exports a contract PDF, and the evaluation results.

## Reproduce the results

Download CUAD v1 ([Zenodo, doi:10.5281/zenodo.4595826](https://doi.org/10.5281/zenodo.4595826)) and
unpack it so that `data/raw/CUAD_v1/full_contract_pdf/` and `data/raw/CUAD_v1/CUAD_v1.json` exist. Then:

```bash
.venv/bin/python scripts/ingest_corpus.py data/raw/CUAD_v1/full_contract_pdf data/clausesight.db
.venv/bin/python scripts/eval_layer1.py    data/clausesight.db data/raw/CUAD_v1/CUAD_v1.json
.venv/bin/python scripts/eval_retrieval.py data/clausesight.db data/raw/CUAD_v1/CUAD_v1.json
.venv/bin/python scripts/eval_risk.py      data/clausesight.db data/raw/CUAD_v1/CUAD_v1.json
.venv/bin/python scripts/eval_rag.py       data/clausesight.db data/raw/CUAD_v1/CUAD_v1.json   # needs Ollama
.venv/bin/pytest -q
```

## Repository layout

```
src/clausesight/
  models/        Clause and Document models; structure-derived clause ids
  ingestion/     PDF cleaning, clause splitting, heading-rule classification
  storage/       SQLite schema and a parameterized clause query tool
  retrieval/     BM25, dense scoring, rank fusion, learned reranker
  risk/          Risk detectors and flags
  evaluation/    CUAD gold alignment and retrieval metrics
  drafting/      Working contract, clause templates, contract PDF export
  search.py      Per-contract search used by the app and the agent
  answer.py      Grounded answers: constrained citations and validation
  assistant.py   The agent and its tools
scripts/         Corpus ingestion and the four evaluations
results/         Evaluation outputs (the source of every number above)
app.py           Streamlit demo
reports/public/  Project report and presentation
```

## Data

CUAD is © The Atticus Project, released under CC BY 4.0 (Hendrycks et al., "CUAD: An
Expert-Annotated NLP Dataset for Legal Contract Review", NeurIPS Datasets and Benchmarks, 2021).
The contracts are public SEC filings. ClauseSight is a research prototype for contract review
support and does not provide legal advice.
