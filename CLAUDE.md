# CLAUDE.md — Technical Knowledge Assistant (KPN take-home)

## Goal
A RAG assistant that answers technical LangChain questions from a fixed corpus, **cites supporting chunks by document ID**, **abstains** when the corpus does not support an answer, has an **interactive CLI**, and ships with a **reproducible evaluation** (retrieval, answer quality, citation support). It is a prototype: a working, reproducible, honestly evaluated solution beats a complex one. Do not add features that are not in this file or PLAN.md.

Work through `PLAN.md` one step at a time. Finish a step's acceptance check before starting the next.

## Data (two separate datasets, never mix them)
- **Corpus** (the ONLY knowledge source): HF `freshstack/corpus-oct-2024`, subset `langchain`. Chunks of docs/source code with a doc ID.
- Corpus chunks longer than the embedder limit are split into sub-chunks (`data.py`, see `docs/data_notes.md`). Each sub-chunk has a unique `chunk_id` = `<doc_id>#<n>` and keeps its parent's metadata, including `doc_id`. Indexes (Chroma, BM25) are keyed by `chunk_id`; citations, qrels and retrieval metrics work at the `doc_id` level.
- **Queries** (evaluation ONLY): HF `freshstack/queries-oct-2024`, subset `langchain`. Questions + reference answers + nuggets + relevance judgments (qrels).
- Do not assume field names. Inspect the real schema first (PLAN step 1) and record it in `docs/data_notes.md`.
- HARD RULE: the assistant code (`src/rag/`) must never import or read the queries dataset, reference answers, nuggets or qrels. Those are only used under `eval/` and `notebooks/`. No live web search.

## Stack (already decided, do not change)
- Python, managed with **uv** (`uv add`, `uv run`, `uv sync`). No pip, no requirements.txt.
- **Taskfile** (`Taskfile.yml`) for common commands: `task setup`, `task index`, `task chat`, `task eval-retrieval`, `task eval-answers`, `task report`.
- **LangChain `Document`** objects as the chunk representation (only `langchain-core`; do not build chains/agents with LangChain).
- **ChromaDB** (persistent, local) as vector store. We pass precomputed embeddings; never use Chroma's default embedding function.
- **bm25s** for lexical search, fused with dense results via **Reciprocal Rank Fusion** (RRF). BM25 (`lexical.py`) is written over the same sub-chunks as Chroma. RRF (`retrieval.rrf_fuse`, k = `config.RRF_K` = 60) is written from scratch and fuses at the `chunk_id` level.
- **Cross-encoder reranker** (local, CPU).
- **Embeddings**: local `BAAI/bge-small-en-v1.5` via sentence-transformers (no GPU, no server). Cache embeddings to disk.
- **Reranker**: `BAAI/bge-reranker-base` (configurable; keep MiniLM cross-encoder as a fallback if too slow on CPU).
- **LLMs are free-tier only.** Do NOT use the Anthropic API or `ANTHROPIC_API_KEY` anywhere in the app or evals (Claude credits are reserved for Claude Code itself).
- **Generator and judge** are called through one OpenAI-compatible client (`openai` SDK with a configurable `base_url`). Each role has its own env vars: `GEN_BASE_URL`, `GEN_API_KEY`, `GEN_MODEL` and `JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL`.
  - Default generator: Google AI Studio (Gemini, Flash-class model) via its OpenAI-compatible endpoint.
  - Default judge: a free-tier model from a DIFFERENT family than the generator (e.g. Mistral free tier), to reduce self-preference bias.
  - Local fallback: Ollama (OpenAI-compatible endpoint, CPU only, slow) selectable by changing the env vars only.
  - Model IDs and free-tier limits change often: never hard-code them; pin the exact model IDs and run date in the README results.
- Do not rely on provider-specific structured-output features (they vary across free providers).
- Model IDs, thresholds, k values live in `src/rag/config.py` / `.env`, never hard-coded elsewhere.

## Layout
```
src/rag/
  config.py       # env + constants (models, k values, thresholds)
  data.py         # corpus -> sub-chunk Documents (chunk_id; parent doc_id/repo/path/url in metadata)
  embeddings.py   # local embedder + on-disk cache; query prefix handling for bge
  vectordb.py     # Chroma wrapper keyed by chunk_id: load(docs), retrieve(query_embedding, k), remove(ids)
  lexical.py      # bm25s index over the sub-chunks (keyed by chunk_id) + code-aware tokenizer
                  # (split camelCase/snake_case, keep identifiers)
  query_clean.py  # LLM query cleaning -> separate dense / BM25 queries, raw-query fallback
  retrieval.py    # hybrid: dense + bm25 -> RRF -> (optional) rerank -> top-n chunks (may share a doc_id)
  rerank.py       # cross-encoder wrapper
  llm.py          # OpenAI-compatible client: per-role config, rate limiter (min interval between calls),
                  # retry with exponential backoff on 429/5xx, timeout, disk cache keyed by (model, messages)
  prompts.py      # system + user prompt composers
  generate.py     # retrieve -> prompt -> structured answer {answer, cited_ids, sufficient}
  cli.py          # interactive chat loop
  main.py         # entry: build/load index, start CLI
eval/
  split.py            # seeded dev/test split of queries, saved to eval/splits/*.json
  retrieval_eval.py   # recall@k, nDCG@10, MRR from qrels; ablations
  answer_eval.py      # LLM-judge nugget coverage (+ optional correctness vs reference)
  citation_eval.py    # code checks + LLM-judge citation support
  abstention_eval.py  # handmade unanswerable set + false-refusal rate
  report.py           # aggregates results/*.json into results/report.md
tests/                # a few fast unit tests only (RRF, tokenizer, citation validation)
notebooks/            # step-by-step inspection of PLAN checks (may read queries/qrels, like eval/)
data/                 # gitignored (embeddings, indexes, HF cache)
results/              # committed: metrics, per-query outputs, report.md, final llm_cache/
```

## Behaviour requirements
- **Answers** are grounded only in retrieved chunks passed in the prompt. Retrieved chunks are shown to the model with their doc ID.
- **Output contract**: the model returns ONE JSON object with `answer` (text with inline `[doc_id]` markers), `cited_ids` (list), `sufficient` (bool). Parse tolerantly (strip code fences), validate with pydantic, and on failure retry once with a repair instruction; if it still fails, count it as a format error in the eval.
- **Citation validation in code**: every `cited_id` must be in the retrieved set; invalid IDs are dropped and counted as a citation error. Show cited chunk IDs (and a short snippet) in the CLI.
- **Abstention**: two layers. (1) If the top reranker score is below a threshold chosen on the DEV split, return "not enough information in the knowledge base" without calling the generator. (2) The prompt tells the model to set `sufficient=false` and say so instead of guessing.
- Search queries (PLAN Phase 6): `query_clean.py` sends the full raw question to the generator LLM, which returns JSON `{intent, key_terms, rewritten_query}`. Dense retrieval uses `rewritten_query` + key terms within the embedder token budget; BM25 uses the full raw question + key terms. If cleaning fails (API error or invalid JSON) it retries up to n times (invalid JSON with a repair message, since an identical request would hit the cache), then falls back to the raw query (title + truncated body for dense, full question for BM25) and records `source="fallback"`; this is the one deliberate exception to "don't swallow LLM errors". Reranking is off by default (`config.USE_RERANK`), as it lowered nDCG@10 on dev.

## Evaluation rules
- Split queries once with a fixed seed. Tune ONLY on dev. Run the held-out test split once at the end; do not tune after seeing it. Document the split sizes.
- Retrieval metrics use the qrels. Map retrieved sub-chunks to their `doc_id` (keep the first, best-ranked occurrence) before scoring. Report ablations: dense only, BM25 only, hybrid, hybrid + rerank.
- Answer quality: LLM judge scores each provided nugget as covered / partial / not covered in the answer; report nugget coverage. One judge call per query (all nuggets in one prompt, JSON output).
- Citation quality: (a) % cited IDs that were retrieved, (b) % cited IDs present in qrels, (c) judge: does each cited chunk support the claim it is attached to.
- Abstention: ~15 handmade out-of-scope/unanswerable questions in `eval/unanswerable.jsonl`; report refusal rate there vs false-refusal rate on real queries.
- All LLM calls go through `llm.py` with the disk cache so reruns are free and reproducible. Log tokens and latency per query for the cost/speed section.
- Report honestly, including poor results and judge limitations (free models are noisy judges; spot-check ~10 judgments by hand and report agreement). Report free-tier rate limits as a practical constraint (eval wall-clock time).
- Commit the LLM response cache of the FINAL dev and test runs (`results/llm_cache/`, if size is reasonable) so reviewers can reproduce the reported numbers without API keys.

## Coding conventions
- Small functions, type hints on all signatures, no classes where a function will do. No premature abstraction.
- Docstrings: every public function, class and module gets a Google-style docstring: a one-line summary, then Args:, Returns:, Raises: only where they add information. Do not restate the type hints. Comments explain why, not what.
- Tests (tests/, pytest, run with uv run pytest): unit tests for pure logic only (RRF fusion, tokenizer, citation validation, JSON parsing/repair, abstention gate, metric functions such as recall@k/nDCG/MRR on tiny hand-made examples). Tests must be fast, offline and deterministic: never call a real LLM, download models, or read the full corpus; use small fixtures and mock llm.py. Do not write tests for trivial wrappers.
- Lint/format: uv run ruff check --fix and uv run ruff format must pass before every commit. Add a task check that runs ruff and pytest.
- Logging: use the logging module, not print, except for CLI user output and eval result tables.
- Errors: fail loudly on config problems (missing API key, missing index); do not swallow exceptions around LLM calls except in llm.py's retry logic.
Workflow: before writing code for a step, state in 3-5 lines what you will change; after it, run task check and the step's acceptance check from PLAN.md, then commit with a clear message. Do not refactor code from earlier steps unless the current step requires it.
- Scope: do not add dependencies, modules, CLI flags or abstractions not listed in this file or PLAN.md without asking first.
- Secrets only via .env (provider API keys); provide .env.example; never commit keys or data/.
- Pin dependencies through uv.lock. task setup must work on a fresh clone.
- Prefer clear, boring code over clever code. Ask before adding a new dependency.
README must contain: setup, run, eval reproduction, approach and key decisions, results, examples (good and poor), limitations, lessons learned.
