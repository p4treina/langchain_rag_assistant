# LangChain RAG assistant

Answers technical LangChain questions from a fixed corpus (`freshstack/corpus-oct-2024`, `langchain`),
cites supporting chunks by doc ID, abstains when the corpus does not support an answer, and ships with a
reproducible evaluation on `freshstack/queries-oct-2024`.

> **Draft (2026-12-14).** Retrieval results are final for dev. Answer, citation and abstention results,
> the test run and the examples are pending (marked _TODO_).

## Setup and run

Requires [uv](https://docs.astral.sh/uv/) and [Task](https://taskfile.dev/).

```bash
task setup    # uv sync, create .env from .env.example, download corpus + queries parquet to data/
task index    # embed the corpus (CPU, cached + resumable) and build Chroma + BM25 indexes
task chat     # interactive CLI: ask a question; /sources, /quit
```

Fill in `.env` (see [.env.example](.env.example)): `GEN_*` for the generator (default Google AI Studio,
OpenAI-compatible endpoint), `JUDGE_*` for the optional separate judge. Ollama works by changing only
the env vars.

## Reproducing the evaluation

```bash
task eval-retrieval   # dev split; ablations -> results/retrieval_dev.json
task eval-answers     # answers + judge, citation checks, abstention -> results/{answers,citations,abstention}_dev.json
task check            # ruff + unit tests
```

All LLM calls go through a disk cache keyed by (model, messages, temperature)
([llm.py:98](src/rag/llm.py#L98)). The cache of the final runs is committed in
[results/llm_cache/](results/llm_cache/), so reruns reproduce the numbers without API keys or quota.

## Approach and key decisions

Pipeline: question → LLM query cleaning → dense + BM25 → RRF → top-10 chunks → generator (JSON) →
citation validation.

| Decision | Why | Code |
| --- | --- | --- |
| **Split long chunks** into 384-token windows (64 overlap), `chunk_id = <doc_id>#<n>` | 70.5% of corpus chunks exceed bge's 512-token limit; truncation would hide most of the corpus. 49,505 docs → 220,381 sub-chunks. Metrics and citations stay at `doc_id` level. | [data.py:179](src/rag/data.py#L179), [docs/data_notes.md](docs/data_notes.md) |
| **Local embeddings** `BAAI/bge-small-en-v1.5`, cached to disk | Free, no server, CPU-feasible for 220k chunks; resumable shards. | [embeddings.py:44](src/rag/embeddings.py#L44) |
| **Chroma** (persistent, precomputed embeddings) | Local, no service to run; idempotent load. | [vectordb.py:32](src/rag/vectordb.py#L32) |
| **BM25** (bm25s) with a code-aware tokenizer | Stack Overflow questions are full of identifiers and error strings that dense models blur; the tokenizer splits camelCase/snake_case and keeps the full identifier. | [lexical.py:26](src/rag/lexical.py#L26) |
| **Hybrid via RRF** (k=60) | Rank-based, no score calibration between dense and BM25. Best ablation in both runs. | [retrieval.py:15](src/rag/retrieval.py#L15) |
| **Reranker removed** (`USE_RERANK = False`) | `bge-reranker-base` lowered nDCG@10 on dev in both runs (0.174 → 0.138, 0.217 → 0.187) and adds ~2.2 s/query on CPU. | [config.py:47](src/rag/config.py#L47) |
| **LLM query cleaning**, separate queries per retriever | Stack Overflow question bodies are long (median 1.2k chars) with stack traces. The LLM extracts `intent`, `key_terms`, `rewritten_query`. Dense gets the short rewritten query + key terms (fits 512 tokens); BM25 gets the full question + key terms (keeps exact matches). Retries, then falls back to the raw query so a run never crashes. | [query_clean.py:79](src/rag/query_clean.py#L79) |
| **Structured output** `{answer, cited_ids, sufficient}` as plain JSON | Provider structured-output features differ across free tiers; tolerant parse + pydantic + one repair retry works everywhere. | [generate.py:68](src/rag/generate.py#L68), [llm.py:177](src/rag/llm.py#L177) |
| **Chunks labelled by doc_id only** | With `[1]`-style labels the model cited numbers instead of IDs. | [prompts.py:30](src/rag/prompts.py#L30) |
| **Citation validation in code** | Cited IDs not in the retrieved set are dropped and counted. | [generate.py:50](src/rag/generate.py#L50) |
| **Abstention, two layers**: score gate + `sufficient=false` in the prompt | Gate saves a generator call on clearly off-topic questions; prompt layer catches the rest. With the reranker off the gate has no score and never fires (see Limitations). | [generate.py:59](src/rag/generate.py#L59) |
| **Free-tier LLMs** via one OpenAI-compatible client, rate limiter, backoff, cache | No paid APIs; swap providers via env vars only. | [llm.py](src/rag/llm.py) |

## Evaluation setup

- 203 queries (real Stack Overflow questions with reference answers), split once with seed 42 into **dev 142 / test 61** ([split.py](eval/split.py)). Tuning on dev only; test is run once at the end.
- Retrieval: recall@5/10/50, nDCG@10, MRR against qrels (union of the nuggets' relevant doc IDs) ([retrieval_eval.py](eval/retrieval_eval.py)).
- Answers: an LLM judge grades each nugget (covered / partial / missing / contradicted) and gives a 1-5 score, using the reference answer; one call per query ([answer_eval.py](eval/answer_eval.py)). Coverage = (covered + 0.5·partial) / nuggets.
- Citations: code checks only — cited ⊆ retrieved, cited ∩ qrels ([citation_eval.py](eval/citation_eval.py)).
- Abstention: 15 handmade unanswerable questions (other libraries, non-technical, nonexistent LangChain features; [unanswerable.jsonl](eval/unanswerable.jsonl)) vs false refusals on dev ([abstention_eval.py](eval/abstention_eval.py)).

## Results

Models: generator, query cleaner and judge = `gemini-flash-lite-latest` (Google AI Studio; the API reports
only the alias). Run date 2026-12-14.

### Retrieval (dev, 142 queries)

v1 = raw query (title + body truncated to 1,000 chars); v2 = LLM query cleaning.

| Run | Config | R@5 | R@10 | R@50 | nDCG@10 | MRR | s/query |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | dense | .094 | .143 | .306 | .162 | .317 | 0.09 |
| v1 | BM25 | .088 | .131 | .267 | .151 | .308 | 0.05 |
| v1 | hybrid | .108 | .156 | .341 | .174 | .324 | 0.15 |
| v1 | hybrid + rerank | .065 | .123 | .341 | .138 | .279 | 2.38 |
| v2 | dense | .113 | .165 | .335 | .177 | .338 | 0.11 |
| v2 | BM25 | .105 | .156 | .303 | .180 | .346 | 0.05 |
| **v2** | **hybrid (final)** | **.132** | **.182** | **.389** | **.217** | **.398** | 0.09 |
| v2 | hybrid + rerank | .113 | .176 | .389 | .187 | .335 | 2.27 |

Query cleaning improves every configuration (hybrid nDCG@10 +25%, MRR +23%). Absolute recall is low:
queries have a median of 10 relevant docs among 49.5k, and the qrels are incomplete (pooled), so
unjudged relevant docs count as misses. Source: [retrieval_dev_v1.json](results/retrieval_dev_v1.json),
[retrieval_dev_v2.json](results/retrieval_dev_v2.json), [notebooks/retrieval_eval.ipynb](notebooks/retrieval_eval.ipynb).

### Answer quality, citations, abstention (dev)

_TODO: run interrupted by the free-tier daily quota at query 103/142; finish from cache, then fill in
mean score, score distribution, coverage, verdict shares, cited-in-retrieved, cited-in-qrels,
refusal rate on unanswerable vs false-refusal rate on dev._

### Test (held-out, run once)

Run once on 2026-12-15 with the config frozen after dev (commit `072868f`): query cleaning on, hybrid
(dense + BM25, RRF), no rerank, top_n = 10 chunks; generator and judge `gemini-flash-lite-latest`.
61 test queries, no tuning after this run.

| Metric | Dev (142) | Test (61) |
|---|---|---|
| Retrieval, hybrid: recall@10 / nDCG@10 / MRR | .182 / .217 / .398 | .157 / .211 / .437 |
| Hybrid + rerank nDCG@10 (ablation) | .187 | .185 |
| Answer score mean (1-5) | 1.92 | 2.16 |
| Nugget coverage (partial = 0.5) | .226 | .294 |
| Refused on real queries (`sufficient=false`) | 56.3% | 52.5% |
| Refused on unanswerable set (15) | 93.3% | 93.3% |
| Cited IDs in retrieved set | 99.2% | 98.5% |
| Cited IDs in qrels | 44.6% | 42.4% |
| Format errors | 0 | 0 |

Test is in line with dev, so the dev choices did not overfit; the slightly higher test scores are
within the noise of 61 queries. Commands: `uv run python -m eval.retrieval_eval --split test`, then
`eval.answer_eval`, `eval.citation_eval`, `eval.abstention_eval` with `--split test`. Sources:
`results/*_test.json`.

### Latency and cost per query

Free tier, so cost is 0 €; the constraint is quota and wall-clock time.

| Stage | Measured |
| --- | --- |
| Query cleaning (LLM) | ~836 prompt tokens, 3.9 s mean |
| Retrieval (hybrid, CPU) | 0.09 s |
| Generation (10 chunks) | ~5.6k tokens, ~18 s incl. rate-limit waits (3-query smoke test; _TODO: full dev_) |
| Full answer eval | ~15 s/query → ~35 min for dev at a 6.5 s min interval between calls |

## Examples

_TODO: 2-3 good and 2-3 poor answers with failure analysis._

## Limitations

- **Free-tier quota** is the main practical constraint: the dev answer eval hit HTTP 429 after ~240
  calls in a day. The cache makes runs resumable. `*-latest` aliases drift; the API does not report the
  resolved version.
- **Judge = generator model** (PLAN step 18), so self-preference bias is likely; a small model is a noisy
  judge. _TODO: hand-check ~10 judgments and report agreement._ Switching to a different-family judge
  is one config change (`ANSWER_JUDGE_ROLE`, [config.py:73](src/rag/config.py#L73)).
- **Abstention gate inactive**: it uses the reranker score, and reranking is off. Only the prompt layer
  (`sufficient=false`) refuses. _TODO (Phase 8): calibrate or replace the gate signal on dev._
- **Qrels are incomplete**: retrieval metrics and cited-in-qrels are lower bounds.
- **CPU only**: embedding the corpus takes long (cached, resumable); the reranker costs ~2.2 s/query.
- **Generator input truncation**: Stack Overflow question bodies above 4,000 chars are cut for the generator
  (`GEN_QUESTION_MAX_CHARS`); the query cleaner sees the full text.

## Lessons learned

- Measure before adding stages: the reranker looked like an obvious win and made rankings worse on this data.
- Fixing the query helped more than adding stages: noisy Stack Overflow questions dilute a 512-token embedder,
  and splitting dense vs lexical queries helped both retrievers.
- With free-tier LLMs, a disk cache and resumable runs are required, not optional.
- _TODO: add after answer eval._
