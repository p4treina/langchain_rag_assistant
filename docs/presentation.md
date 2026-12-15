---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section { font-size: 24px; }
  table { font-size: 19px; }
  pre, code { font-size: 17px; }
  h1 { color: #1f3864; }
  h2 { color: #1f3864; }
---

<!-- _paginate: false -->

# Technical Knowledge Assistant

A RAG assistant for LangChain questions, with citations, abstention and a reproducible evaluation

AI Engineer take-home · December 2026

---

## The assignment

Build a **RAG assistant** that answers technical LangChain questions.

- **Corpus** (the only knowledge source): `freshstack/corpus-oct-2024`, subset `langchain`.
  Docs and source code chunks, each with a document ID.
- **Queries** (evaluation only): `freshstack/queries-oct-2024`, subset `langchain`.
  Stack Overflow questions with reference answers, nuggets and qrels.

**It must:** load and search the corpus · answer from retrieved chunks and **cite doc IDs** ·
**say when the corpus is not enough** · offer an **interactive CLI** · **evaluate** retrieval,
answer quality and citation support, on a dev/test split.

**Assessed on:** working and reproducible · useful answers with correct citations ·
meaningful, honest evaluation · clear decisions and limitations.
*"A more complex architecture does not earn extra credit by itself."*

---

## Constraints that shaped the design

- **No API credits**, so only free tiers: Gemini Flash-Lite (Google AI Studio) through one
  OpenAI-compatible client. Ollama works by changing env vars only.
- **CPU only**, so a small local embedder (`bge-small-en-v1.5`), and every expensive step is cached.
- **Corpus**: 49,505 chunks, 70% longer than the embedder's 512-token limit
  → split into **220,381 sub-chunks** (`<doc_id>#<n>`). Metrics and citations stay at `doc_id` level.
- **Queries**: 203 real Stack Overflow questions, long and noisy (median body 1.2k chars, stack traces).
  Split once (seed 42) into **dev 142 / test 61**.
- **Hard rule**: the app (`src/rag/`) never reads the queries, references, nuggets or qrels.

---

## Architecture: components

| Component | Choice | Why |
|---|---|---|
| Chunks | LangChain `Document` (core only) | Standard container; no chains or agents |
| Dense index | `bge-small-en-v1.5` + **Chroma** (persistent) | Free, local, cached embeddings |
| Lexical index | **bm25s** + code-aware tokenizer | Identifiers and error strings |
| Fusion | **RRF** (k = 60), written from scratch | No score calibration needed |
| Reranker | `bge-reranker-base` | **Off**: it lowered nDCG on dev |
| Query cleaning | LLM → `{intent, key_terms, rewritten_query}` | Noisy questions |
| LLM client | `openai` SDK, rate limiter, backoff, **disk cache** | Free tiers, reproducibility |
| Generator | JSON `{answer, cited_ids, sufficient}` | Works on any provider |
| CLI | `task chat` | Shows cited IDs and snippets |

---

## Architecture: flow

```
 question
    │
    ▼
 LLM query cleaning ──(fails)──► raw-query fallback
    │  dense query: rewritten + key terms (≤ 480 tokens)
    │  BM25 query:  full question + key terms
    ▼
 ┌─ dense (Chroma, top 100) ─┐
 │                           ├─► RRF fusion ─► top 10 chunks (one per doc_id)
 └─ BM25  (bm25s, top 100) ──┘                     │
                                                    ▼
                         [score gate: only with rerank on]
                                                    │
                                                    ▼
                  generator: chunks labelled by doc_id → JSON
                                                    │
                                                    ▼
          parse (strip fences) → pydantic → 1 repair retry → citation validation
                                                    │
                                                    ▼
                    answer with [doc_id] markers  /  "not enough information"
```

---

## Evaluation design

- **Split**: dev 142 / test 61, fixed seed. Tune on dev only; run test **once** with a frozen config.
- **Retrieval**: recall@5/10/50, nDCG@10, MRR against qrels at `doc_id` level. Four ablations:
  dense, BM25, hybrid, hybrid + rerank.
- **Answers**: an LLM judge grades each nugget (covered / partial / missing / contradicted) and gives
  a 1-5 score, using the reference answer. One call per query.
- **Citations**: code checks (cited ⊆ retrieved, cited ∩ qrels).
- **Abstention**: 15 handmade unanswerable questions (other libraries, non-technical, nonexistent
  features) vs the false-refusal rate on real questions.
- **Reproducible**: every LLM call is cached on disk, and the cache is committed, so reruns are free.

---

## Results: retrieval

| Config (nDCG@10 / MRR) | Dev v1 raw query | Dev v2 query cleaning | **Test** |
|---|---|---|---|
| dense | .162 / .317 | .177 / .338 | .152 / .382 |
| BM25 | .151 / .308 | .180 / .346 | .187 / .330 |
| **hybrid (final)** | .174 / .324 | **.217 / .398** | **.211 / .437** |
| hybrid + rerank | .138 / .279 | .187 / .335 | .185 / .407 |

- Hybrid is the best configuration in every run. **Query cleaning: +25% nDCG@10** on dev.
- The **reranker hurt** in all three runs and costs about 2.2 s/query on CPU, so it is off.
- Absolute recall is low: a query has a median of 10 relevant docs among 49.5k, and the qrels are
  incomplete, so these numbers are lower bounds.

---

## Results: answers, citations, abstention

| Metric | Dev (142) | Test (61) |
|---|---|---|
| Answer score mean (1-5) | 1.92 | 2.16 |
| … when the model answered | **3.05** (n=62) | **3.41** (n=29) |
| … when the model refused | 1.04 (n=80) | 1.03 (n=32) |
| Nugget coverage (partial = 0.5) | .226 | .294 |
| Cited IDs in retrieved set | 99.2% | 98.5% |
| Cited IDs in qrels (lower bound) | 44.6% | 42.4% |
| Refused: real questions / unanswerable set | 56% / **93%** | 52% / **93%** |
| Format errors | 0 | 0 |

The low mean comes from refusals: the judge scores every refusal as 1.
Test is close to dev, so there is no sign of overfitting.

---

## Where it fails (dev error analysis)

| Bucket | Share | |
|---|---|---|
| ok (score ≥ 3) | 28% | |
| **retrieval miss** | 33% | no qrels doc reached the prompt; refusing is correct here |
| **over-refusal** | 29% | a relevant doc was in the prompt, the model still refused |
| wrong answer | 10% | adjacent question, other library, or a fix that is not in the corpus |

Examples:
- ✅ *"Query existing Pinecone index"*: `from_existing_index`, citing a qrels doc. Score 5.
- ❌ *"What does `unstructured[local-inference]` do?"*: the right docs were cited and the model still refused.
- ❌ *"ChatBedrock with_structured_output workaround"*: the 2024 corpus says the feature now exists,
  so the answer is grounded but contradicts the reference.

---

## Limitations

- **Free-tier quota**: the dev eval hit HTTP 429 after ~240 calls a day. `*-latest` aliases drift,
  and the API does not report the resolved version.
- **Judge = generator model** (Flash-Lite): self-preference bias, lenient on partial answers, blind to
  Python vs TypeScript. A 10-sample check agreed on 8/10 scores and 83% of nugget verdicts.
- **Over-refusal**: 46% refusals even when a relevant doc is in the prompt.
- **Abstention gate inactive**: it needs reranker scores, and reranking is off. Only the prompt layer refuses.
- **Qrels incomplete**: retrieval metrics and cited-in-qrels are lower bounds.
- **Corpus vs question dates**: Oct 2024 snapshot vs 2023-24 questions, mixed ecosystems
  (langchain, langchainjs, llama_index).
- **CPU only**: slow initial embedding (cached); reranker about 2.2 s/query.
- **No claim-level citation judge**: citation checks are done in code only.

---

## Possible improvements

1. **Relax the refusal rule** in the prompt: answer with what the chunks support, name what is
   missing, and refuse only when nothing is relevant. Re-check the unanswerable set afterwards.
2. **Use a judge from a different model family** (e.g. Mistral; this is one config change), have a
   human label ~30 judgments, and report agreement (kappa).
3. **Add a claim-level citation-support judge**: does each cited chunk support its sentence?
4. **Calibrate an abstention signal without the reranker** (e.g. RRF or dense top score) on dev.
5. **Retrieval**: language/repo awareness (Python vs JS), a larger embedder or code-tuned model on GPU,
   chunking at function boundaries, and score the answer separately from refusals.
6. **Pin model versions** where providers allow it, and log the resolved version.

---

<!-- _paginate: false -->

# Thank you

`task setup` · `task index` · `task chat` · `task eval-retrieval` · `task eval-answers` · `task report`

The README has the full results, examples and decisions.
