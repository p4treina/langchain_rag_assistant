# PLAN.md — step-by-step implementation

Execute in order. Each step has an acceptance check; do not move on until it passes. 

## Phase 0 — Setup
1. `uv init`, add deps: `langchain-core chromadb sentence-transformers bm25s openai pydantic datasets pandas python-dotenv tqdm pytest`. Create the layout from CLAUDE.md, `.gitignore` (data/, .env), `.env.example` (`GEN_BASE_URL`, `GEN_API_KEY`, `GEN_MODEL`, `JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL`), `Taskfile.yml` with stub tasks.
   - Check: `uv sync` works; `task --list` shows tasks.

## Phase 1 — Data
2. Load both datasets: 

- Corpus (knowledge source): *data/train-00000-of-00001.parquet*
Documentation and source code from GitHub repositories, split into small chunks,
each with a document ID. This is the only material the assistant may search. Format: parquet.
Columns: _id (string), text (string), metadata (dict)
- Queries (evaluation data): *data/test-00000-of-00001.parquet*
Real LangChain questions from Stack Overflow, each with a reference answer,
nuggets (key facts a good answer should contain), and relevance judgments that link
each question to the relevant corpus chunks. Format: parquet
Columns: query_id (string), query_title (string), query_text (string), nuggets (list(dict)), answer_id (string), answer_text (string), metadata (dict)

Print schema, row counts, chunk length distribution (chars/tokens), sample rows, qrels structure. Write findings to `docs/data_notes.md`.

3. `data.py`: corpus -> `list[Document]` with `doc_id` and any source/path metadata in `metadata`.
First check the length of the biggest chunks to decide if it fits the embedding model. If it does not then chunk the texts, it is important to keep the metadata conisstent across chunks.
   - Check: a test asserts unique chunk IDs and non-empty text.

## Phase 2 — Indexing
4. `embeddings.py`: sentence-transformers `bge-small-en-v1.5`, batch encode, normalise, cache to `data/embeddings.npy` + id order file. Run it in the background right away via `task index`.
   - Check: re-running loads from cache in seconds.
5. `vectordb.py`: Chroma persistent collection (cosine). `load(docs, embeddings)` in batches, `retrieve(query_embedding, k)`, `remove(ids)`. Idempotent load (skip if count matches).
   - Check: test loads 100 docs, retrieves, removes one, confirms it is gone.
6. `lexical.py`: bm25s index written over the sub-chunks from `data.py` (not the raw parquet texts), keyed by the same `chunk_id` as Chroma; use the code-aware tokenizer (split camelCase/snake_case, keep identifiers, lowercase). Persist the index.
   - Check: a query with an exact identifier (e.g. a class name) returns chunks containing it.

## Phase 3 — Retrieval
7. `retrieval.py`: dense top-N + bm25 top-N -> RRF (`rrf_fuse`, already written and tested, fused on `chunk_id`) -> `rerank.py` cross-encoder over top ~30 -> top-n (5-8). Return docs with dense/bm25/fused/rerank scores. Expose flags to switch stages off (needed for ablations).
   - Check: runs on 5 random queries from the Queries dataset, results look sensible, latency per query logged. Run in `notebooks/retrieval_exploration.ipynb`.

## Phase 4 — Generation + CLI
8. `llm.py`: OpenAI-compatible client (`base_url` per role) with a rate limiter, exponential backoff on 429/5xx, timeout, and a disk cache keyed by (model, messages). Logs tokens and latency.
Using gemini-flash-latest as it has a free tier. Env variable GEMINI_API_KEY in .env file
   - 2026-12-14: switched the default to `gemini-flash-lite-latest` because `gemini-flash-latest` returned 503 "high demand" for 30+ min (`gemini-3.5-flash` timed out; `gemini-2.5-flash` is closed to new users). Override with `GEN_MODEL` in `.env`.
   - Smoke test BEFORE building more: make ~10 real calls to the generator and the judge with a typical prompt size (5-8 code chunks). Record the real requests/min, tokens/min and daily caps you hit, and compute how long the full dev eval will take. Adjust dev/test subset sizes to fit. Get this done early, since free-tier limits are the main schedule risk. Run in `notebooks/llm_smoke_test.ipynb`.
9. `prompts.py` + `generate.py`: system prompt (answer only from the provided chunks, cite `[doc_id]`, say when insufficient, concise technical answer with code when useful); user prompt with the question and chunks labelled by doc ID only (no chunk numbers: with `[1]`-style labels the model cited numbers instead of doc_ids). The model returns one JSON object with `answer`, `cited_ids`, `sufficient`; parse tolerantly, validate with pydantic, retry once on failure. Validate cited IDs against the retrieved set.
10. Abstention gate: reranker-score threshold from config (placeholder now; calibrate in Phase 6).
11. `cli.py` + `main.py`: loop `ask > `, prints answer, cited IDs with snippet, and a one-line note when abstaining. Commands: `/sources`, `/quit`.
   - Check: `task chat` works end to end on a fresh shell; an off-topic question abstains; a LangChain question returns cited answer with valid IDs. Steps 9-10 are inspected in `notebooks/generation_exploration.ipynb`.

## Phase 5 — Evaluate Retrieval
12. `eval/split.py`: seeded dev/test split; save ID lists; record sizes. Use a 70/30 split.
13. `eval/retrieval_eval.py`: recall@5/10/50, nDCG@10, MRR from qrels. Run the four ablations on dev. Save `results/retrieval_dev.json`.
   - Check: hybrid + rerank vs dense-only table exists; sanity check one query by hand against its qrels. Run in `notebooks/retrieval_eval.ipynb`.

## Phase 6 - Retrieval improvements
14. Add an LLM Query-Cleaning Step (pre-retrieval):
   - Pass the raw user question (including stack traces, logs, and code snippets, without the `1000`-char retrieval truncation) to the LLM with low temperature (`0.0–0.2`) and structured JSON output.
   - Instruct the model to extract:
     - `intent`: 1-sentence summary of what the user is trying to achieve or debug in LangChain.
     - `key_terms`: list of exact API symbols, class/function/method names, module paths, config keys, and exact exception types/error messages (preserving exact casing and `snake_case`/`camelCase`).
     - `rewritten_query`: concise, self-contained search query (15–40 words) combining the core intent and key terms while stripping noisy stack frames, raw dumps, and boilerplate.
   - Add deterministic fallback handling: if the LLM call fails or returns invalid JSON, try again up to n (n determined in config) times and only then fallback to the original query.

15. Route Queries Separately to Dense vs. BM25:
   - Dense retrieval (`dense_top_n=100`):Embed and search using `rewritten_query` (plus `key_terms` if within token budget) so `BAAI/bge-small-en-v1.5` (512-token limit) is not diluted by long logs/code.
   - BM25 retrieval (`bm25_top_n=100`):Search using the full raw query (or full raw query boosted/appended with extracted `key_terms`) so exact identifier and error-string matches are preserved.
   - Combine dense and BM25 rankings using existing RRF (`rrf_k=60`).
16. Set rerank to false
17. Run the eval again (`uv run python -m eval.retrieval_eval --split dev --tag v2` -> `results/retrieval_dev_v2.json`; v1 = baseline without cleaning). Compared in `notebooks/retrieval_eval.ipynb`.

## Phase 7 - Evaluate answer quality
18. `eval/answer_eval.py`: generate answers for dev queries (query text only as input), judge answer quality via LLM-as-a judge, use the same LLM used to generate answers. Compare the answer_text column in the dev dataset with the generated answer and use the text property in the nuggest colum to assess completness (JSON output, one call per query). Save per-query outputs and scores.
- Use the following criteria:
For EACH nugget, choose exactly one verdict:

"covered": the candidate states this fact or gives an equivalent instruction, specific enough to act on.
"partial": the candidate touches the point but is vague, incomplete, or only implies it.
"missing": the candidate does not address it.
"contradicted": the candidate asserts something that directly conflicts with the nugget. Mentioning the topic is NOT enough for "covered".

Then give an overall score from 1 to 5:

5: all essential points covered, no contradictions; a user could solve the problem with this answer.
4: correct, with minor omissions or vagueness.
3: partly correct; some essential points covered, others missing or vague.
2: mostly missing or wrong, with some relevant content.
1: wrong, contradicts the reference, off-topic, or no real attempt.

19. `eval/citation_eval.py`: code checks (cited ⊆ retrieved, cited ∩ qrels)
20. `eval/abstention_eval.py`: write `eval/unanswerable.jsonl` (~15 questions: other libraries, non-technical, LangChain features that don't exist). Report refusal rate vs false refusals on dev.
   - Check: `task eval-retrieval` and `task eval-answers` run from a clean checkout and write to `results/`.

## Phase 8 — Error analysis and Finetuning
21. Use the eval results and the cached llm calls to run error analysis:
   - Select 10 query-answer pair for scores 1-2 (10 pairs each)
   - Use the query_id to get the query_text and title from the Queries 
   - Add retrieved docs id as well as nuggets (text and relevant docs ids)
   - Assess main failure cause: retrieval quality, lost of context due to clean query, inference model 
22. Freeze config. Run the held-out TEST split once. Save `results/*_test.json`. Clean up

## Phase 9 — Report (reserve ≥2-3 h; do not skip)
23. `eval/report.py` builds `results/report.md` tables. README sections: setup/run, approach and key decisions (why local embeddings, Chroma, hybrid, removing rerank, structured output, abstention design), results with measured numbers, 2-3 good and 2-3 poor example answers with failure analysis, latency/cost per query, limitations (free-tier rate limits and model drift, noisy small-model judge with hand-checked agreement on ~10 samples, CPU speed, qrels incomplete, chunk truncation, abstention threshold fragility), lessons learned. Pin and report exact model IDs and run date.
24. Commit `results/llm_cache/` from the final runs so the reported numbers reproduce without keys. Fresh-clone test: clone, `task setup`, `task chat`, `task eval-retrieval`, and an eval rerun served from cache. Fix anything that breaks.

## Cut list if time runs short (in this order)
1. Claim-level citation judge -> keep only the code-based citation checks.
2. Reranker ablation detail -> keep hybrid vs hybrid + rerank only.
3. Test split size -> evaluate a smaller documented subset.
Never cut: abstention, citation validation, held-out evaluation, README results.
