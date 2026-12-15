# LangChain RAG assistant
 
Answers technical LangChain questions from a fixed corpus (`freshstack/corpus-oct-2024`, `langchain`),
cites supporting chunks by doc ID, abstains when the corpus does not support an answer, and ships with a
reproducible evaluation on `freshstack/queries-oct-2024`.
 
Slides: [docs/presentation.md](docs/presentation.md) ([Marp](https://marp.app/); render with
`npx @marp-team/marp-cli docs/presentation.md` or the Marp VS Code extension).
 
**Terminology.** A *doc* is a corpus entry with a `doc_id`, as shipped in the dataset. A *chunk* is one of
the 384-token windows we split long docs into (`chunk_id = <doc_id>#<n>`). Retrieval works on chunks;
metrics and citations are reported at `doc_id` level.
 
## Summary of results
 
- **Final config:** LLM query cleaning → dense (bge-small) + BM25 → RRF → top-10 chunks → generator with
  citations. No reranker.
- **Retrieval (test, 61 queries):** nDCG@10 .211, MRR .437, R@10 .157. Close to dev (nDCG@10 .217), so no
  sign of overfitting to dev.
- **Answers (test):** mean score 2.16 / 5 overall, 3.41 / 5 when the model actually answers (n=29).
  The overall mean is low mainly because the model refuses 52.5% of questions.
- **Abstention:** 14 of 15 unanswerable questions refused (93%), at the price of over-refusal on real questions.
- **Citations:** 98.5% of cited IDs are in the retrieved set. Whether a cited chunk really *supports* the
  claim is not yet judged (see Limitations and Next steps).
- **Main weakness:** over-refusal. It is the next thing to investigate.
 
## How this was built
 
I built this with an AI coding agent (Claude Code). I defined the approach, the architecture and the
evaluation plan, and directed the agent step by step; the agent did most of the implementation and the
scaffolding of the analysis. The disk cache and resumable runs were a suggestion from the agent that I
kept, and a lesson for me (see Lessons learned). The judge spot-check below was also done by the agent,
not by a human. I keep a plan and decision log in the repo, because with an agent in the loop the reasoning
behind each choice needs to be written down.
 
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
task report           # results/*.json -> results/report.md (no LLM calls)
task check            # ruff + unit tests
```
 
Test split (run once, with the frozen config): `uv run python -m eval.retrieval_eval --split test`, then
`eval.answer_eval`, `eval.citation_eval` and `eval.abstention_eval` with `--split test`.
 
All LLM calls go through a disk cache keyed by (model, messages, temperature)
([llm.py:98](src/rag/llm.py#L98)). The cache of the final dev and test runs is committed in
[results/llm_cache/](results/llm_cache/) (pruned to the calls those runs make), so reruns reproduce the
numbers without quota. The client still checks its config at startup, so set `GEMINI_API_KEY` to any
non-empty value when you have no key; a cache miss then fails loudly instead of calling the API.
One dev question (78549270) pastes a real-looking OpenAI key; it is replaced with `sk-REDACTED` in the
stored `request` field of the affected cache entries. Lookup uses the file name (hash of the live
prompt), so replay is unaffected.
 
## Approach and key decisions
 
Pipeline: question → LLM query cleaning → dense + BM25 → RRF → top-10 chunks → generator (JSON) →
citation validation.
 
| Decision | Why | Code |
| --- | --- | --- |
| **Split long docs** into 384-token chunks (64 overlap), `chunk_id = <doc_id>#<n>` | 70.5% of corpus docs exceed bge's 512-token limit; truncation would hide most of the corpus. 49,505 docs → 220,381 chunks. Metrics and citations stay at `doc_id` level. | [data.py:179](src/rag/data.py#L179), [docs/data_notes.md](docs/data_notes.md) |
| **Local embeddings** `BAAI/bge-small-en-v1.5`, cached to disk | Free, no server, CPU-feasible for 220k chunks; resumable shards. | [embeddings.py:44](src/rag/embeddings.py#L44) |
| **Chroma** (persistent, precomputed embeddings) | Local, no service to run; idempotent load. | [vectordb.py:32](src/rag/vectordb.py#L32) |
| **BM25** (bm25s) with a code-aware tokenizer | Stack Overflow questions are full of identifiers and error strings that dense models blur; the tokenizer splits camelCase/snake_case and keeps the full identifier. | [lexical.py:26](src/rag/lexical.py#L26) |
| **Hybrid via RRF** (k=60) | Rank-based, no score calibration between dense and BM25. Best ablation on dev in both runs, and best on nDCG@10 and MRR on test. | [retrieval.py:15](src/rag/retrieval.py#L15) |
| **Reranker removed** (`USE_RERANK = False`) | `bge-reranker-base` lowered nDCG@10 on dev in both runs (0.174 → 0.138, 0.217 → 0.187) and adds ~2.2 s/query on CPU. The cause was not investigated; I suspect this specific model rather than reranking in general (see Next steps). | [config.py:48](src/rag/config.py#L48) |
| **LLM query cleaning**, separate queries per retriever | Stack Overflow question bodies are long (median 1.2k chars) with stack traces. The LLM extracts `intent`, `key_terms`, `rewritten_query`. Dense gets the short rewritten query + key terms (fits 512 tokens); BM25 gets the full question + key terms (keeps exact matches). Retries, then falls back to the raw query so a run never crashes. | [query_clean.py:79](src/rag/query_clean.py#L79) |
| **Structured output** `{answer, cited_ids, sufficient}` as plain JSON | Provider structured-output features differ across free tiers; tolerant parse + pydantic + one repair retry works everywhere. | [generate.py:68](src/rag/generate.py#L68), [llm.py:177](src/rag/llm.py#L177) |
| **Chunks labelled by doc_id only** | With `[1]`-style labels the model cited numbers instead of IDs. | [prompts.py:30](src/rag/prompts.py#L30) |
| **Citation validation in code** | Cited IDs not in the retrieved set are dropped and counted. | [generate.py:50](src/rag/generate.py#L50) |
| **Abstention, two layers**: score gate + `sufficient=false` in the prompt | Gate saves a generator call on clearly off-topic questions; prompt layer catches the rest. With the reranker off the gate has no score and never fires (see Limitations). | [generate.py:59](src/rag/generate.py#L59) |
| **Free-tier LLMs** via one OpenAI-compatible client, rate limiter, backoff, cache | No paid APIs; swap providers via env vars only. | [llm.py](src/rag/llm.py) |
| **Same model for generator, query cleaner and judge** | Simplicity of setup and configuration. For production with more resources, the judge should be a different model (see Limitations). | [config.py:76](src/rag/config.py#L76) |
 
## Evaluation setup
 
- 203 queries (real Stack Overflow questions with reference answers), split once with seed 42 into **dev 142 / test 61** ([split.py](eval/split.py)). Tuning on dev only; test is run once at the end.
- Retrieval: recall@5/10/50, nDCG@10, MRR against qrels (union of the nuggets' relevant doc IDs) ([retrieval_eval.py](eval/retrieval_eval.py)).
- Answers: an LLM judge grades each nugget (covered / partial / missing / contradicted) and gives a 1-5 score, using the reference answer; one call per query ([answer_eval.py](eval/answer_eval.py)). Coverage = (covered + 0.5·partial) / nuggets.
- Citations: code checks only — cited ⊆ retrieved, cited ∩ qrels ([citation_eval.py](eval/citation_eval.py)).
- Abstention: 15 handmade unanswerable questions (other libraries, non-technical, nonexistent LangChain features; [unanswerable.jsonl](eval/unanswerable.jsonl)) vs false refusals on dev ([abstention_eval.py](eval/abstention_eval.py)).
 
**Metrics in short.** *Recall@k*: share of the relevant docs found in the top k. *MRR*: mean of 1/rank of the
first relevant doc. *nDCG@10*: rewards relevant docs ranked high, normalised against the ideal ordering.
*Nugget coverage*: share of the reference answer's key facts present in the answer. *Qrels*: the relevance
judgments linking each query to corpus docs.
 
## Results
 
Models: generator, query cleaner and judge = `gemini-flash-lite-latest` (Google AI Studio; the API reports
only the alias, not the resolved version); embedder `BAAI/bge-small-en-v1.5`; reranker (ablation only)
`BAAI/bge-reranker-base`. Run dates: dev retrieval 2026-12-14, dev answers 2026-12-14/15 (resumed the
next day after the daily quota ran out; calls already made were served from the cache), test 2026-12-15.
 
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
 
Query cleaning improves every configuration (hybrid nDCG@10 +25%, MRR +23%). Hybrid is the best
configuration on every retrieval metric (tied with rerank on R@50), which is why it is the final choice.
Absolute recall is low: queries have a median of 10 relevant docs among 49.5k. MRR is much higher than recall: the
system usually finds one relevant doc early, but not all the docs needed to cover every nugget. Source:
[retrieval_dev_v1.json](results/retrieval_dev_v1.json),
[retrieval_dev_v2.json](results/retrieval_dev_v2.json), [notebooks/retrieval_eval.ipynb](notebooks/retrieval_eval.ipynb).
 
### Answer quality, citations, abstention
 
Final config on both splits: query cleaning on, hybrid (dense + BM25, RRF), no rerank, top_n = 10
chunks. Full tables: [results/report.md](results/report.md) (built by `task report`).
 
| Metric | Dev (142) | Test (61) |
|---|---|---|
| Answer score mean (1-5) | 1.92 | 2.16 |
| … when the model answered (`sufficient=true`) | 3.05 (n=62) | 3.41 (n=29) |
| … when the model refused | 1.04 (n=80) | 1.03 (n=32) |
| Score distribution 1/2/3/4/5 | 91 / 11 / 14 / 13 / 13 | 33 / 10 / 4 / 3 / 11 |
| Nugget coverage (partial = 0.5) | .226 | .294 |
| Nugget verdicts covered / partial / missing / contradicted | 18.7 / 4.8 / 74.9 / 1.6% | 25.9 / 4.9 / 68.3 / 1.0% |
| Cited IDs in retrieved set | 99.2% | 98.5% |
| Cited IDs in qrels | 44.6% | 42.4% |
| Answers citing a qrels doc / answers with a qrels doc in the prompt | 47 / 92 | 23 / 45 |
| Refused on real queries (`sufficient=false`) | 56.3% | 52.5% |
| Refused on unanswerable set (15) | 93.3% | 93.3% |
| Score gate fired | 0 | 0 |
| Format errors / judge errors | 0 / 0 | 0 / 0 |
 
**Reading the numbers.** The mean score is low mostly because the model refuses a lot, and the judge
scores every refusal as 1 (it compares with the reference answer and does not see the context). When
the model does answer, the mean score is about 3 to 3.4 out of 5. The dev error analysis
([notebooks/error_analysis.ipynb](notebooks/error_analysis.ipynb)) puts each query in one of these groups:
 
| Dev bucket (142 queries) | Share | Meaning |
|---|---|---|
| ok (score ≥ 3) | 28% | |
| retrieval miss | 33% | no qrels doc reached the prompt; refusing is the intended behaviour |
| over-refusal | 29% | a qrels doc was in the prompt, the model still set `sufficient=false` |
| wrong answer | 10% | a qrels doc was in the prompt, the model answered, score ≤ 2 |
 
Over-refusal is the largest bucket that better prompting could plausibly fix. I have not yet investigated
why it happens (the examples below suggest the prompt is too literal, but that is a hypothesis). Relaxing
the generator prompt is the first item in Next steps. It is a trade-off: a prompt that answers from partial
evidence will probably also refuse fewer of the unanswerable questions, so both numbers have to be
re-measured together. I did not try this before the test run, so the numbers above are the frozen dev config.
 
**Citations.** Almost every cited ID was in the retrieved set. Each split had one answer with an
invalid ID, which was dropped in code. Fewer than half of the citations point to a qrels doc. I did not run a
claim-level judge of citation support (cut for time; first item for the judge in Next steps). The
hand-checked examples below show that citations mostly point at the chunk that holds the cited code or class.
 
**Abstention.** All refusals come from the prompt layer (`sufficient=false`). The rerank-score gate
never fires, because reranking is off. 14 of 15 unanswerable questions were refused. The one miss is
"causes of the fall of the Western Roman Empire": the corpus contains an OpenAI-cookbook notebook with
Wikipedia text about Rome, so the answer is grounded, just out of scope.
 
**Judge spot-check.** We compared 10 judged test answers (seeded sample, `random.Random(7)`)
with the reference answers and nuggets. Claude Code (an LLM coding assistant) did this check, not a
human, so treat it as a second opinion only. It agreed with the exact 1-5 score on 8/10 answers, within
±1 on 9/10, and on 30/36 nugget verdicts (83%). Every disagreement is the judge being more lenient: it
gave "covered" where "partial" fits better. The largest disagreement (76920387) is a Python question
answered with a TypeScript example, which the judge scored 5. Refusals (4/10) are easy to agree on.
 
### Test (held-out, run once)
 
Run once on 2026-12-15, with the config frozen after dev (commit `072868f`). No tuning after this run.
The answer, citation and abstention metrics for test are in the table above.
 
| Retrieval, 61 test queries | R@10 | nDCG@10 | MRR |
|---|---|---|---|
| dense | .102 | .152 | .382 |
| BM25 | .163 | .187 | .330 |
| **hybrid (final)** | .157 | **.211** | **.437** |
| hybrid + rerank | .136 | .185 | .407 |
 
Hybrid was chosen on dev, where it is best on every metric, and the config was kept frozen. On test it is
best on nDCG@10 and MRR; BM25 is slightly higher on R@10 (.163 vs .157), a gap that is within the noise of
61 queries. Test results are close to dev (hybrid nDCG@10 .211 vs .217), so the dev choices did not
overfit. The slightly higher test answer scores are also within the noise of 61 queries. The reranker hurt
again on test. Sources: `results/*_test.json`.
 
### Latency and cost per query
 
Free tier, so the cost is €0. The real limits are quota and wall-clock time. These are means from
`results/answers_*.json`. LLM seconds exclude rate-limiter waits.
 
| Stage | Dev | Test |
| --- | --- | --- |
| Query cleaning (LLM) | ~836 prompt tokens, 3.9 s | ~652 prompt tokens, 1.2 s |
| Retrieval (hybrid, CPU; cleaning served from cache) | 0.22 s | 0.45 s |
| Generator tokens (cleaning + answer, 10 chunks) | 5,666 | 5,285 |
| Generator LLM time (cleaning + answer) | 6.3 s | 2.5 s |
| Judge tokens | ~1,470 | ~1,400 |
| Full answer eval wall time | ~15 s/query (6.5 s minimum interval between calls) | same |
 
An interactive question costs one cleaning call and one generation call, about 3-7 s in total on the
measured runs. Most of that time is spent at the provider, not in local retrieval.
 
## Examples
 
All examples are from the held-out test split ([results/answers_test.json](results/answers_test.json)).
Doc IDs are shortened.
 
**Good: 76292501, "Query existing Pinecone index without re-loading the context data" (score 5).**
> To load an existing Pinecone vectorstore from an index name without re-creating vectors, you can use
> the `from_existing_index` class method [`…/vectorstores/pinecone.py_9660_17675`]. Example:
> `PineconeVectorStore.from_existing_index(PINECONE_INDEX_NAME, OpenAIEmbeddings())`
> [`templates/rag-pinecone-rerank/…/chain.py_0_2356`]
 
This is the same fix as the reference answer (`Pinecone.from_existing_index(index_name, embeddings)`).
Both citations hold the method, and one of them is in the qrels.
 
**Good: 78270250, "ModuleNotFoundError: No module named 'llama_index.embeddings.langchain'" (score 5).**
The answer is `pip install llama-index-embeddings-langchain`, citing two llama_index docs. Both cited
docs are in the qrels. The corpus has exact package names, so BM25 finds them.
 
**Poor (over-refusal): 75927945, "What does `pip install unstructured[local-inference]` do?" (score 1).**
> Based on the provided context, there is no mention of `pip install unstructured[local-inference]` …
> The available context mentions … `pip install "unstructured[docx]"`, … `"unstructured[all-docs]"` …
 
Two qrels docs were retrieved and cited, and together they explain that the extras install
per-document-type dependencies. The model still set `sufficient=false` because the exact extra name
was missing. This is the main failure mode, and the likely cause is a prompt that makes the model too
literal (not yet confirmed).
 
**Poor (corpus newer than the question): 78472764, "Langchain workaround for with_structured_output
using ChatBedrock" (score 1, "contradicted").**
> Based on the provided documentation, `ChatBedrock` actually supports `with_structured_output` and tool
> calling [`langchain/src/theme/FeatureTables.js_1048_9875`].
 
The question is from early 2024. The corpus is an October 2024 snapshot, where the feature exists,
so the answer is grounded and probably true today. The reference workaround (the `instructor` package)
is not in the corpus. The cited ID was also not one of the retrieved doc IDs, so citation validation
dropped it and the answer has no valid citation left.
 
**Poor (wrong language): 76920387, "ConversationChain with context in langchain" (judge score 5).**
The question and reference are Python. The answer gives a correct TypeScript example from
`langchainjs/examples/…/memory.ts`, and the judge still gave it full marks. Neither the generator nor the
judge checks the language, and the corpus mixes langchain and langchainjs. This also shows that the judge
is lenient.
 
## Limitations
 
- **Free-tier quota** is the main practical constraint. The dev answer eval hit HTTP 429 after ~240
  calls in one day and was resumed the next day, with completed calls served from the cache. `*-latest`
  aliases drift, and the API does not report the resolved version, so a rerun with live calls may give
  different numbers.
- **Noisy judge, same model as the generator**, so self-preference bias is likely. I used one model for
  simplicity of setup and configuration; with more resources a judge from a different model family is the
  better design, and it takes one config change (`ANSWER_JUDGE_ROLE`, [config.py:76](src/rag/config.py#L76)).
  The spot-check above found the judge too lenient on partial answers and blind to Python vs TypeScript.
  It also scores grounded refusals as 1, which mixes retrieval quality, abstention and answer quality in
  one number. The spot-check was done by an LLM assistant, not a human.
- **Over-refusal**: of the dev queries that had a qrels doc in the prompt, the model refused about 45%
  (roughly 41 of 92). The cause is not yet investigated.
- **Citation support is not judged**: citation quality uses code checks only (cited is in retrieved,
  cited is in qrels). Neither shows that a cited chunk actually supports the claim it is attached to. The
  brief asks for this, and it is the main gap in the evaluation.
- **Reranker not explored**: only one cross-encoder (`bge-reranker-base`) was tested, and it hurt. This
  does not show that reranking cannot help on this data.
- **Abstention gate inactive**: it uses the reranker score, and reranking is off. It was never
  calibrated, so only the prompt layer (`sufficient=false`) refuses. The threshold (0.5) would need
  calibrating on dev before turning reranking on, and it would be fragile across reranker models.
- **Corpus vs question dates**: the questions are from 2023-24, the corpus is an October 2024 snapshot,
  and the corpus mixes langchain, langchainjs, llama_index and others. Some reference fixes (version
  pins, external packages) cannot be found in the corpus.
- **CPU only**: embedding the corpus takes long (cached, resumable); the reranker costs ~2.2 s/query.
- **Truncation**: docs are split into 384-token chunks, so a long function can be cut between two
  windows. Stack Overflow question bodies above 4,000 chars are cut for the generator
  (`GEN_QUESTION_MAX_CHARS`); the query cleaner sees the full text.
- **Small test set**: 61 queries, so small differences between configurations are within noise.
 
## Lessons learned
 
- **There is no single recipe.** What helps on one dataset (a reranker, a chunk size, a prompt) can hurt on
  another, so each stage has to be measured on your own data. Here, a cross-encoder reranker looked like an
  obvious win and made rankings worse. That does not mean reranking is bad in general, only that it must be
  tested.
- **Code and technical text behave differently from plain prose.** Identifiers, stack traces and long
  bodies break generic tokenizers and embedders. This is why the code-aware BM25 tokenizer, query
  cleaning and chunk splitting mattered, and why the language of the answer (Python vs TypeScript) has to
  be accounted for.
- Fixing the query helped more than adding stages: noisy Stack Overflow questions dilute a 512-token embedder,
  and splitting dense vs lexical queries helped both retrievers.
- With free-tier LLMs, a disk cache and resumable runs are required, not optional. This one came from the
  coding agent, not from my initial design.
- One mean score hides the story. Splitting it into answered vs refused and labelling each failure
  (retrieval miss, over-refusal, wrong answer) showed that refusals, not wrong answers, cause most low
  scores.
- Abstention is a trade-off between refusing unanswerable questions and false refusals on real ones.
  The strict prompt gets 93% on the unanswerable set but over-refuses on real questions.
- Read the judge's output. Reading 10 judgments found lenient scores, including full marks for an
  answer in the wrong language, which the aggregate numbers did not show.
- **AI coding agents are great for starting fast and accelerating, but they are only as good as the
  instructions they get.** Those instructions depend on your knowledge and judgement, so critical thinking
  stays essential.
- **Documentation and decision logs matter more when AI agents are involved.** The reasoning behind each
  choice has to be written down, otherwise it is lost or cannot be checked.
 
## Next steps
 
1. **Investigate the high refusal rate**: inspect over-refusal cases to find out whether the cause is the
   prompt, the `sufficient` rule, or the chunks shown to the model.
2. **Relax the generator prompt** to answer from partial evidence, then re-measure refusal on real queries
   and on the unanswerable set together.
3. **Try different chunking methods** (for example structure-aware splitting for code) and compare on dev.
4. **Try an LLM as reranker**, since the cross-encoder tested here did not help.
5. **Use a different model as judge** to reduce self-preference bias.
6. **Add a judge-based citation check**: does each cited chunk support the claim it is attached to?
 