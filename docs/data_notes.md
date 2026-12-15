# Data notes

Inspected on 2026-12-14. Both datasets are single parquet files; there is no separate qrels file.
Local copies (gitignored, fetched by `task setup` if missing):
- Corpus: `data/train-00000-of-00001.parquet` (= HF `freshstack/corpus-oct-2024`, `langchain/`)
- Queries: `data/test-00000-of-00001.parquet` (= HF `freshstack/queries-oct-2024`, `langchain/`)

The local files were checked against the Hub copies: identical row counts, schema and IDs.

Note: CLAUDE.md originally named the queries dataset `freshstacko/queries-oct-2024`; that repo does
not exist. The correct name is `freshstack/queries-oct-2024`.

## Corpus: `freshstack/corpus-oct-2024`, subset `langchain`, split `train`

| Field | Type | Meaning |
|---|---|---|
| `_id` | str | **Doc ID**, format `<repo>/<path>_<start_byte>_<end_byte>`, e.g. `langchain/docs/docs/how_to/document_loader_json.mdx_8253_9680` |
| `text` | str | **Chunk text** (raw file content slice) |
| `metadata.url` | str | GitHub URL of the source file (always present) |
| `metadata.start_byte`, `metadata.end_byte` | int | Byte span of the chunk in the file |

- Rows: **49,514**; unique `_id`: **49,505**. No empty or whitespace-only texts.
- Duplicate IDs: 2 IDs, both from `openai-python/src/openai/resources/chat/completions.py`
  (`..._0_9898` x6 with *differing* texts, `..._9900_11415` x5 identical). Neither appears in the
  qrels. Decision: keep the first occurrence of each ID (49,505 documents).
- Repo is not a metadata field; it is the first path segment of `_id`. Rows by repo:
  llama_index 13,899 · transformers 13,335 · langchain 12,017 · langchainjs 4,804 · chroma 1,431 ·
  openai-cookbook 1,383 · azure-openai 1,340 · openai-python 652 · azure-search-openai-demo 557 ·
  langchain-nextjs-template 96. So the "langchain" corpus is the LangChain *ecosystem*, not only
  LangChain itself.
- File types (by extension): py 21,971 · ipynb 7,810 · md 5,046 · ts 3,040 · no ext 2,472 · lock 1,121 ·
  pdf 1,012 · json 878 · mdx 774 · toml 752 · txt 711 · js 465 · svg 445 · yaml 375 · map 342 · ...
  Qrels point at py, ipynb, ts, md, mdx, txt, json, pdf, toml, sh, ... so no file type is filtered out.

### Chunk length

| Percentile | 0 | 25 | 50 | 75 | 90 | 95 | 99 | max |
|---|---|---|---|---|---|---|---|---|
| chars | 1 | 1,174 | 3,860 | 6,840 | 8,317 | 8,964 | 9,922 | 21,824 |
| bge tokens (3k sample) | 3 | 346 | 1,297 | 2,176 | 2,451 | 2,558 | 2,926 | 6,960 |

- `bge-small-en-v1.5` has a 512-token max sequence. **34,909 / 49,514 chunks (70.5%) exceed 512
  tokens** (full count, `BAAI/bge-small-en-v1.5` tokenizer, incl. special tokens).
- Decision (PLAN step 3): **split oversized chunks into sub-chunks** instead of truncating, so
  dense retrieval and the reranker see the whole corpus.
  - Split on the embedder's own tokenizer: windows of `CHUNK_TOKENS=384` tokens with
    `CHUNK_OVERLAP_TOKENS=64` overlap (`src/rag/config.py`). 384 rather than ~510 leaves room for
    the query inside the 512-token cross-encoder reranker. Sub-chunk text is an exact substring of
    the original chunk.
  - IDs: each sub-chunk has a unique `chunk_id` = `<doc_id>#<n>` (used as the Chroma/BM25 ID).
    Metadata is copied unchanged from the parent (`doc_id`, `repo`, `path`, `url`, `start_byte`,
    `end_byte`), plus `chunk_index`, `n_chunks` and `char_start`/`char_end` within the parent text.
    `doc_id` stays the original corpus ID, so qrels and citations work at the `doc_id` level:
    retrieval results must be mapped back to (and deduplicated by) `doc_id`.
  - Result: 36,839 of 49,505 documents split; **220,381 sub-chunks** (median 4, max 22 per doc),
    max 390 tokens each incl. special tokens (0 over 512). Total ~75.8M tokens to embed, so the
    embedding step (Phase 2) is roughly 3.5x the cost of embedding truncated chunks.
  - `load_corpus()` takes ~1 min (tokenization).

## Queries: `freshstack/queries-oct-2024`, subset `langchain`, split `test` (eval only)

| Field | Type | Meaning |
|---|---|---|
| `query_id` | str | **Query ID** (Stack Overflow question ID), e.g. `76501723` |
| `query_title` | str | **Question title** (mean 68 chars) |
| `query_text` | str | **Question body** (median 1,233 chars, p90 4,255, max 13,518) |
| `answer_id` | str | Stack Overflow answer ID |
| `answer_text` | str | **Reference answer** (median 606 chars, p90 2,178, max 25,202) |
| `nuggets` | list | **Nuggets**, each `{_id, text, relevant_corpus_ids, non_relevant_corpus_ids}` |
| `metadata.date` | str | Question date (2023-03-28 .. 2024-06-22) |
| `metadata.tags` | list[str] | SO tags (langchain 194, python 115, openai-api 63, ...) |

- Rows: **203** queries, all unique IDs.
- Nuggets per query: min 1, mean 3.15, max 8. Nugget `_id` = `<query_id>_<n>`.
- **Qrels** are embedded in the nuggets: `nuggets[i].relevant_corpus_ids` lists corpus `_id`s
  that support nugget *i*. `non_relevant_corpus_ids` (mean 62 per nugget) are judged-non-relevant
  candidates from the pool.
  - Query-level qrels = union of `relevant_corpus_ids` over the query's nuggets (binary relevance).
    Relevant docs per query: min 1, median 10, mean 10.9, max 35. Every query has >= 1.
  - Relevant docs per nugget: min 1, mean 5.7, max 27.
  - All 2,217 (query, relevant doc) pairs refer to IDs present in the corpus.
  - Relevant docs by repo: langchain 747, langchainjs 365, llama_index 218, openai-cookbook 83,
    chroma 42, transformers 42, ... (so cross-repo retrieval matters).
- Retrieval query (CLAUDE.md): `query_title` + truncated `query_text`; bodies are long and
  contain code and error traces.

### What qrels are and how we use them

*Qrels* ("query relevance judgments", a term from TREC-style IR evaluation) are the answer key for
retrieval: for each query, the list of corpus documents judged relevant to it. Here they are binary
(relevant / not) and at the `doc_id` level: a doc is relevant to a query if it supports at least one
of the query's nuggets. Example: for query 78314847 (AzureOpenAI `AttributeError`), the qrels include
the `AzureChatOpenAI` source file (`langchain/libs/community/langchain_community/chat_models/azure_openai.py_641_9733`), because it supports the nugget "use `AzureChatOpenAI` instead of
`AzureOpenAI`".

Used in (only under `eval/` and `notebooks/`, never in `src/rag/`):

- `eval/retrieval_eval.py`: recall@k, nDCG@10 and MRR compare the ranked, doc-deduplicated
  retrieval results with the qrels.
- `eval/citation_eval.py`: share of cited doc_ids that are in the qrels (cited ∩ qrels), and how
  many qrels docs reached the prompt (`n_retrieved_relevant`).
- `notebooks/error_analysis.ipynb`: a low-scoring answer with no qrels doc in the prompt is a
  *retrieval miss*; with one, a generation failure.

Caveat: the qrels are **incomplete**. Only the candidates in the judged pool were labelled (the
`relevant_corpus_ids` + `non_relevant_corpus_ids` of each nugget), so a retrieved doc outside the
qrels is *unjudged*, not necessarily irrelevant. Retrieval scores and "cited ∩ qrels" are
therefore lower bounds, and some "retrieval misses" may still have had useful chunks. The qrels
can also be noisy in the other direction: some relevant-labelled docs only touch the topic (e.g.
77013746, a llama_index Streamlit tutorial counted as relevant for a memory-release question).

### Sample (query 76501723)
- Title: "issue parsing json file with Langchain" (langchain.js `JSONLoader` yields 13 docs instead of 3).
- Nuggets: "The JSON file contains an array of JavaScript objects, each representing a job." /
  "The parser is currently treating each property of the JavaScript objects as separate documents." /
  "The parser should be configured to treat each JavaScript object as a single document."
- Reference answer: "Your JSON contains a Javascript array of three Javascript objects. ... You need
  to find a way to tell your parser that each Javascript object is one of its Documents."
