---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section { font-size: 28px; padding: 50px 70px; }
  h1 { color: #1f3864; font-size: 52px; }
  h2 { color: #1f3864; font-size: 38px; margin-bottom: 18px; }
  strong { color: #1f3864; }
  table { font-size: 23px; }
  th { background: #1f3864; color: white; }
  pre, code { font-size: 22px; }
  blockquote {
    background: #eef3fb;
    border-left: 8px solid #1f3864;
    margin: 18px 0 0 0;
    padding: 10px 22px;
    font-size: 26px;
  }
  blockquote p { margin: 4px 0; }
  section.lead { text-align: center; justify-content: center; }
  section.lead h1 { font-size: 60px; }
---
 
<!-- _class: lead -->
<!-- _paginate: false -->
 
# Technical Knowledge Assistant
 
A RAG assistant for LangChain questions, with **citations**, **abstention** and a **reproducible evaluation**
 
AI Engineer take-home · December 2026
 
---
 
## The assignment
 
Answer technical **LangChain** questions using **only** a given corpus, and show the evidence.
 
| It must | |
|---|---|
| **Answer** from retrieved text | and **cite doc IDs** |
| **Say "not enough information"** | instead of guessing |
| **Offer a CLI** | to ask new questions |
| **Evaluate** it honestly | retrieval, answers, citations; dev/test split |
 
> Assessed on: works and reproduces · useful, correctly cited answers · honest evaluation · clear decisions and limitations
 
 
---
 
## What I built
 
```
question
  → LLM cleans the question
  → dense search + keyword search (BM25)
  → fuse the two rankings (RRF) → top 10
  → LLM writes a cited answer   (or says "not enough info")
  → code checks the citations
```
 
> Free tier LLM, local CPU embeddings, everything cached. Runs with `task chat`.
 
---
 
## Constraints that shaped the design
 
| Constraint | What I did |
|---|---|
| **No API credits** | Gemini Flash-Lite (free tier) through one client; Ollama works by changing env vars |
| **CPU only** | Small local embedder (`bge-small`); every expensive step cached on disk |
| **Long docs** (70% exceed the embedder's 512 tokens) | Split into **220,381 chunks** (from 49,505 docs); metrics and citations stay at doc level |
| **Noisy questions** (Stack Overflow, stack traces) | LLM **query cleaning** before search |
| **Evaluation integrity** | The app never reads queries, references or qrels |
 
---
 
## The decisions that mattered
 
1. **Hybrid search**: dense for meaning, BM25 for exact identifiers and error strings
2. **Code-aware BM25 tokenizer**: splits `camelCase` and `snake_case`, keeps the full identifier
3. **Query cleaning**: one clean query per retriever
4. **Rank fusion (RRF)**: no score calibration between the two
5. **Reranker removed**: measured, and it made results worse
 
> Each choice was tested on dev, not assumed.
 
---
 
## How I evaluated
 
| What | How | Metrics |
|---|---|---|
| **Retrieval** | Find the relevant docs? | Recall@k, nDCG@10, MRR |
| **Answers** | LLM judge vs reference answer | Score 1-5, nugget coverage |
| **Citations** | Code checks | Cited ⊆ retrieved, cited ∩ qrels |
| **Abstention** | 15 unanswerable questions | Correct refusals, false refusals |
 
**203 real questions → dev 142 / test 61.** Tune on dev. Run test **once**, config frozen.
 
---
 
## The metrics in plain words
 
| Metric | Question it answers |
|---|---|
| **Recall@10** | Of all relevant docs, how many are in my top 10? |
| **MRR** | How high is the *first* relevant doc? (1 = first, ½ = second…) |
| **nDCG@10** | Are relevant docs ranked *near the top*? (1.0 = ideal order) |
| **Nugget coverage** | How many of the reference answer's key facts does my answer contain? |
| **Qrels** | The list of docs known to be relevant per question (incomplete) |
 
> Low recall + high MRR = it finds *one* good doc fast, but not all the evidence.
 
---
 
## Retrieval results (nDCG@10 / MRR)
 
| Config | Dev, raw query | Dev, cleaned | **Test** |
|---|---|---|---|
| dense | .162 / .317 | .177 / .338 | .152 / .382 |
| BM25 | .151 / .308 | .180 / .346 | .187 / .330 |
| **hybrid (final)** | .174 / .324 | **.217 / .398** | **.211 / .437** |
| hybrid + rerank | .138 / .279 | .187 / .335 | .185 / .407 |
 
- **Query cleaning: +25% nDCG@10.** Hybrid is best on nDCG and MRR in every run.
- Test ≈ dev (.211 vs .217): **no overfitting.**
 
<!-- Note: BM25 has slightly higher R@10 on test (.163 vs .157), within noise at 61 queries. Hybrid was chosen on dev. -->
 
---
 
## Surprise: the reranker made it worse
 
| Hybrid nDCG@10 | Without | With `bge-reranker-base` |
|---|---|---|
| Dev v1 | .174 | .138 |
| Dev v2 | .217 | .187 |
| Test | .211 | .185 |
 
- Worse in **all three runs**, and **+2.2 s per query** on CPU, so it is off.
- Cause **not investigated**. I suspect this specific model, not reranking in general.
- Next: try an **LLM reranker**.
 
---
 
## Answer results: refusals drive the score
 
| | Dev | Test |
|---|---|---|
| Mean score (1-5) | 1.92 | 2.16 |
| **When it answers** | **3.05** | **3.41** |
| Refuses real questions | 56% | 52% |
| **Refuses unanswerable questions** | **93%** | **93%** |
| Cited IDs that were really retrieved | 99% | 98% |
 
> The judge scores every refusal as 1, so refusing a lot pulls the mean down. When the model answers, quality is decent (about 3.4 / 5).
 
---
 
## Where it fails (dev, 142 questions)
 
| Bucket | Share | Meaning |
|---|---|---|
| ok (score ≥ 3) | 28% | |
| **Retrieval miss** | 33% | Right docs never reached the prompt; refusing is correct |
| **Over-refusal** | 29% | Right doc was in the prompt, model refused anyway |
| Wrong answer | 10% | Other library, wrong language, or fix not in the corpus |
 
> **Over-refusal is the main weakness** (about 45% of questions that had a relevant doc in the prompt). Cause not yet investigated.
 
---
 
## Examples
 
**✅ Good (score 5):** *"Query existing Pinecone index without reloading data"*
→ `from_existing_index`, both citations hold the method.
 
**❌ Over-refusal (score 1):** *"What does `unstructured[local-inference]` do?"*
→ Right docs retrieved and cited, but the exact extra name was missing, so it refused.
 
**❌ Corpus newer than question (score 1):** *"ChatBedrock `with_structured_output` workaround"*
→ The Oct 2024 corpus says the feature exists. Grounded answer, but it contradicts the reference.
 
**❌ Wrong language (judge gave 5!):** a Python question answered with TypeScript.
→ Neither generator nor judge checks the language.
 
---
 
## Limitations
 
- **Over-refusal**: the largest fixable loss, not yet investigated
- **Citation support not judged**: we check that cited docs were retrieved, not that they support the claim
- **Judge = generator model**: self-preference bias, lenient on partial answers (chosen for simple setup)
- **Free-tier quota** and drifting `*-latest` model aliases
- **Incomplete qrels** and a **small test set (61)**: numbers are lower bounds and noisy
- **Corpus vs question dates**: Oct 2024 snapshot, 2023-24 questions
 
---
 
## How I built this
 
- I used an **AI coding agent** (Claude Code).
- **I** defined the approach, architecture and evaluation plan, and directed the work.
- The **agent** implemented most of the code and analysis scaffolding.
- Cache and resumable runs were the **agent's suggestion**, which I kept.
- A decision log and plan in the repo record *why* each choice was made.
 
> The agent is fast. The quality of the result depends on the instructions.
 
---
 
## Lessons learned
 
1. **No single recipe**: what helps on one dataset (reranker, chunk size, prompt) can hurt on another. Measure.
2. **Code is not plain text**: identifiers and stack traces need code-aware tokenizing, query cleaning and chunking.
3. **Fix the query before adding stages**: cleaning beat the reranker.
4. **One average hides the story**: splitting answered vs refused showed refusals, not wrong answers, cause the low scores.
5. **Caching and resumable runs are required** with free-tier LLMs.
6. **AI agents are as good as your instructions**: judgement and critical thinking stay essential, and **decision logs matter more**.
 
---
 
## Next steps
 
1. **Investigate the high refusal rate**
2. **Relax the prompt**: answer from partial evidence, then re-check the unanswerable set
3. **Try other chunking** (e.g. at function boundaries)
4. **Try an LLM as reranker**
5. **Use a different model as judge**
6. **Add a judge-based citation check**
 
> Items 1-2 first: they target the biggest loss.
 
---
 
<!-- _class: lead -->
<!-- _paginate: false -->
 
# Thank you
 
`task setup` · `task index` · `task chat` · `task eval-retrieval` · `task eval-answers` · `task report`
 
The README has the full results, examples and decisions.
 