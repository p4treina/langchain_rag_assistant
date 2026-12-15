"""Retrieval metrics (recall@k, nDCG@10, MRR) and ablations.

Usage: `uv run python -m eval.retrieval_eval --split dev [--tag v2] [--no-query-cleaning]`
Writes `results/retrieval_<split>[_<tag>].json` with config, aggregate and per-query metrics,
plus what the query cleaner produced for each query.
"""

import argparse
import json
import logging
import math
import time
from datetime import UTC, datetime

import pandas as pd
from tqdm import tqdm

from eval.split import load_split
from rag import config, query_clean
from rag.retrieval import best_per_doc, retrieve

logger = logging.getLogger(__name__)

RESULTS_DIR = config.PROJECT_ROOT / "results"
RECALL_KS = (5, 10, 50)
NDCG_K = 10
# Enough chunks to yield >= 50 distinct docs after mapping chunks to doc_ids.
CHUNKS_PER_QUERY = 1000

# Every flag explicit: the pipeline defaults (e.g. config.USE_RERANK) may change.
ABLATIONS = {
    "dense": {"use_dense": True, "use_bm25": False, "use_rerank": False},
    "bm25": {"use_dense": False, "use_bm25": True, "use_rerank": False},
    "hybrid": {"use_dense": True, "use_bm25": True, "use_rerank": False},
    "hybrid+rerank": {"use_dense": True, "use_bm25": True, "use_rerank": True},
}


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the relevant docs found in the top k."""
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Binary-relevance nDCG@k (gain 1 per relevant doc, log2 rank discount)."""
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def mrr(ranked: list[str], relevant: set[str]) -> float:
    """Reciprocal rank of the first relevant doc in the ranking (0 if none)."""
    return next((1 / (i + 1) for i, d in enumerate(ranked) if d in relevant), 0.0)


def score(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    """All metrics for one ranked doc_id list."""
    metrics = {f"recall@{k}": recall_at_k(ranked, relevant, k) for k in RECALL_KS}
    metrics[f"ndcg@{NDCG_K}"] = ndcg_at_k(ranked, relevant, NDCG_K)
    metrics["mrr"] = mrr(ranked, relevant)
    return metrics


def ranked_doc_ids(query: str, bm25_query: str | None = None, **flags: bool) -> list[str]:
    """Retrieve chunks and map them to doc_ids, keeping each doc's best-ranked chunk."""
    chunks = retrieve(query, top_n=CHUNKS_PER_QUERY, bm25_query=bm25_query, **flags)
    kept = best_per_doc([c.id for c in chunks], {c.id: c.metadata["doc_id"] for c in chunks})
    return [cid.rsplit("#", 1)[0] for cid in kept]


def search_queries(title: str, body: str, use_query_cleaning: bool) -> query_clean.SearchQueries:
    """Dense/BM25 queries for an SO question (title + full body), cleaned or raw."""
    question = f"{title}\n\n{body}"
    if use_query_cleaning:
        return query_clean.clean_query(question)
    return query_clean.raw_queries(question)


def run(split: str, ablations: list[str], use_query_cleaning: bool) -> dict:
    """Evaluate the chosen ablations on a split and return the results document."""
    queries = load_split(split)
    retrieve("warm up", use_rerank=True)  # load models outside the timed loop

    # Clean each query once (LLM calls are cached on disk); all ablations reuse the result.
    cleaned: dict[str, query_clean.SearchQueries] = {}
    for _, q in tqdm(queries.iterrows(), total=len(queries), desc="query cleaning"):
        cleaned[q.query_id] = search_queries(q.query_title, q.query_text, use_query_cleaning)

    per_query: dict[str, list[dict]] = {}
    for name in ablations:
        rows = []
        for _, q in tqdm(queries.iterrows(), total=len(queries), desc=name):
            sq = cleaned[q.query_id]
            t = time.perf_counter()
            ranked = ranked_doc_ids(sq.dense, bm25_query=sq.bm25, **ABLATIONS[name])
            latency = time.perf_counter() - t
            rows.append(
                {
                    "query_id": q.query_id,
                    "n_relevant": len(q.qrels),
                    "n_ranked_docs": len(ranked),
                    "latency_s": round(latency, 3),
                    **{k: round(v, 4) for k, v in score(ranked, q.qrels).items()},
                    "top10": ranked[:10],
                }
            )
        per_query[name] = rows

    aggregate = {}
    for name, rows in per_query.items():
        df = pd.DataFrame(rows)
        metric_cols = [c for c in df.columns if "@" in c or c == "mrr"]
        aggregate[name] = {c: round(float(df[c].mean()), 4) for c in metric_cols}
        aggregate[name]["latency_s_mean"] = round(float(df["latency_s"].mean()), 3)

    calls = [c for sq in cleaned.values() for c in sq.llm_calls]
    cleaning = {
        "sources": pd.Series([sq.source for sq in cleaned.values()]).value_counts().to_dict(),
        "llm_calls": len(calls),
        "queries_needing_retry": sum(sq.attempts > 1 for sq in cleaned.values()),
        "live_calls": sum(not c.cached for c in calls),
        "models": sorted({c.model for c in calls}),
        "prompt_tokens_mean": round(sum(c.prompt_tokens or 0 for c in calls) / len(calls), 1)
        if calls
        else None,
        "latency_s_mean": round(sum(c.latency_s for c in calls) / len(calls), 3) if calls else None,
    }
    return {
        "split": split,
        "n_queries": len(queries),
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {
            "embed_model": config.EMBED_MODEL,
            "rerank_model": config.RERANK_MODEL,
            "dense_top_n": config.DENSE_TOP_N,
            "bm25_top_n": config.BM25_TOP_N,
            "rerank_candidates": config.RERANK_CANDIDATES,
            "rrf_k": config.RRF_K,
            "query_max_chars": config.QUERY_MAX_CHARS,
            "use_query_cleaning": use_query_cleaning,
            "query_clean_model": config.llm_settings("gen").model if use_query_cleaning else None,
            "query_clean_temperature": config.QUERY_CLEAN_TEMPERATURE,
            "dense_query_max_tokens": config.DENSE_QUERY_MAX_TOKENS,
            "chunk_tokens": config.CHUNK_TOKENS,
            "chunk_overlap_tokens": config.CHUNK_OVERLAP_TOKENS,
        },
        "query_cleaning": cleaning,
        "aggregate": aggregate,
        "per_query": per_query,
        "queries": {
            qid: {
                "source": sq.source,
                "intent": sq.intent,
                "key_terms": sq.key_terms,
                "rewritten_query": sq.rewritten_query,
                "dense_query": sq.dense,
                "attempts": sq.attempts,
                "error": sq.error,
            }
            for qid, sq in cleaned.items()
        },
    }


def main() -> None:
    """CLI entry: evaluate, print the ablation table and save the JSON results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--ablations", nargs="+", default=list(ABLATIONS), choices=list(ABLATIONS))
    parser.add_argument("--tag", default="", help="suffix for the results file, e.g. v2")
    parser.add_argument(
        "--query-cleaning",
        action=argparse.BooleanOptionalAction,
        default=config.USE_QUERY_CLEANING,
        help="build dense/BM25 queries with the LLM query cleaner",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(name)s %(message)s")

    results = run(args.split, args.ablations, args.query_cleaning)
    RESULTS_DIR.mkdir(exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    path = RESULTS_DIR / f"retrieval_{args.split}{suffix}.json"
    path.write_text(json.dumps(results, indent=1) + "\n")
    print(f"\nRetrieval on {args.split} ({results['n_queries']} queries):\n")
    print(pd.DataFrame(results["aggregate"]).T.to_string())
    print(f"\nQuery cleaning: {results['query_cleaning']}")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
