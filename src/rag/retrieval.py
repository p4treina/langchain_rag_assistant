"""Hybrid retrieval: dense + BM25, RRF fusion, rerank, top-n."""

import logging
import time
from functools import cache

from chromadb.api.models.Collection import Collection
from langchain_core.documents import Document

from rag import config, embeddings, lexical, rerank, vectordb

logger = logging.getLogger(__name__)


def rrf_fuse(rankings: list[list[str]], k: int = config.RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked ID lists with Reciprocal Rank Fusion.

    Each ID scores sum(1 / (k + rank)) over the lists it appears in (rank starts at 1).
    Only ranks are used, so dense cosine and BM25 scores need no normalisation.

    Args:
        rankings: Ranked ID lists, best first (e.g. dense and BM25 chunk IDs). An ID
            repeated within one list only counts at its best rank.
        k: Damping constant; larger values flatten the gap between top and lower ranks.

    Returns:
        (id, fused score) pairs, best first. Ties keep the order of first appearance.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    # sorted() is stable, so equal scores stay in first-appearance order
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def make_query(title: str, body: str = "", max_chars: int = config.QUERY_MAX_CHARS) -> str:
    """Build the retrieval query from a question title and its body truncated to max_chars."""
    body = body.strip()[:max_chars]
    return f"{title.strip()}\n{body}".strip()


def best_per_doc(chunk_ids: list[str], doc_id_of: dict[str, str]) -> list[str]:
    """Keep only the first (best-ranked) chunk of each doc_id, preserving order."""
    seen: set[str] = set()
    kept = []
    for cid in chunk_ids:
        doc_id = doc_id_of[cid]
        if doc_id not in seen:
            seen.add(doc_id)
            kept.append(cid)
    return kept


@cache
def _collection() -> Collection:
    return vectordb.get_collection()


@cache
def _bm25() -> lexical.BM25Index:
    return lexical.load_index()


def _fetch(ids: list[str]) -> dict[str, Document]:
    res = _collection().get(ids=ids, include=["documents", "metadatas"])
    return {
        i: Document(id=i, page_content=text, metadata=dict(meta))
        for i, text, meta in zip(res["ids"], res["documents"], res["metadatas"], strict=True)
    }


def retrieve(
    query: str,
    top_n: int = config.TOP_N,
    use_dense: bool = True,
    use_bm25: bool = True,
    use_rerank: bool = config.USE_RERANK,
    bm25_query: str | None = None,
) -> list[Document]:
    """Retrieve the top_n chunks for a query (several may share a doc_id).

    Pipeline: dense and/or BM25 candidates -> RRF -> cross-encoder rerank of the first
    RERANK_CANDIDATES (the rest follow in fused order) -> top_n chunks. Chunks are not
    deduplicated by doc_id (adjacent sub-chunks of one document can all be useful); the
    retrieval eval maps them to doc_ids with `best_per_doc`.
    With a single retriever enabled, RRF keeps that retriever's order, so the same code
    serves the ablations (dense only, BM25 only, hybrid, hybrid + rerank).

    Args:
        query: Query for dense retrieval and the reranker (see `make_query` and
            `query_clean`).
        top_n: Number of chunks to return.
        use_dense: Include dense (Chroma) candidates.
        use_bm25: Include BM25 candidates.
        use_rerank: Rerank the top fused candidates with the cross-encoder.
        bm25_query: Separate query for BM25 (e.g. the full raw question plus key terms, so
            exact identifiers and error strings match); defaults to `query`.

    Returns:
        Chunk Documents, best first, with `dense_score`, `bm25_score`, `fused_score` and
        `rerank_score` in metadata (None where a stage did not score the chunk).

    Raises:
        ValueError: If both retrievers are disabled.
    """
    if not (use_dense or use_bm25):
        raise ValueError("Enable at least one of use_dense / use_bm25")
    timings: dict[str, float] = {}
    rankings: list[list[str]] = []
    dense: dict[str, float] = {}
    bm25: dict[str, float] = {}
    docs: dict[str, Document] = {}

    if use_dense:
        t = time.perf_counter()
        hits = vectordb.retrieve(_collection(), embeddings.embed_query(query), config.DENSE_TOP_N)
        timings["dense"] = time.perf_counter() - t
        dense = {d.id: s for d, s in hits}
        docs.update({d.id: d for d, _ in hits})
        rankings.append([d.id for d, _ in hits])
    if use_bm25:
        t = time.perf_counter()
        hits = lexical.retrieve(_bm25(), bm25_query or query, config.BM25_TOP_N)
        timings["bm25"] = time.perf_counter() - t
        bm25 = dict(hits)
        rankings.append([cid for cid, _ in hits])

    fused = dict(rrf_fuse(rankings))
    order = list(fused)
    missing = [cid for cid in order if cid not in docs]
    if missing:
        t = time.perf_counter()
        docs.update(_fetch(missing))
        timings["fetch"] = time.perf_counter() - t

    reranked: dict[str, float] = {}
    if use_rerank:
        t = time.perf_counter()
        head = order[: config.RERANK_CANDIDATES]
        scores = rerank.rerank(query, [docs[c].page_content for c in head])
        reranked = dict(zip(head, scores, strict=True))
        head.sort(key=lambda c: reranked[c], reverse=True)
        order = head + order[config.RERANK_CANDIDATES :]
        timings["rerank"] = time.perf_counter() - t

    results = []
    for cid in order[:top_n]:
        doc = docs[cid]
        doc.metadata.update(
            dense_score=dense.get(cid),
            bm25_score=bm25.get(cid),
            fused_score=fused[cid],
            rerank_score=reranked.get(cid),
        )
        results.append(doc)
    logger.info(
        "retrieve: %.2fs total (%s)",
        sum(timings.values()),
        ", ".join(f"{k} {v:.2f}s" for k, v in timings.items()),
    )
    return results
