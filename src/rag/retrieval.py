"""Hybrid retrieval: dense + BM25, RRF fusion, rerank, top-n."""

from rag import config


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
