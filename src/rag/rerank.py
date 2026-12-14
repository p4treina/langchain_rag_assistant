"""Cross-encoder reranker wrapper."""

import logging
from functools import cache

from sentence_transformers import CrossEncoder

from rag import config

logger = logging.getLogger(__name__)


@cache
def get_model() -> CrossEncoder:
    """Load the cross-encoder once; device is auto-selected (CUDA, MPS or CPU)."""
    model = CrossEncoder(config.RERANK_MODEL, max_length=config.RERANK_MAX_TOKENS)
    logger.info("Loaded %s on %s", config.RERANK_MODEL, model.device)
    return model


def rerank(query: str, texts: list[str]) -> list[float]:
    """Score each (query, text) pair; higher means more relevant.

    For bge-reranker-base the scores are sigmoid outputs in [0, 1], which is what the
    abstention threshold is calibrated on.
    """
    if not texts:
        return []
    scores = get_model().predict([(query, t) for t in texts], batch_size=config.RERANK_BATCH_SIZE)
    return [float(s) for s in scores]
