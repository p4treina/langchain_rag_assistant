"""Local sentence-transformers embedder with an on-disk cache."""

import json
import logging
import shutil
from functools import cache

import numpy as np
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

from rag import config

logger = logging.getLogger(__name__)


@cache
def get_model() -> SentenceTransformer:
    """Load the embedding model once; device is auto-selected (CUDA, MPS or CPU)."""
    model = SentenceTransformer(config.EMBED_MODEL)
    logger.info("Loaded %s on %s", config.EMBED_MODEL, model.device)
    return model


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed passages as L2-normalised float32 vectors, shape (len(texts), dim)."""
    return (
        get_model()
        .encode(
            texts,
            batch_size=config.EMBED_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        .astype(np.float32)
    )


def embed_query(query: str) -> np.ndarray:
    """Embed a search query with the bge retrieval instruction, shape (dim,)."""
    return embed_texts([config.EMBED_QUERY_PREFIX + query])[0]


def embed_corpus(chunks: list[Document]) -> np.ndarray:
    """Return embeddings for all chunks, computing them only if the cache is stale.

    The cache is valid when the stored model name and chunk ID order match the current
    ones, so changing the chunking or the model triggers a rebuild.

    Args:
        chunks: Sub-chunk Documents from `data.load_corpus`; row i of the result is chunks[i].

    Returns:
        Normalised embeddings, shape (len(chunks), dim).
    """
    meta = {"model": config.EMBED_MODEL, "ids": [c.id for c in chunks]}
    if config.EMBEDDINGS_PATH.exists() and config.EMBEDDING_IDS_PATH.exists():
        if json.loads(config.EMBEDDING_IDS_PATH.read_text()) == meta:
            logger.info("Loading cached embeddings from %s", config.EMBEDDINGS_PATH)
            return np.load(config.EMBEDDINGS_PATH)
        logger.warning("Embedding cache does not match the current chunks/model; rebuilding")

    shard_dir = config.EMBEDDING_SHARDS_DIR
    shard_meta = shard_dir / "meta.json"
    if shard_dir.exists() and (
        not shard_meta.exists() or json.loads(shard_meta.read_text()) != meta
    ):
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_meta.write_text(json.dumps(meta))

    size = config.EMBEDDING_SHARD_SIZE
    n_shards = (len(chunks) + size - 1) // size
    shards = []
    for i in range(n_shards):
        path = shard_dir / f"{i:04d}.npy"
        if path.exists():
            shards.append(np.load(path))
            continue
        logger.info("Embedding shard %d/%d", i + 1, n_shards)
        emb = embed_texts([c.page_content for c in chunks[i * size : (i + 1) * size]])
        np.save(path, emb)
        shards.append(emb)

    embeddings = np.concatenate(shards)
    np.save(config.EMBEDDINGS_PATH, embeddings)
    config.EMBEDDING_IDS_PATH.write_text(json.dumps(meta))
    shutil.rmtree(shard_dir)
    logger.info("Saved %s embeddings to %s", embeddings.shape, config.EMBEDDINGS_PATH)
    return embeddings


def count_tokens(text: str) -> int:
    """Number of embedder tokens for a query, including the bge instruction prefix."""
    tokenizer = get_model().tokenizer
    return len(tokenizer(config.EMBED_QUERY_PREFIX + text, add_special_tokens=True)["input_ids"])
