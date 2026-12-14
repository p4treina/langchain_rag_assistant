"""ChromaDB wrapper: load, retrieve and remove documents."""

import logging
from pathlib import Path

import chromadb
import numpy as np
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from langchain_core.documents import Document

from rag import config

logger = logging.getLogger(__name__)


def get_collection(
    path: Path = config.CHROMA_DIR, name: str = config.CHROMA_COLLECTION
) -> Collection:
    """Open (or create) the persistent cosine-distance collection.

    No embedding function is attached: embeddings are always passed in precomputed.
    """
    client = chromadb.PersistentClient(
        path=str(path), settings=Settings(anonymized_telemetry=False)
    )
    return client.get_or_create_collection(
        name, embedding_function=None, metadata={"hnsw:space": "cosine"}
    )


def load(collection: Collection, docs: list[Document], embeddings: np.ndarray) -> None:
    """Add documents with their embeddings in batches; skip if already fully loaded.

    Args:
        collection: Target collection.
        docs: Documents whose `id` is used as the Chroma ID.
        embeddings: Row i is the embedding of docs[i].
    """
    if len(docs) != len(embeddings):
        raise ValueError(f"{len(docs)} docs but {len(embeddings)} embeddings")
    if collection.count() == len(docs):
        logger.info("Collection already holds %d docs; skipping load", len(docs))
        return
    batch = collection._client.get_max_batch_size()
    for start in range(0, len(docs), batch):
        part = docs[start : start + batch]
        # upsert, not add, so a partially loaded collection can be completed by re-running
        collection.upsert(
            ids=[d.id for d in part],
            embeddings=embeddings[start : start + batch],
            documents=[d.page_content for d in part],
            metadatas=[d.metadata for d in part],
        )
        logger.info("Loaded %d/%d", min(start + batch, len(docs)), len(docs))


def retrieve(
    collection: Collection, query_embedding: np.ndarray, k: int
) -> list[tuple[Document, float]]:
    """Return the k nearest documents with cosine similarity (higher is closer)."""
    res = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        (Document(id=i, page_content=text, metadata=meta), 1.0 - dist)
        for i, text, meta, dist in zip(
            res["ids"][0],
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
            strict=True,
        )
    ]


def remove(collection: Collection, ids: list[str]) -> None:
    """Delete documents by ID."""
    collection.delete(ids=ids)
