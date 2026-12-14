"""BM25 index (bm25s) over the corpus sub-chunks, with a code-aware tokenizer."""

import json
import logging
import re
from pathlib import Path

import bm25s
import numpy as np
from bm25s.tokenization import Tokenized
from langchain_core.documents import Document

from rag import config

logger = logging.getLogger(__name__)

# Bump when `tokenize` changes so a stale persisted index gets rebuilt.
_TOKENIZER_VERSION = 1
_IDENTIFIER = re.compile(r"[A-Za-z0-9_]+")
# camelCase / PascalCase / acronym boundaries: "getHTTPResponse2" -> get, HTTP, Response, 2
_CAMEL_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

BM25Index = tuple[bm25s.BM25, list[str]]


def tokenize(text: str) -> list[str]:
    """Lowercased tokens: each identifier whole, followed by its camelCase/snake_case parts.

    Keeping the whole identifier lets exact names like `RecursiveCharacterTextSplitter`
    match strongly, while the parts let "text splitter" match it too.

    Example:
        "RecursiveCharacterTextSplitter(chunk_size=10)" ->
        ["recursivecharactertextsplitter", "recursive", "character", "text", "splitter",
         "chunk_size", "chunk", "size", "10"]
    """
    tokens: list[str] = []
    for ident in _IDENTIFIER.findall(text):
        whole = ident.lower()
        tokens.append(whole)
        parts = [p.lower() for piece in ident.split("_") for p in _CAMEL_PART.findall(piece)]
        if parts != [whole]:
            tokens.extend(parts)
    return tokens


def _meta(chunk_ids: list[str]) -> dict:
    return {"tokenizer_version": _TOKENIZER_VERSION, "ids": chunk_ids}


def build_index(chunks: list[Document], path: Path = config.BM25_DIR) -> None:
    """Build and persist the BM25 index over the chunks; skip if an up-to-date one exists.

    Args:
        chunks: Sub-chunk Documents from `data.load_corpus`, indexed under their `id`.
        path: Directory for the persisted index.
    """
    chunk_ids = [c.id for c in chunks]
    ids_path = path / "chunk_ids.json"
    if ids_path.exists() and json.loads(ids_path.read_text()) == _meta(chunk_ids):
        logger.info("BM25 index at %s is up to date; skipping build", path)
        return

    logger.info("Tokenizing %d chunks for BM25", len(chunks))
    # Map tokens to shared int IDs while tokenizing: keeping ~77M token strings alive at
    # once would not fit in memory.
    vocab: dict[str, int] = {}
    token_ids = [
        [vocab.setdefault(t, len(vocab)) for t in tokenize(c.page_content)] for c in chunks
    ]
    retriever = bm25s.BM25()
    retriever.index(Tokenized(ids=token_ids, vocab=vocab), show_progress=False)
    del token_ids

    path.mkdir(parents=True, exist_ok=True)
    retriever.save(str(path), show_progress=False)
    ids_path.write_text(json.dumps(_meta(chunk_ids)))
    logger.info("Saved BM25 index (%d chunks, %d terms) to %s", len(chunks), len(vocab), path)


def load_index(path: Path = config.BM25_DIR) -> BM25Index:
    """Load the persisted BM25 index and its chunk ID order.

    Raises:
        FileNotFoundError: If the index has not been built (run `task index`).
    """
    ids_path = path / "chunk_ids.json"
    if not ids_path.exists():
        raise FileNotFoundError(f"BM25 index not found at {path}; run `task index`.")
    retriever = bm25s.BM25.load(str(path), show_progress=False)
    return retriever, json.loads(ids_path.read_text())["ids"]


def retrieve(index: BM25Index, query: str, k: int) -> list[tuple[str, float]]:
    """Return up to k (chunk_id, BM25 score) pairs, best first; only chunks with score > 0."""
    retriever, chunk_ids = index
    token_ids = [retriever.vocab_dict[t] for t in tokenize(query) if t in retriever.vocab_dict]
    if not token_ids:
        return []
    scores = retriever.get_scores(token_ids)
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top])]
    return [(chunk_ids[i], float(scores[i])) for i in top if scores[i] > 0]
