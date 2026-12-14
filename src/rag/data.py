"""Load the corpus and split oversized chunks into LangChain Document objects."""

import logging
import re
from collections.abc import Callable, Iterable
from functools import cache
from typing import Any

import pandas as pd
from langchain_core.documents import Document

from rag import config

logger = logging.getLogger(__name__)

# Doc IDs look like "<repo>/<path>_<start_byte>_<end_byte>".
_SPAN_SUFFIX = re.compile(r"_\d+_\d+$")

# Maps a batch of texts to per-text token character offsets [(start, end), ...].
Tokenize = Callable[[list[str]], list[list[tuple[int, int]]]]


def parse_doc_id(doc_id: str) -> tuple[str, str]:
    """Split a corpus doc ID into its repo and file path.

    Args:
        doc_id: Corpus ID such as "langchain/docs/how_to/x.mdx_0_996".

    Returns:
        (repo, path), e.g. ("langchain", "docs/how_to/x.mdx").
    """
    repo, _, rest = doc_id.partition("/")
    return repo, _SPAN_SUFFIX.sub("", rest)


def rows_to_documents(rows: Iterable[dict[str, Any]]) -> list[Document]:
    """Convert raw corpus rows into Documents, dropping duplicate IDs and empty texts.

    The corpus contains a few repeated IDs (some with differing text); the first
    occurrence wins so every corpus `doc_id` is unique.

    Args:
        rows: Corpus rows with `_id`, `text` and `metadata` (`url`, `start_byte`, `end_byte`).

    Returns:
        One Document per corpus row with `doc_id`, `repo`, `path`, `url`, `start_byte`,
        `end_byte` in metadata.
    """
    docs: list[Document] = []
    seen: set[str] = set()
    duplicates = empty = 0
    for row in rows:
        doc_id = row["_id"]
        if doc_id in seen:
            duplicates += 1
            continue
        if not row["text"].strip():
            empty += 1
            continue
        seen.add(doc_id)
        repo, path = parse_doc_id(doc_id)
        meta = row["metadata"]
        docs.append(
            Document(
                id=doc_id,
                page_content=row["text"],
                metadata={
                    "doc_id": doc_id,
                    "repo": repo,
                    "path": path,
                    "url": meta["url"],
                    "start_byte": meta["start_byte"],
                    "end_byte": meta["end_byte"],
                },
            )
        )
    logger.info(
        "Loaded %d documents (dropped %d duplicate IDs, %d empty)", len(docs), duplicates, empty
    )
    return docs


def token_windows(
    offsets: list[tuple[int, int]], text_len: int, size: int, overlap: int
) -> list[tuple[int, int]]:
    """Group token offsets into overlapping windows of at most `size` tokens.

    Args:
        offsets: Character (start, end) of each token in the text.
        text_len: Length of the text, used when it fits in a single window.
        size: Maximum tokens per window.
        overlap: Tokens shared by consecutive windows.

    Returns:
        Character spans (start, end) of each window, in order.
    """
    if len(offsets) <= size:
        return [(0, text_len)]
    stride = size - overlap
    spans = []
    for start in range(0, len(offsets), stride):
        window = offsets[start : start + size]
        spans.append((window[0][0], window[-1][1]))
        if start + size >= len(offsets):
            break
    return spans


def chunk_documents(
    docs: list[Document],
    tokenize: Tokenize,
    size: int = config.CHUNK_TOKENS,
    overlap: int = config.CHUNK_OVERLAP_TOKENS,
    batch_size: int = 1000,
) -> list[Document]:
    """Split each corpus Document into sub-chunks that fit the embedder.

    Every sub-chunk inherits its parent's metadata unchanged (so `doc_id` still matches the
    qrels and citations) and gets a unique `chunk_id` of the form "<doc_id>#<n>".

    Args:
        docs: Corpus Documents from `rows_to_documents`.
        tokenize: Returns token character offsets for a batch of texts.
        size: Maximum tokens per sub-chunk.
        overlap: Tokens shared by consecutive sub-chunks of the same document.
        batch_size: Texts tokenized per call; bounds memory on the full corpus.

    Returns:
        Sub-chunk Documents with extra metadata `chunk_id`, `chunk_index`, `n_chunks`,
        `char_start`, `char_end` (span within the parent text).
    """
    chunks: list[Document] = []
    split = 0
    for b in range(0, len(docs), batch_size):
        batch = docs[b : b + batch_size]
        for doc, offsets in zip(batch, tokenize([d.page_content for d in batch]), strict=True):
            text = doc.page_content
            spans = [
                (s, e)
                for s, e in token_windows(offsets, len(text), size, overlap)
                if text[s:e].strip()
            ]
            split += len(spans) > 1
            for i, (s, e) in enumerate(spans):
                chunk_id = f"{doc.metadata['doc_id']}#{i}"
                chunks.append(
                    Document(
                        id=chunk_id,
                        page_content=text[s:e],
                        metadata={
                            **doc.metadata,
                            "chunk_id": chunk_id,
                            "chunk_index": i,
                            "n_chunks": len(spans),
                            "char_start": s,
                            "char_end": e,
                        },
                    )
                )
    logger.info("Split %d of %d documents; %d sub-chunks in total", split, len(docs), len(chunks))
    return chunks


@cache
def _embedder_tokenizer() -> Any:
    from transformers import AutoTokenizer  # heavy import, only needed here

    return AutoTokenizer.from_pretrained(config.EMBED_MODEL)


def embedder_tokenize(texts: list[str]) -> list[list[tuple[int, int]]]:
    """Token character offsets from the embedding model's tokenizer (no special tokens)."""
    enc = _embedder_tokenizer()(
        texts, add_special_tokens=False, return_offsets_mapping=True, verbose=False
    )
    return enc["offset_mapping"]


def load_corpus() -> list[Document]:
    """Read the corpus parquet file and return it as embedder-sized sub-chunk Documents.

    Raises:
        FileNotFoundError: If the parquet file is missing (run `task setup`).
    """
    if not config.CORPUS_PATH.exists():
        raise FileNotFoundError(f"Corpus not found at {config.CORPUS_PATH}; run `task setup`.")
    df = pd.read_parquet(config.CORPUS_PATH)
    return chunk_documents(rows_to_documents(df.to_dict("records")), embedder_tokenize)
