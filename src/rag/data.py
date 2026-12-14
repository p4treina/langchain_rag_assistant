"""Load the corpus into LangChain Document objects."""

import logging
import re
from collections.abc import Iterable
from typing import Any

import pandas as pd
from langchain_core.documents import Document

from rag import config

logger = logging.getLogger(__name__)

# Doc IDs look like "<repo>/<path>_<start_byte>_<end_byte>".
_SPAN_SUFFIX = re.compile(r"_\d+_\d+$")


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
    occurrence wins so every Document has a unique `doc_id`, which Chroma requires.

    Args:
        rows: Corpus rows with `_id`, `text` and `metadata` (`url`, `start_byte`, `end_byte`).

    Returns:
        Documents with `doc_id`, `repo`, `path`, `url`, `start_byte`, `end_byte` in metadata.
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


def load_corpus() -> list[Document]:
    """Read the corpus parquet file and return it as Documents.

    Raises:
        FileNotFoundError: If the parquet file is missing (run `task setup`).
    """
    if not config.CORPUS_PATH.exists():
        raise FileNotFoundError(f"Corpus not found at {config.CORPUS_PATH}; run `task setup`.")
    df = pd.read_parquet(config.CORPUS_PATH)
    return rows_to_documents(df.to_dict("records"))
