"""Entry point: build or load the index, then start the CLI."""

import logging

from rag import data, embeddings, lexical, vectordb

logger = logging.getLogger(__name__)


def build_index() -> None:
    """Chunk the corpus, embed it (cached), load Chroma and build the BM25 index."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    chunks = data.load_corpus()
    vectors = embeddings.embed_corpus(chunks)
    vectordb.load(vectordb.get_collection(), chunks, vectors)
    del vectors  # free memory before BM25 tokenization
    lexical.build_index(chunks)


def main() -> None:
    """Start the assistant (not implemented yet)."""
    raise NotImplementedError("Implemented in PLAN step 11.")
