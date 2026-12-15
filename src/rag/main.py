"""Entry point: build or load the index, then start the CLI."""

import logging

from rag import cli, config, data, embeddings, lexical, rerank, vectordb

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
    """Check configuration and indexes, load the models, then start the chat loop.

    Raises:
        FileNotFoundError: If the indexes have not been built (run `task index`).
        ValueError: If the generator is not configured in .env.
    """
    logging.basicConfig(level=logging.WARNING, format="%(name)s %(levelname)s %(message)s")
    gen = config.llm_settings("gen")
    lexical.load_index()  # raises if missing
    if vectordb.get_collection().count() == 0:
        raise FileNotFoundError(
            f"Chroma collection at {config.CHROMA_DIR} is empty; run `task index`."
        )
    print(f"Loading models (generator: {gen.model})...")
    embeddings.get_model()
    if config.USE_RERANK:
        rerank.get_model()
    cli.run()
