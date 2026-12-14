"""Environment and constants: model IDs, k values, thresholds."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

# Local copy of HF `freshstack/corpus-oct-2024`, subset `langchain` (fetched by `task setup`).
CORPUS_PATH = DATA_DIR / "train-00000-of-00001.parquet"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# Sub-chunk size in embedder tokens. Below bge's 512 limit so a query still fits next to the
# passage in the 512-token cross-encoder reranker.
CHUNK_TOKENS = 384
CHUNK_OVERLAP_TOKENS = 64
EMBED_BATCH_SIZE = 64
# bge-v1.5 retrieval instruction, prepended to queries only (not to passages).
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
EMBEDDING_IDS_PATH = DATA_DIR / "embedding_ids.json"
# Partial results while embedding, so an interrupted run resumes instead of restarting.
EMBEDDING_SHARDS_DIR = DATA_DIR / "embedding_shards"
EMBEDDING_SHARD_SIZE = 10_000

CHROMA_DIR = DATA_DIR / "chroma"
CHROMA_COLLECTION = "corpus"

BM25_DIR = DATA_DIR / "bm25"

# Reciprocal Rank Fusion constant (60 is the value from Cormack et al., 2009).
RRF_K = 60
