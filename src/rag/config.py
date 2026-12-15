"""Environment and constants: model IDs, k values, thresholds."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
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

# Retrieval. Candidate lists are per sub-chunk; the final top-n is one chunk per doc_id.
DENSE_TOP_N = 100
BM25_TOP_N = 100
RERANK_CANDIDATES = 30
TOP_N = 10
# Raw-query fallback (query cleaning off or failed): dense query = title + body truncated to this
# many chars (bodies can be very long).
QUERY_MAX_CHARS = 1000

# Phase 6: reranking off by default; it lowered nDCG@10 on dev (0.174 -> 0.138, v1 eval).
USE_RERANK = False
RERANK_MODEL = "BAAI/bge-reranker-base"
# Fallback if bge-reranker-base is too slow on CPU: "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_MAX_TOKENS = 512
RERANK_BATCH_SIZE = 16

# LLM query cleaning (query_clean.py): the raw question -> intent, key terms, rewritten query.
USE_QUERY_CLEANING = True
QUERY_CLEAN_TEMPERATURE = 0.0
QUERY_CLEAN_MAX_KEY_TERMS = 20
# Retries after a failed cleaning call (API error or invalid JSON) before the raw-query fallback.
QUERY_CLEAN_RETRIES = 1
# Token budget (bge tokenizer) for the dense query: rewritten query + as many key terms as fit,
# below the 512 limit minus the bge query instruction.
DENSE_QUERY_MAX_TOKENS = 480

# Abstention gate: below this top rerank score, answer "not enough information" without
# calling the generator. Only active when USE_RERANK is on; with rerank off (final config) there
# is no rerank score, so it never fires and was not calibrated. Abstention then relies on the
# model's `sufficient` flag alone.
ABSTAIN_RERANK_THRESHOLD = 0.5
ABSTAIN_MESSAGE = "Not enough information in the knowledge base to answer this question."

# Question text passed to the generator (title + body); long bodies are truncated.
GEN_QUESTION_MAX_CHARS = 4000

# Answer-quality judge (eval/answer_eval.py). PLAN step 18: judge with the generator's own
# model ("gen" role); set to "judge" to use the separate JUDGE_* model instead.
ANSWER_JUDGE_ROLE = "gen"
JUDGE_TEMPERATURE = 0.0

# LLM calls (llm.py). Model IDs and keys come from .env; see .env.example.
LLM_CACHE_DIR = PROJECT_ROOT / "results" / "llm_cache"
LLM_TIMEOUT_S = 120.0
LLM_MAX_ATTEMPTS = 6
LLM_BACKOFF_BASE_S = 2.0
LLM_BACKOFF_MAX_S = 90.0
# gemini-flash-latest returned 503 "high demand" for 30+ min on 2026-12-14; lite answered.
DEFAULT_GEN_MODEL = "gemini-flash-lite-latest"


@dataclass(frozen=True)
class LLMSettings:
    """Connection settings for one LLM role ("gen" or "judge")."""

    role: str
    base_url: str
    api_key: str
    model: str
    min_interval_s: float


def llm_settings(role: str) -> LLMSettings:
    """Read a role's settings from the environment.

    `GEN_API_KEY` falls back to `GEMINI_API_KEY`, and `GEN_MODEL` defaults to
    `DEFAULT_GEN_MODEL`. `<ROLE>_MIN_INTERVAL_S` spaces out calls to stay under the
    provider's free-tier requests/min.

    Raises:
        ValueError: If the role is unknown or a required variable is missing.
    """
    prefix = {"gen": "GEN", "judge": "JUDGE"}.get(role)
    if prefix is None:
        raise ValueError(f"Unknown LLM role {role!r}")
    api_key = os.getenv(f"{prefix}_API_KEY") or (
        os.getenv("GEMINI_API_KEY", "") if role == "gen" else ""
    )
    model = os.getenv(f"{prefix}_MODEL") or (DEFAULT_GEN_MODEL if role == "gen" else "")
    base_url = os.getenv(f"{prefix}_BASE_URL", "")
    missing = [
        name
        for name, value in [("BASE_URL", base_url), ("API_KEY", api_key), ("MODEL", model)]
        if not value
    ]
    if missing:
        raise ValueError(
            f"Missing {', '.join(f'{prefix}_{m}' for m in missing)} in .env (see .env.example)"
        )
    default_interval = "6.5" if role == "gen" else "2.0"
    return LLMSettings(
        role=role,
        base_url=base_url,
        api_key=api_key,
        model=model,
        min_interval_s=float(os.getenv(f"{prefix}_MIN_INTERVAL_S", default_interval)),
    )
