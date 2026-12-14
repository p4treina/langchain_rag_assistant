"""Environment and constants: model IDs, k values, thresholds."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
HF_CACHE_DIR = DATA_DIR / "hf"

CORPUS_DATASET = "freshstack/corpus-oct-2024"
CORPUS_SUBSET = "langchain"
CORPUS_SPLIT = "train"
