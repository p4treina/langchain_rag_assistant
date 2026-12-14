"""Environment and constants: model IDs, k values, thresholds."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

# Local copy of HF `freshstack/corpus-oct-2024`, subset `langchain` (fetched by `task setup`).
CORPUS_PATH = DATA_DIR / "train-00000-of-00001.parquet"
