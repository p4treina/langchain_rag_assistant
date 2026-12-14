"""Seeded dev/test split of the queries.

Run once: `uv run python -m eval.split`. The split files are committed; re-running only
verifies that the same seed reproduces them and never overwrites them.
"""

import json
import logging
import random
from pathlib import Path

import pandas as pd

from rag import config

logger = logging.getLogger(__name__)

QUERIES_PATH = config.DATA_DIR / "test-00000-of-00001.parquet"
SPLITS_DIR = Path(__file__).resolve().parent / "splits"
SEED = 42
DEV_FRACTION = 0.7


def load_queries() -> pd.DataFrame:
    """Load the queries with a `qrels` column: the set of relevant corpus doc_ids.

    Query-level qrels are the union of `relevant_corpus_ids` over the query's nuggets
    (see docs/data_notes.md).

    Raises:
        FileNotFoundError: If the queries parquet is missing (run `task setup`).
    """
    if not QUERIES_PATH.exists():
        raise FileNotFoundError(f"Queries not found at {QUERIES_PATH}; run `task setup`.")
    df = pd.read_parquet(QUERIES_PATH)
    df["qrels"] = df["nuggets"].apply(
        lambda nuggets: {doc_id for n in nuggets for doc_id in n["relevant_corpus_ids"]}
    )
    return df


def make_split(query_ids: list[str], seed: int = SEED, dev_fraction: float = DEV_FRACTION) -> dict:
    """Shuffle sorted IDs with a fixed seed and cut into dev/test.

    Returns:
        {"seed", "dev_fraction", "dev": [...], "test": [...]}, each ID list sorted.
    """
    ids = sorted(query_ids)
    random.Random(seed).shuffle(ids)
    n_dev = round(len(ids) * dev_fraction)
    return {
        "seed": seed,
        "dev_fraction": dev_fraction,
        "dev": sorted(ids[:n_dev]),
        "test": sorted(ids[n_dev:]),
    }


def load_split(name: str) -> pd.DataFrame:
    """Queries (with qrels) belonging to the "dev" or "test" split.

    Raises:
        FileNotFoundError: If the split has not been created (run `python -m eval.split`).
    """
    path = SPLITS_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `uv run python -m eval.split`.")
    ids = set(json.loads(path.read_text())["query_ids"])
    df = load_queries()
    return df[df["query_id"].isin(ids)].reset_index(drop=True)


def main() -> None:
    """Create the split files, or verify that existing ones match the seed."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    split = make_split(load_queries()["query_id"].tolist())
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("dev", "test"):
        path = SPLITS_DIR / f"{name}.json"
        payload = {
            "split": name,
            "seed": split["seed"],
            "dev_fraction": split["dev_fraction"],
            "size": len(split[name]),
            "query_ids": split[name],
        }
        if path.exists():
            if json.loads(path.read_text())["query_ids"] != split[name]:
                raise RuntimeError(f"{path} differs from the seeded split; not overwriting it.")
            logger.info("%s split already exists and matches (%d queries)", name, len(split[name]))
            continue
        path.write_text(json.dumps(payload, indent=1) + "\n")
        logger.info("Wrote %s (%d queries)", path, len(split[name]))


if __name__ == "__main__":
    main()
