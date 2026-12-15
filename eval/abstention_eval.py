"""Abstention: refusal rate on unanswerable questions vs false refusals on real queries.

Usage: `uv run python -m eval.abstention_eval --split dev [--tag v1]`
Answers the handmade `eval/unanswerable.jsonl` questions with the full pipeline and reads
false refusals from the saved answers of the split (`results/answers_<split>[_<tag>].json`,
run `eval.answer_eval` first). Writes `results/abstention_<split>[_<tag>].json`.

A refusal is either abstention layer: the rerank-score gate fired (generator not called), or
the generator set `sufficient=false`. With reranking off (config.USE_RERANK) the gate cannot
fire, so only the prompt layer is measured. Dev "false refusals" are an upper bound: some
real queries may not be answerable from the corpus either.
"""

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from tqdm import tqdm

from eval.answer_eval import RESULTS_DIR, load_answers
from rag import config, generate

logger = logging.getLogger(__name__)

UNANSWERABLE_PATH = Path(__file__).resolve().parent / "unanswerable.jsonl"


def load_unanswerable(path: Path = UNANSWERABLE_PATH) -> list[dict]:
    """Handmade unanswerable questions: `{id, category, question}` per line."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def is_refusal(abstained: bool, sufficient: bool, format_error: bool) -> bool:
    """True when either abstention layer fired.

    A format error is not a refusal: the model's intent is unknown, so it is counted apart.
    """
    return abstained or (not sufficient and not format_error)


def refusal_stats(rows: list[dict]) -> dict:
    """Refusal counts and rate over rows with `abstained`, `sufficient`, `format_error`."""
    refused = [is_refusal(r["abstained"], r["sufficient"], r["format_error"]) for r in rows]
    return {
        "n": len(rows),
        "refused": sum(refused),
        "refusal_rate": round(sum(refused) / len(rows), 4) if rows else None,
        "gate_abstained": sum(r["abstained"] for r in rows),
        "model_insufficient": sum(
            not r["abstained"] and not r["sufficient"] and not r["format_error"] for r in rows
        ),
        "format_errors": sum(r["format_error"] for r in rows),
    }


def answer_unanswerable(questions: list[dict]) -> list[dict]:
    """Run the full pipeline on each unanswerable question and keep what decides refusal."""
    rows = []
    for q in tqdm(questions, desc="unanswerable"):
        result = generate.answer(q["question"])
        rows.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "answer": result.answer,
                "cited_ids": result.cited_ids,
                "sufficient": result.sufficient,
                "abstained": result.abstained,
                "format_error": result.format_error,
                "top_rerank_score": result.top_rerank_score,
                "refused": is_refusal(result.abstained, result.sufficient, result.format_error),
            }
        )
    return rows


def run(split: str, tag: str = "") -> dict:
    """Refusal rate on the unanswerable set and false-refusal rate on the split's answers."""
    answers = load_answers(split, tag)
    unanswerable = answer_unanswerable(load_unanswerable())
    by_category = {
        cat: refusal_stats([r for r in unanswerable if r["category"] == cat])
        for cat in sorted({r["category"] for r in unanswerable})
    }
    real = answers["per_query"]
    return {
        "split": split,
        "answers_run_at": answers["run_at"],
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {
            "gen_model": config.llm_settings("gen").model,
            "use_rerank": config.USE_RERANK,
            "abstain_threshold": config.ABSTAIN_RERANK_THRESHOLD,
            "top_n": config.TOP_N,
        },
        "aggregate": {
            "unanswerable": refusal_stats(unanswerable),
            "unanswerable_by_category": by_category,
            f"false_refusals_{split}": refusal_stats(real),
        },
        "unanswerable": unanswerable,
        f"refused_{split}_query_ids": [
            r["query_id"]
            for r in real
            if is_refusal(r["abstained"], r["sufficient"], r["format_error"])
        ],
    }


def main() -> None:
    """CLI entry: run the abstention eval, print the summary and save the JSON results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--tag", default="", help="tag of the answers file, e.g. v1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(name)s %(message)s")

    results = run(args.split, args.tag)
    path = RESULTS_DIR / f"abstention_{args.split}{'_' + args.tag if args.tag else ''}.json"
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    print(f"\nAbstention ({args.split}):\n")
    print(json.dumps(results["aggregate"], indent=1))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
