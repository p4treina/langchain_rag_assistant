"""Citation quality from code checks on the saved answers (no LLM calls).

Usage: `uv run python -m eval.citation_eval --split dev [--tag v1]`
Reads `results/answers_<split>[_<tag>].json` (run `eval.answer_eval` first) and writes
`results/citations_<split>[_<tag>].json`.

Checks, all at the doc_id level:
- validity: cited IDs that were in the retrieved set (cited ⊆ retrieved). Invalid IDs are
  already dropped by `generate.validate_citations`; this measures how often that happens.
- relevance: valid cited IDs that are in the query's qrels (cited ∩ qrels). The qrels are
  incomplete, so this is a lower bound on citation relevance.
"""

import argparse
import json
import logging
from datetime import UTC, datetime

from eval.answer_eval import RESULTS_DIR, load_answers
from eval.split import load_split

logger = logging.getLogger(__name__)


def citation_checks(
    cited: list[str], invalid: list[str], retrieved: list[str], qrels: set[str]
) -> dict:
    """Code checks for one answer.

    Args:
        cited: Valid cited doc_ids (already a subset of `retrieved`).
        invalid: Cited doc_ids that were not retrieved (dropped by the generator code).
        retrieved: doc_ids passed to the generator.
        qrels: Relevant doc_ids for the query.

    Returns:
        Counts per query; rates are aggregated over all citations in `aggregate`.
    """
    return {
        "n_cited": len(cited) + len(invalid),
        "n_valid": len(cited),
        "n_invalid": len(invalid),
        "n_cited_relevant": len(set(cited) & qrels),
        "n_retrieved_relevant": len(set(retrieved) & qrels),
        "cited_relevant_ids": sorted(set(cited) & qrels),
    }


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def aggregate(rows: list[dict]) -> dict:
    """Split-level citation rates (micro-averaged over citations) and query counts."""
    answered = [r for r in rows if not r["abstained"] and not r["format_error"]]
    n_cited = sum(r["n_cited"] for r in answered)
    n_valid = sum(r["n_valid"] for r in answered)
    return {
        "n_queries": len(rows),
        "n_answered": len(answered),
        "n_citations": n_cited,
        "citations_per_answer": _rate(n_cited, len(answered)),
        "cited_in_retrieved": _rate(n_valid, n_cited),
        "cited_in_qrels": _rate(sum(r["n_cited_relevant"] for r in answered), n_valid),
        "answers_without_citations": sum(r["n_valid"] == 0 for r in answered),
        "answers_with_invalid_citation": sum(r["n_invalid"] > 0 for r in answered),
        "answers_citing_a_relevant_doc": sum(r["n_cited_relevant"] > 0 for r in answered),
        # Upper bound for the line above: a relevant doc was in the context at all.
        "answers_with_relevant_doc_retrieved": sum(r["n_retrieved_relevant"] > 0 for r in answered),
    }


def run(split: str, tag: str = "") -> dict:
    """Run the citation checks over a split's saved answers."""
    answers = load_answers(split, tag)
    queries = load_split(split)
    qrels = dict(zip(queries["query_id"], queries["qrels"], strict=True))
    rows = [
        {
            "query_id": a["query_id"],
            "abstained": a["abstained"],
            "format_error": a["format_error"],
            **citation_checks(
                a["cited_ids"], a["invalid_cited_ids"], a["retrieved_ids"], qrels[a["query_id"]]
            ),
            "invalid_cited_ids": a["invalid_cited_ids"],
        }
        for a in answers["per_query"]
    ]
    return {
        "split": split,
        "answers_run_at": answers["run_at"],
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "aggregate": aggregate(rows),
        "per_query": rows,
    }


def main() -> None:
    """CLI entry: run the checks, print the summary and save the JSON results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--tag", default="", help="tag of the answers file, e.g. v1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(name)s %(message)s")

    results = run(args.split, args.tag)
    path = RESULTS_DIR / f"citations_{args.split}{'_' + args.tag if args.tag else ''}.json"
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    print(f"\nCitation checks on {args.split}:\n")
    for key, value in results["aggregate"].items():
        print(f"  {key}: {value}")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
