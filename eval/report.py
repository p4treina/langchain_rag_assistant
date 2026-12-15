"""Aggregate results/*.json into results/report.md.

Usage: `uv run python -m eval.report`. Reads only saved results files (no LLM calls, no index),
so the report can be rebuilt on a fresh clone. Missing results files are skipped.
"""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from eval.answer_eval import RESULTS_DIR

logger = logging.getLogger(__name__)

REPORT_PATH = RESULTS_DIR / "report.md"
# (results file stem, label) for the retrieval runs, in report order.
RETRIEVAL_RUNS = [
    ("retrieval_dev_v1", "dev v1 (raw query)"),
    ("retrieval_dev_v2", "dev v2 (query cleaning)"),
    ("retrieval_test", "test (query cleaning)"),
]
RETRIEVAL_METRICS = ["recall@5", "recall@10", "recall@50", "ndcg@10", "mrr", "latency_s_mean"]
SPLITS = ["dev", "test"]


def _load(stem: str, results_dir: Path) -> dict | None:
    path = results_dir / f"{stem}.json"
    if not path.exists():
        logger.warning("%s not found; skipping it in the report", path)
        return None
    return json.loads(path.read_text())


def _fmt(value: float | int | None, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Render a markdown table.

    Args:
        header: Column names.
        rows: Cell strings, one list per row, same length as `header`.

    Returns:
        The table as markdown lines.
    """
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def score_by_refusal(per_query: list[dict]) -> dict[str, tuple[int, float | None]]:
    """Mean judge score split by whether the model answered or refused.

    The judge scores grounded refusals as 1, so the overall mean mixes retrieval misses,
    abstention and answer quality; this split separates them.

    Returns:
        {"answered": (n, mean score), "refused": (n, mean score)}; mean is None when n is 0.
    """
    groups: dict[str, list[int]] = {"answered": [], "refused": []}
    for row in per_query:
        if row["score"] is None:
            continue
        refused = row["abstained"] or not row["sufficient"]
        groups["refused" if refused else "answered"].append(row["score"])
    return {k: (len(v), sum(v) / len(v) if v else None) for k, v in groups.items()}


def retrieval_section(results_dir: Path) -> list[str]:
    """Retrieval ablation tables, one per run."""
    lines = ["## Retrieval", ""]
    for stem, label in RETRIEVAL_RUNS:
        doc = _load(stem, results_dir)
        if doc is None:
            continue
        lines += [f"### {label}, {doc['n_queries']} queries (`{stem}.json`)", ""]
        rows = [
            [name] + [_fmt(agg.get(m)) for m in RETRIEVAL_METRICS]
            for name, agg in doc["aggregate"].items()
        ]
        lines += table(["config"] + RETRIEVAL_METRICS, rows) + [""]
        cleaning = doc.get("query_cleaning")
        if cleaning:
            lines += [
                f"Query cleaning: sources {cleaning['sources']}, model(s) {cleaning['models']}, "
                f"{_fmt(cleaning['prompt_tokens_mean'], 1)} prompt tokens and "
                f"{_fmt(cleaning['latency_s_mean'], 2)} s per call (mean).",
                "",
            ]
    return lines


def answers_section(results_dir: Path) -> list[str]:
    """Answer quality, citation and abstention metrics, dev vs test side by side."""
    docs = {
        s: {
            "answers": _load(f"answers_{s}", results_dir),
            "citations": _load(f"citations_{s}", results_dir),
            "abstention": _load(f"abstention_{s}", results_dir),
        }
        for s in SPLITS
    }
    splits = [s for s in SPLITS if docs[s]["answers"] is not None]
    if not splits:
        return []

    def row(label: str, get) -> list[str]:
        cells = []
        for s in splits:
            try:
                cells.append(get(s, docs[s]))
            except (KeyError, TypeError):  # results file missing for this split
                cells.append("-")
        return [label] + cells

    def ans(s: str, d: dict) -> dict:
        return d["answers"]["aggregate"]

    def by_refusal(s: str, d: dict, group: str) -> str:
        n, mean = score_by_refusal(d["answers"]["per_query"])[group]
        return f"{_fmt(mean, 2)} (n={n})"

    rows = [
        row("queries", lambda s, d: str(ans(s, d)["n_queries"])),
        row("answer score mean (1-5)", lambda s, d: _fmt(ans(s, d)["score_mean"], 2)),
        row("score, answered", lambda s, d: by_refusal(s, d, "answered")),
        row("score, refused", lambda s, d: by_refusal(s, d, "refused")),
        row(
            "score distribution 1/2/3/4/5",
            lambda s, d: " / ".join(
                str(ans(s, d)["score_distribution"].get(str(k), 0)) for k in range(1, 6)
            ),
        ),
        row("nugget coverage (partial = 0.5)", lambda s, d: _fmt(ans(s, d)["coverage_mean"])),
        row("nugget coverage (strict)", lambda s, d: _fmt(ans(s, d)["coverage_strict_mean"])),
        row(
            "nugget verdicts covered/partial/missing/contradicted",
            lambda s, d: " / ".join(_pct(v) for v in ans(s, d)["verdict_share"].values()),
        ),
        row("format errors", lambda s, d: str(ans(s, d)["format_errors"])),
        row("judge errors", lambda s, d: str(ans(s, d)["judge_errors"])),
        row(
            "cited IDs in retrieved set",
            lambda s, d: _pct(d["citations"]["aggregate"]["cited_in_retrieved"]),
        ),
        row(
            "cited IDs in qrels",
            lambda s, d: _pct(d["citations"]["aggregate"]["cited_in_qrels"]),
        ),
        row(
            "citations per answer",
            lambda s, d: _fmt(d["citations"]["aggregate"]["citations_per_answer"], 2),
        ),
        row(
            "answers citing a qrels doc / with a qrels doc retrieved",
            lambda s, d: (
                f"{d['citations']['aggregate']['answers_citing_a_relevant_doc']} / "
                f"{d['citations']['aggregate']['answers_with_relevant_doc_retrieved']}"
            ),
        ),
        row(
            "refused on real queries",
            lambda s, d: _pct(d["abstention"]["aggregate"][f"false_refusals_{s}"]["refusal_rate"]),
        ),
        row(
            "refused on unanswerable set",
            lambda s, d: (
                f"{_pct(d['abstention']['aggregate']['unanswerable']['refusal_rate'])} "
                f"(n={d['abstention']['aggregate']['unanswerable']['n']})"
            ),
        ),
        row(
            "abstention gate fired (real queries)",
            lambda s, d: str(ans(s, d)["abstained"]),
        ),
    ]
    lines = ["## Answers, citations, abstention", ""]
    lines += table(["metric"] + splits, rows) + [""]

    first = docs[splits[0]]
    if first["abstention"] is not None:
        by_cat = first["abstention"]["aggregate"]["unanswerable_by_category"]
        lines += ["### Unanswerable set by category", ""]
        cat_rows = [[c, str(v["n"]), str(v["refused"])] for c, v in by_cat.items()]
        lines += table(["category", "n", "refused"], cat_rows) + [""]
    return lines


def cost_section(results_dir: Path) -> list[str]:
    """Tokens and latency per query of the answer eval."""
    rows = []
    for s in SPLITS:
        doc = _load(f"answers_{s}", results_dir)
        if doc is None:
            continue
        agg = doc["aggregate"]
        judge_tokens = [
            r["judge_usage"]["prompt_tokens"] + r["judge_usage"]["completion_tokens"]
            for r in doc["per_query"]
        ]
        rows.append(
            [
                s,
                _fmt(agg["retrieval_s_mean"], 2),
                _fmt(agg["gen_tokens_mean"], 0),
                _fmt(agg["gen_latency_s_mean"], 2),
                _fmt(sum(judge_tokens) / len(judge_tokens), 0),
            ]
        )
    if not rows:
        return []
    header = [
        "split",
        "retrieval wall s",
        "gen tokens (cleaning + answer)",
        "gen LLM s (cleaning + answer)",
        "judge tokens",
    ]
    return [
        "## Cost and latency per query (means)",
        "",
        "Retrieval wall time includes query cleaning, which was mostly a cache hit from the",
        "retrieval eval. LLM seconds exclude rate-limiter waits; cached calls keep their original",
        "latency. Generator tokens count query cleaning + answer (plus a repair call if any).",
        "",
        *table(header, rows),
        "",
    ]


def config_section(results_dir: Path) -> list[str]:
    """Models and run dates as recorded in the results files."""
    lines = ["## Runs", ""]
    rows = []
    for s in SPLITS:
        doc = _load(f"answers_{s}", results_dir)
        if doc is None:
            continue
        c = doc["config"]
        rows.append([s, c["gen_model"], c["judge_model"], c["embed_model"], doc["run_at"]])
    lines += table(["split", "generator", "judge", "embedder", "answers run at (UTC)"], rows)
    return lines + [""]


def build_report(results_dir: Path = RESULTS_DIR) -> str:
    """Build the markdown report from the results files in `results_dir`."""
    lines = [
        "# Evaluation report",
        "",
        f"Generated by `eval/report.py` on {datetime.now(UTC).date().isoformat()} from "
        "`results/*.json`. See the README for the discussion.",
        "",
    ]
    lines += config_section(results_dir)
    lines += retrieval_section(results_dir)
    lines += answers_section(results_dir)
    lines += cost_section(results_dir)
    return "\n".join(lines)


def main() -> None:
    """Write results/report.md."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    REPORT_PATH.write_text(build_report())
    logger.info("wrote %s", REPORT_PATH)


if __name__ == "__main__":
    main()
