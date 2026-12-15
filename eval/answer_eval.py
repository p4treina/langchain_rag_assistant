"""Answer quality: generate answers for a split and grade them with an LLM judge.

Usage: `uv run python -m eval.answer_eval --split dev [--tag v1]`
Writes `results/answers_<split>[_<tag>].json` with config, aggregate scores and, per query,
the generated answer, citations, retrieved doc_ids, LLM usage and the judge's verdicts.

The generator sees only the question (title + body). The judge sees the question, the
reference answer and the nugget texts, and grades each nugget plus an overall 1-5 score in
one call per query. Per PLAN step 18 the judge is the generator's own model
(`config.ANSWER_JUDGE_ROLE`), so self-preference bias is a known limitation.
"""

import argparse
import json
import logging
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

from eval.split import load_split
from rag import config, generate, llm

logger = logging.getLogger(__name__)

RESULTS_DIR = config.PROJECT_ROOT / "results"
VERDICTS = ("covered", "partial", "missing", "contradicted")

JUDGE_SYSTEM_PROMPT = """\
You are a strict grader of answers to developer questions about LangChain and its ecosystem. \
You get a question, a reference answer written by an expert, a numbered list of nuggets \
(the essential points of a good answer) and a candidate answer. Ignore citation markers \
like [some/doc_id] in the candidate. Judge content only, not style or length.

For EACH nugget, choose exactly one verdict:
- "covered": the candidate states this fact or gives an equivalent instruction, specific \
enough to act on.
- "partial": the candidate touches the point but is vague, incomplete, or only implies it.
- "missing": the candidate does not address it.
- "contradicted": the candidate asserts something that directly conflicts with the nugget.
Mentioning the topic is NOT enough for "covered".

Then give an overall score from 1 to 5, using the reference answer for correctness:
5: all essential points covered, no contradictions; a user could solve the problem with \
this answer.
4: correct, with minor omissions or vagueness.
3: partly correct; some essential points covered, others missing or vague.
2: mostly missing or wrong, with some relevant content.
1: wrong, contradicts the reference, off-topic, or no real attempt.

Reply with ONE JSON object and nothing else, with one entry per nugget number:
{"nuggets": [{"n": 1, "verdict": "covered"}, ...], "score": 4, \
"rationale": "<one or two sentences>"}"""

JUDGE_REPAIR_PROMPT = """\
Your previous reply could not be used: {error}
Reply again with ONLY the JSON object {{"nuggets": [{{"n": 1, "verdict": "..."}}, ...], \
"score": <1-5>, "rationale": "..."}}, with exactly one entry per nugget, and no other text."""


class NuggetVerdict(BaseModel):
    """The judge's verdict for one numbered nugget."""

    n: int
    verdict: Literal["covered", "partial", "missing", "contradicted"]


class Judgment(BaseModel):
    """The JSON object the judge must return."""

    nuggets: list[NuggetVerdict]
    score: Literal[1, 2, 3, 4, 5]
    rationale: str = ""


def build_judge_messages(
    question: str, reference: str, nuggets: list[str], candidate: str
) -> list[dict]:
    """Chat messages for the judge: rubric, then question, reference, nuggets and candidate."""
    numbered = "\n".join(f"{i}. {text.strip()}" for i, text in enumerate(nuggets, 1))
    user = (
        f"Question:\n{question.strip()}\n\n===\n\nReference answer:\n{reference.strip()}"
        f"\n\n===\n\nNuggets:\n{numbered}\n\n===\n\nCandidate answer:\n{candidate.strip()}"
    )
    return [{"role": "system", "content": JUDGE_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_judgment(text: str, n_nuggets: int) -> Judgment:
    """Parse a judge reply and check it has exactly one verdict per nugget 1..n.

    Raises:
        ValueError: If the reply is not valid JSON of the expected shape, or the nugget
            numbers do not match.
    """
    judgment = llm.parse_json(text, Judgment)
    numbers = [v.n for v in judgment.nuggets]
    if sorted(numbers) != list(range(1, n_nuggets + 1)):
        raise ValueError(f"expected one verdict for each nugget 1..{n_nuggets}, got {numbers}")
    judgment.nuggets.sort(key=lambda v: v.n)
    return judgment


def coverage(verdicts: list[str]) -> dict[str, float]:
    """Nugget coverage for one answer.

    Returns:
        "coverage": covered = 1, partial = 0.5, else 0, averaged over nuggets;
        "coverage_strict": fraction of nuggets fully covered.
    """
    if not verdicts:
        return {"coverage": 0.0, "coverage_strict": 0.0}
    counts = Counter(verdicts)
    return {
        "coverage": (counts["covered"] + 0.5 * counts["partial"]) / len(verdicts),
        "coverage_strict": counts["covered"] / len(verdicts),
    }


def judge(
    question: str, reference: str, nuggets: list[str], candidate: str
) -> tuple[Judgment | None, list[llm.LLMResponse], str | None]:
    """Grade a candidate answer, with one repair retry on an unusable reply.

    Returns:
        (judgment or None on a judge format error, LLM calls made, last parse error).
    """
    base = build_judge_messages(question, reference, nuggets, candidate)
    messages = base
    calls: list[llm.LLMResponse] = []
    error = None
    for attempt in range(2):
        resp = llm.chat(config.ANSWER_JUDGE_ROLE, messages, temperature=config.JUDGE_TEMPERATURE)
        calls.append(resp)
        try:
            return parse_judgment(resp.text, len(nuggets)), calls, error
        except ValueError as err:
            error = str(err)[:300]
            logger.warning("Unusable judge reply (attempt %d/2): %s", attempt + 1, error)
            messages = [
                *base,
                {"role": "assistant", "content": resp.text},
                {"role": "user", "content": JUDGE_REPAIR_PROMPT.format(error=err)},
            ]
    return None, calls, error


def _usage(calls: list[llm.LLMResponse]) -> dict:
    return {
        "n_calls": len(calls),
        "live_calls": sum(not c.cached for c in calls),
        "prompt_tokens": sum(c.prompt_tokens or 0 for c in calls),
        "completion_tokens": sum(c.completion_tokens or 0 for c in calls),
        "latency_s": round(sum(c.latency_s for c in calls), 3),
        "models": sorted({c.model for c in calls}),
    }


def evaluate_query(q: pd.Series) -> dict:
    """Generate and judge the answer for one query row of the split."""
    question = f"{q.query_title}\n\n{q.query_text}"
    result = generate.answer(question)
    nuggets = [n["text"] for n in q.nuggets]

    if result.abstained:
        # Nothing to grade; the gate's canned reply covers no nugget by definition.
        judgment, judge_calls, judge_error = None, [], None
        verdicts, score = ["missing"] * len(nuggets), 1
    else:
        judgment, judge_calls, judge_error = judge(question, q.answer_text, nuggets, result.answer)
        verdicts = [v.verdict for v in judgment.nuggets] if judgment else []
        score = judgment.score if judgment else None

    return {
        "query_id": q.query_id,
        "answer": result.answer,
        "cited_ids": result.cited_ids,
        "invalid_cited_ids": result.invalid_cited_ids,
        "sufficient": result.sufficient,
        "abstained": result.abstained,
        "format_error": result.format_error,
        "retrieved_ids": [d.metadata["doc_id"] for d in result.docs],
        "top_rerank_score": result.top_rerank_score,
        "query_source": result.queries.source if result.queries else None,
        "retrieval_s": result.retrieval_s,
        "gen_usage": _usage(result.llm_calls),
        "judge_error": judge_error if judgment is None and not result.abstained else None,
        "judge_usage": _usage(judge_calls),
        "nuggets": [
            {"id": n["_id"], "text": n["text"], "verdict": v}
            for n, v in zip(q.nuggets, verdicts, strict=False)
        ],
        "score": score,
        "rationale": judgment.rationale if judgment else None,
        **(coverage(verdicts) if verdicts else {"coverage": None, "coverage_strict": None}),
    }


def aggregate(rows: list[dict]) -> dict:
    """Split-level means and counts over the per-query rows (judge errors excluded)."""
    df = pd.DataFrame(rows)
    judged = df[df["score"].notna()]
    verdicts = Counter(n["verdict"] for nuggets in judged["nuggets"] for n in nuggets)
    n_verdicts = sum(verdicts.values())
    gen_tokens = df["gen_usage"].apply(lambda u: u["prompt_tokens"] + u["completion_tokens"])
    gen_latency = df["gen_usage"].apply(lambda u: u["latency_s"])
    return {
        "n_queries": len(df),
        "n_judged": len(judged),
        "judge_errors": int(df["judge_error"].notna().sum()),
        "format_errors": int(df["format_error"].sum()),
        "abstained": int(df["abstained"].sum()),
        "insufficient": int((~df["sufficient"] & ~df["abstained"]).sum()),
        "score_mean": round(float(judged["score"].mean()), 3),
        "score_distribution": {
            int(k): int(v) for k, v in judged["score"].value_counts().sort_index().items()
        },
        "coverage_mean": round(float(judged["coverage"].mean()), 4),
        "coverage_strict_mean": round(float(judged["coverage_strict"].mean()), 4),
        "verdict_share": {v: round(verdicts[v] / n_verdicts, 4) for v in VERDICTS}
        if n_verdicts
        else {},
        "invalid_citation_queries": int(df["invalid_cited_ids"].apply(bool).sum()),
        "gen_tokens_mean": round(float(gen_tokens.mean()), 1),
        "gen_latency_s_mean": round(float(gen_latency.mean()), 3),
        "retrieval_s_mean": round(float(df["retrieval_s"].mean()), 3),
    }


def answers_path(split: str, tag: str = "") -> Path:
    """Results file of this eval, `results/answers_<split>[_<tag>].json`."""
    return RESULTS_DIR / f"answers_{split}{'_' + tag if tag else ''}.json"


def load_answers(split: str, tag: str = "") -> dict:
    """Load a saved answer-eval results document (input to the citation/abstention evals).

    Raises:
        FileNotFoundError: If the answer eval has not been run for this split/tag.
    """
    path = answers_path(split, tag)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `uv run python -m eval.answer_eval`.")
    return json.loads(path.read_text())


def run(split: str, limit: int | None = None) -> dict:
    """Generate and judge answers for a split (optionally only the first `limit` queries)."""
    queries = load_split(split)
    if limit is not None:
        queries = queries.head(limit)
    rows = [
        evaluate_query(q)
        for _, q in tqdm(queries.iterrows(), total=len(queries), desc=f"answers ({split})")
    ]
    return {
        "split": split,
        "n_queries": len(queries),
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {
            "gen_model": config.llm_settings("gen").model,
            "judge_role": config.ANSWER_JUDGE_ROLE,
            "judge_model": config.llm_settings(config.ANSWER_JUDGE_ROLE).model,
            "judge_temperature": config.JUDGE_TEMPERATURE,
            "embed_model": config.EMBED_MODEL,
            "use_query_cleaning": config.USE_QUERY_CLEANING,
            "use_rerank": config.USE_RERANK,
            "top_n": config.TOP_N,
            "abstain_threshold": config.ABSTAIN_RERANK_THRESHOLD,
            "gen_question_max_chars": config.GEN_QUESTION_MAX_CHARS,
        },
        "aggregate": aggregate(rows),
        "per_query": rows,
    }


def main() -> None:
    """CLI entry: generate and judge answers, print the summary and save the JSON results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--tag", default="", help="suffix for the results file, e.g. v1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(name)s %(message)s")

    results = run(args.split)
    RESULTS_DIR.mkdir(exist_ok=True)
    path = answers_path(args.split, args.tag)
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    print(f"\nAnswer quality on {args.split} ({results['n_queries']} queries):\n")
    for key, value in results["aggregate"].items():
        print(f"  {key}: {value}")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
