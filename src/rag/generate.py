"""Retrieve, prompt and parse a structured answer."""

import logging
import time
from dataclasses import dataclass, field

from langchain_core.documents import Document
from pydantic import BaseModel

from rag import config, llm, prompts, query_clean, retrieval

logger = logging.getLogger(__name__)


class ModelAnswer(BaseModel):
    """The JSON object the generator must return."""

    answer: str
    cited_ids: list[str]
    sufficient: bool


@dataclass
class Result:
    """Everything produced for one question (used by the CLI and the evals)."""

    question: str
    answer: str
    cited_ids: list[str] = field(default_factory=list)  # valid: subset of retrieved doc_ids
    invalid_cited_ids: list[str] = field(default_factory=list)  # dropped citation errors
    sufficient: bool = False
    abstained: bool = False  # gate fired: generator not called
    format_error: bool = False  # still not valid JSON after one repair retry
    docs: list[Document] = field(default_factory=list)
    top_rerank_score: float | None = None
    queries: query_clean.SearchQueries | None = None  # what was sent to dense / BM25
    llm_calls: list[llm.LLMResponse] = field(default_factory=list)  # cleaning + generation
    retrieval_s: float = 0.0


def parse_answer(text: str) -> ModelAnswer:
    """Parse the generator reply tolerantly (see `llm.parse_json`).

    Raises:
        ValueError: If no valid JSON object matching `ModelAnswer` can be extracted.
    """
    return llm.parse_json(text, ModelAnswer)


def validate_citations(cited_ids: list[str], retrieved_ids: list[str]) -> tuple[list, list]:
    """Split cited IDs into (valid, invalid) against the retrieved doc_ids, deduplicated."""
    allowed = set(retrieved_ids)
    valid, invalid = [], []
    for cid in dict.fromkeys(c.strip() for c in cited_ids):
        (valid if cid in allowed else invalid).append(cid)
    return valid, invalid


def should_abstain(top_rerank_score: float | None, threshold: float) -> bool:
    """Abstention gate: True when the best rerank score is below the threshold.

    No reranker score (reranking disabled or nothing retrieved) also abstains when there
    are no documents; with documents but no rerank score the gate cannot judge, so it passes.
    """
    return top_rerank_score is not None and top_rerank_score < threshold


def _generate(question: str, docs: list[Document], result: Result) -> None:
    messages = prompts.build_messages(question, docs)
    for attempt in range(2):
        resp = llm.chat("gen", messages)
        result.llm_calls.append(resp)
        try:
            parsed = parse_answer(resp.text)
        except ValueError as err:
            if attempt == 0:
                logger.warning("Unparseable answer (%s); retrying with a repair prompt", err)
                messages = [
                    *messages,
                    {"role": "assistant", "content": resp.text},
                    {"role": "user", "content": prompts.REPAIR_PROMPT.format(error=err)},
                ]
                continue
            result.format_error = True
            result.answer = resp.text
            return
        retrieved = [d.metadata["doc_id"] for d in docs]
        result.cited_ids, result.invalid_cited_ids = validate_citations(parsed.cited_ids, retrieved)
        result.answer = parsed.answer
        result.sufficient = parsed.sufficient
        return


def answer(
    question: str,
    use_query_cleaning: bool = config.USE_QUERY_CLEANING,
    threshold: float = config.ABSTAIN_RERANK_THRESHOLD,
    top_n: int = config.TOP_N,
) -> Result:
    """Answer a question from the corpus with citations, or abstain.

    Args:
        question: Full question (title + body for SO-style questions). The query cleaner
            sees all of it; the generator sees it truncated to GEN_QUESTION_MAX_CHARS.
        use_query_cleaning: Build the search queries with the LLM query cleaner.
        threshold: Abstention threshold on the top rerank score (only applies when
            reranking is on).
        top_n: Number of chunks passed to the generator.

    Returns:
        The answer with validated citations, retrieved docs, search queries and LLM usage.
    """
    t = time.perf_counter()
    queries = (
        query_clean.clean_query(question)
        if use_query_cleaning
        else query_clean.raw_queries(question)
    )
    docs = retrieval.retrieve(queries.dense, top_n=top_n, bm25_query=queries.bm25)
    question = question.strip()[: config.GEN_QUESTION_MAX_CHARS]
    result = Result(question=question, answer="", docs=docs, queries=queries)
    if queries.llm_call is not None:
        result.llm_calls.append(queries.llm_call)
    result.retrieval_s = round(time.perf_counter() - t, 3)
    result.top_rerank_score = docs[0].metadata["rerank_score"] if docs else None

    if not docs or should_abstain(result.top_rerank_score, threshold):
        result.abstained = True
        result.answer = config.ABSTAIN_MESSAGE
        return result
    _generate(question, docs, result)
    return result
