"""LLM query cleaning: turn a raw question into separate dense and BM25 search queries."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import openai
from pydantic import BaseModel, field_validator

from rag import config, embeddings, llm, prompts, retrieval

logger = logging.getLogger(__name__)


class CleanedQuery(BaseModel):
    """The JSON object the query cleaner must return."""

    intent: str
    key_terms: list[str]
    rewritten_query: str

    @field_validator("rewritten_query")
    @classmethod
    def _not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("rewritten_query is empty")
        return value.strip()


@dataclass
class SearchQueries:
    """Queries sent to each retriever, plus what the cleaner extracted."""

    dense: str
    bm25: str
    source: str  # "llm" (cleaned), "fallback" (cleaning failed) or "raw" (cleaning off)
    intent: str | None = None
    key_terms: list[str] = field(default_factory=list)
    rewritten_query: str | None = None
    error: str | None = None  # last cleaning error (set on fallback, or if a retry was needed)
    attempts: int = 0  # cleaning calls made (0 when cleaning is off)
    llm_calls: list[llm.LLMResponse] = field(default_factory=list)


def raw_queries(question: str, source: str = "raw") -> SearchQueries:
    """Pre-cleaning behaviour: dense gets the truncated question, BM25 the full question."""
    return SearchQueries(
        dense=retrieval.make_query("", question), bm25=question.strip(), source=source
    )


def dense_query(rewritten: str, key_terms: list[str], count_tokens: Callable[[str], int]) -> str:
    """Rewritten query plus as many key terms as fit in DENSE_QUERY_MAX_TOKENS.

    Terms already contained in the rewritten query are skipped; the rest are appended in
    the cleaner's order until the next one would exceed the budget.
    """
    text = rewritten.strip()
    for term in key_terms:
        if term in text:
            continue
        candidate = f"{text} {term}"
        if count_tokens(candidate) > config.DENSE_QUERY_MAX_TOKENS:
            break
        text = candidate
    return text


def bm25_query(question: str, key_terms: list[str]) -> str:
    """Full raw question with the key terms appended once more, boosting exact matches."""
    return f"{question.strip()}\n{' '.join(key_terms)}".strip()


def _clean_terms(terms: list[str]) -> list[str]:
    unique = dict.fromkeys(t.strip() for t in terms if t and t.strip())
    return list(unique)[: config.QUERY_CLEAN_MAX_KEY_TERMS]


def clean_query(question: str) -> SearchQueries:
    """Clean a raw question with the LLM, retrying, then fall back to the raw queries.

    Up to 1 + QUERY_CLEAN_RETRIES attempts (PLAN step 14). Invalid JSON is retried with a
    repair message (an identical request would just return the cached bad reply); an API
    error that `llm.chat` could not recover from is retried as is. If every attempt fails,
    the raw queries are used so the CLI or an eval run never crashes; the failure is logged
    and recorded in `source`/`error`. Deterministic: temperature 0 and fixed repair prompts.
    """
    base = prompts.build_query_clean_messages(question, config.QUERY_CLEAN_MAX_KEY_TERMS)
    messages = base
    calls: list[llm.LLMResponse] = []
    error: str | None = None
    max_attempts = 1 + config.QUERY_CLEAN_RETRIES
    for attempt in range(1, max_attempts + 1):
        try:
            resp = llm.chat("gen", messages, temperature=config.QUERY_CLEAN_TEMPERATURE)
        except openai.OpenAIError as err:
            error = f"{type(err).__name__}: {str(err)[:300]}"
            logger.warning("Query cleaning attempt %d/%d failed: %s", attempt, max_attempts, error)
            continue
        calls.append(resp)
        try:
            parsed = llm.parse_json(resp.text, CleanedQuery)
        except ValueError as err:
            error = f"ValueError: {str(err)[:300]}"
            logger.warning("Query cleaning attempt %d/%d failed: %s", attempt, max_attempts, error)
            repair = prompts.QUERY_CLEAN_REPAIR_PROMPT.format(error=err)
            messages = [
                *base,
                {"role": "assistant", "content": resp.text},
                {"role": "user", "content": repair},
            ]
            continue
        terms = _clean_terms(parsed.key_terms)
        return SearchQueries(
            dense=dense_query(parsed.rewritten_query, terms, embeddings.count_tokens),
            bm25=bm25_query(question, terms),
            source="llm",
            intent=parsed.intent.strip(),
            key_terms=terms,
            rewritten_query=parsed.rewritten_query,
            error=error,
            attempts=attempt,
            llm_calls=calls,
        )

    logger.warning("Query cleaning failed %d times; using the raw query", max_attempts)
    fallback = raw_queries(question, source="fallback")
    fallback.error, fallback.attempts, fallback.llm_calls = error, max_attempts, calls
    return fallback
