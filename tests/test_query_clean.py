import httpx2
import openai
import pytest

from rag import config, llm, query_clean


def _count_words(text: str) -> int:
    return len(text.split())


def test_dense_query_adds_key_terms_within_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "DENSE_QUERY_MAX_TOKENS", 5)
    terms = ["Chroma", "persist_directory", "OutputParserException", "too_much"]
    # "Chroma" is already in the query; then terms are added until the budget (5 words) is hit
    text = query_clean.dense_query("persist a Chroma store", terms, _count_words)
    assert text == "persist a Chroma store persist_directory"


def test_bm25_query_is_full_question_plus_terms() -> None:
    question = "Title\n\n" + "x " * 2000
    q = query_clean.bm25_query(question, ["JSONLoader", "jq_schema"])
    assert q.startswith(question.strip()) and q.endswith("JSONLoader jq_schema")


def _reply(text: str) -> llm.LLMResponse:
    return llm.LLMResponse(text, "m", 1, 1, 0.1)


def test_clean_query_success(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = (
        '```json\n{"intent": "Load JSON", "key_terms": ["JSONLoader", "JSONLoader", " "], '
        '"rewritten_query": "load a JSON file with JSONLoader"}\n```'
    )
    monkeypatch.setattr(query_clean.llm, "chat", lambda *a, **k: _reply(reply))
    monkeypatch.setattr(query_clean.embeddings, "count_tokens", _count_words)
    q = query_clean.clean_query("How do I load JSON?\n\nTraceback ...")
    assert q.source == "llm" and q.key_terms == ["JSONLoader"]
    assert q.dense == "load a JSON file with JSONLoader"
    assert q.bm25.startswith("How do I load JSON?") and q.bm25.endswith("JSONLoader")
    assert q.llm_call is not None


@pytest.mark.parametrize(
    "failure",
    [
        lambda *a, **k: _reply("not json"),
        lambda *a, **k: _reply('{"intent": "x", "key_terms": [], "rewritten_query": "  "}'),
        lambda *a, **k: (_ for _ in ()).throw(
            openai.APIConnectionError(request=httpx2.Request("POST", "https://x.test"))
        ),
    ],
)
def test_clean_query_falls_back_to_raw_query(monkeypatch: pytest.MonkeyPatch, failure) -> None:
    monkeypatch.setattr(query_clean.llm, "chat", failure)
    question = "Title\n\n" + "body " * 500
    q = query_clean.clean_query(question)
    assert q.source == "fallback" and q.error
    assert q.bm25 == question.strip()
    assert len(q.dense) <= config.QUERY_MAX_CHARS + 1
