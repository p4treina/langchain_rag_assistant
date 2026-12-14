import pytest
from langchain_core.documents import Document

from rag import generate, llm


def test_parse_answer_strips_fences_and_prose() -> None:
    text = 'Sure!\n```json\n{"answer": "Use X [a]", "cited_ids": ["a"], "sufficient": true}\n```'
    parsed = generate.parse_answer(text)
    assert parsed.answer == "Use X [a]" and parsed.cited_ids == ["a"] and parsed.sufficient


def test_parse_answer_accepts_raw_newlines_in_strings() -> None:
    parsed = generate.parse_answer(
        '{"answer": "line 1\nline 2", "cited_ids": [], "sufficient": false}'
    )
    assert parsed.answer == "line 1\nline 2"


@pytest.mark.parametrize(
    "text",
    ["no json here", '{"answer": "x"}', '{"answer": "x", "cited_ids": [], "sufficient": "maybe"}'],
)
def test_parse_answer_rejects_invalid(text: str) -> None:
    with pytest.raises(ValueError):
        generate.parse_answer(text)


def test_validate_citations_drops_unretrieved_and_duplicates() -> None:
    valid, invalid = generate.validate_citations(["a", "x", "a", " b "], ["a", "b", "c"])
    assert valid == ["a", "b"] and invalid == ["x"]


def test_should_abstain() -> None:
    assert generate.should_abstain(0.2, 0.5)
    assert not generate.should_abstain(0.7, 0.5)
    assert not generate.should_abstain(None, 0.5)


def _docs(score: float) -> list[Document]:
    return [
        Document(id=f"{d}#0", page_content="text", metadata={"doc_id": d, "rerank_score": score})
        for d in ("a", "b")
    ]


def _reply(text: str) -> llm.LLMResponse:
    return llm.LLMResponse(text, "m", 1, 1, 0.1)


def test_answer_abstains_without_calling_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate.retrieval, "retrieve", lambda q, top_n, bm25_query: _docs(0.1))
    monkeypatch.setattr(generate.llm, "chat", lambda *a, **k: pytest.fail("LLM called"))
    result = generate.answer("off-topic?", use_query_cleaning=False, threshold=0.5)
    assert result.abstained and result.llm_calls == []


def test_answer_repairs_once_and_validates_citations(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = iter(
        [
            _reply("not json"),
            _reply('{"answer": "A [a] [zz]", "cited_ids": ["a", "zz"], "sufficient": true}'),
        ]
    )
    monkeypatch.setattr(generate.retrieval, "retrieve", lambda q, top_n, bm25_query: _docs(0.9))
    monkeypatch.setattr(generate.llm, "chat", lambda role, msgs: next(replies))
    result = generate.answer("How?", use_query_cleaning=False, threshold=0.5)
    assert not result.format_error and len(result.llm_calls) == 2
    assert result.cited_ids == ["a"] and result.invalid_cited_ids == ["zz"]


def test_answer_flags_format_error_after_failed_repair(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate.retrieval, "retrieve", lambda q, top_n, bm25_query: _docs(0.9))
    monkeypatch.setattr(generate.llm, "chat", lambda role, msgs: _reply("still not json"))
    result = generate.answer("How?", use_query_cleaning=False, threshold=0.5)
    assert result.format_error and result.answer == "still not json"
