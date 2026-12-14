import httpx2
import openai
import pytest

from rag import config, llm, query_clean

GOOD = '{"intent": "Load JSON", "key_terms": ["JSONLoader"], "rewritten_query": "load JSON"}'


def _count_words(text: str) -> int:
    return len(text.split())


def _reply(text: str) -> llm.LLMResponse:
    return llm.LLMResponse(text, "m", 1, 1, 0.1)


def _api_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=httpx2.Request("POST", "https://x.test"))


class ScriptedChat:
    """Fake llm.chat that plays back replies/exceptions and records the messages sent."""

    def __init__(self, script: list) -> None:
        self.script = script
        self.sent: list[list[dict]] = []

    def __call__(self, role: str, messages: list[dict], **kwargs: object) -> llm.LLMResponse:
        self.sent.append(messages)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return _reply(item)


@pytest.fixture(autouse=True)
def _offline_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(query_clean.embeddings, "count_tokens", _count_words)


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


def test_clean_query_success_first_try(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = (
        '```json\n{"intent": "Load JSON", "key_terms": ["JSONLoader", "JSONLoader", " "], '
        '"rewritten_query": "load a JSON file with JSONLoader"}\n```'
    )
    monkeypatch.setattr(query_clean.llm, "chat", ScriptedChat([reply]))
    q = query_clean.clean_query("How do I load JSON?\n\nTraceback ...")
    assert (q.source, q.attempts, q.error) == ("llm", 1, None)
    assert q.key_terms == ["JSONLoader"]
    assert q.dense == "load a JSON file with JSONLoader"
    assert q.bm25.startswith("How do I load JSON?") and q.bm25.endswith("JSONLoader")
    assert len(q.llm_calls) == 1


def test_invalid_json_is_retried_with_a_repair_message(monkeypatch: pytest.MonkeyPatch) -> None:
    chat = ScriptedChat(["not json", GOOD])
    monkeypatch.setattr(query_clean.llm, "chat", chat)
    q = query_clean.clean_query("How do I load JSON?")
    assert (q.source, q.attempts) == ("llm", 2) and q.error.startswith("ValueError")
    # the retry is a different request (else the disk cache would replay the bad reply)
    assert chat.sent[1][:2] == chat.sent[0] and chat.sent[1][2]["content"] == "not json"
    assert "could not be used" in chat.sent[1][3]["content"]
    assert len(q.llm_calls) == 2


def test_api_error_is_retried_with_the_same_request(monkeypatch: pytest.MonkeyPatch) -> None:
    # Needs QUERY_CLEAN_RETRIES >= 1; running out of retries is covered by the fallback test.
    chat = ScriptedChat([_api_error(), GOOD])
    monkeypatch.setattr(query_clean.llm, "chat", chat)
    q = query_clean.clean_query("How do I load JSON?")
    assert (q.source, q.attempts) == ("llm", 2) and q.error.startswith("APIConnectionError")
    assert chat.sent[0] == chat.sent[1]
    assert len(q.llm_calls) == 1  # the failed attempt returned no response


@pytest.mark.parametrize(
    "failure",
    [
        "not json",
        '{"intent": "x", "key_terms": [], "rewritten_query": "  "}',
        _api_error(),
    ],
)
def test_falls_back_to_raw_query_after_all_retries(
    monkeypatch: pytest.MonkeyPatch, failure: object
) -> None:
    attempts = 1 + config.QUERY_CLEAN_RETRIES
    chat = ScriptedChat([failure] * attempts)
    monkeypatch.setattr(query_clean.llm, "chat", chat)
    question = "Title\n\n" + "body " * 500
    q = query_clean.clean_query(question)
    assert len(chat.sent) == attempts
    assert (q.source, q.attempts) == ("fallback", attempts) and q.error
    assert q.bm25 == question.strip()
    assert len(q.dense) <= config.QUERY_MAX_CHARS + 1
