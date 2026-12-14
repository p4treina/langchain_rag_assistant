from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest

from rag import config, llm


class FakeCompletions:
    def __init__(self, failures: list[Exception]) -> None:
        self.failures = failures
        self.calls = 0

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))],
            model="fake-model-001",
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
        )


def _status_error(code: int) -> openai.APIStatusError:
    request = httpx2.Request("POST", "https://example.test")
    response = httpx2.Response(code, request=request, headers={"retry-after": "0"})
    cls = openai.RateLimitError if code == 429 else openai.APIStatusError
    return cls("boom", response=response, body=None)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeCompletions:
    settings = config.LLMSettings("gen", "https://example.test", "key", "fake-model", 0.0)
    monkeypatch.setattr(config, "llm_settings", lambda role: settings)
    monkeypatch.setattr(config, "LLM_BACKOFF_BASE_S", 0.0)
    completions = FakeCompletions([])
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setattr(llm, "_client", lambda role: client)
    return completions


def test_second_call_is_served_from_cache(fake: FakeCompletions, tmp_path: Path) -> None:
    msgs = [{"role": "user", "content": "hi"}]
    first = llm.chat("gen", msgs, cache_dir=tmp_path)
    second = llm.chat("gen", msgs, cache_dir=tmp_path)
    assert (first.text, first.cached, second.text, second.cached) == ("hello", False, "hello", True)
    assert second.model == "fake-model-001" and second.prompt_tokens == 10
    assert fake.calls == 1


def test_retries_on_429_and_5xx_then_succeeds(fake: FakeCompletions, tmp_path: Path) -> None:
    fake.failures = [_status_error(429), _status_error(503)]
    assert llm.chat("gen", [{"role": "user", "content": "x"}], cache_dir=tmp_path).text == "hello"
    assert fake.calls == 3


def test_does_not_retry_on_400(fake: FakeCompletions, tmp_path: Path) -> None:
    fake.failures = [_status_error(400)]
    with pytest.raises(openai.APIStatusError):
        llm.chat("gen", [{"role": "user", "content": "x"}], cache_dir=tmp_path)
    assert fake.calls == 1


def test_backoff_grows_and_respects_retry_after() -> None:
    assert llm.backoff_delay(1) < llm.backoff_delay(4)
    assert llm.backoff_delay(1, retry_after=30.0) == 30.0
