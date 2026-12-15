import pytest

from eval import answer_eval
from rag import llm


def test_parse_judgment_sorts_and_validates() -> None:
    text = (
        '```json\n{"nuggets": [{"n": 2, "verdict": "partial"}, {"n": 1, "verdict": "covered"}],'
        ' "score": 4, "rationale": "ok"}\n```'
    )
    j = answer_eval.parse_judgment(text, 2)
    assert [v.verdict for v in j.nuggets] == ["covered", "partial"] and j.score == 4


@pytest.mark.parametrize(
    "text",
    [
        '{"nuggets": [{"n": 1, "verdict": "covered"}], "score": 4}',  # one nugget missing
        '{"nuggets": [{"n": 1, "verdict": "yes"}, {"n": 2, "verdict": "missing"}], "score": 3}',
        '{"nuggets": [{"n": 1, "verdict": "covered"}, {"n": 2, "verdict": "missing"}], "score": 7}',
        "no json",
    ],
)
def test_parse_judgment_rejects_invalid(text: str) -> None:
    with pytest.raises(ValueError):
        answer_eval.parse_judgment(text, 2)


def test_coverage() -> None:
    assert answer_eval.coverage(["covered", "partial", "missing", "contradicted"]) == {
        "coverage": 0.375,
        "coverage_strict": 0.25,
    }
    assert answer_eval.coverage([]) == {"coverage": 0.0, "coverage_strict": 0.0}


def _resp(text: str) -> llm.LLMResponse:
    return llm.LLMResponse(text, "m", 1, 1, 0.1)


def test_judge_repairs_once_then_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    good = '{"nuggets": [{"n": 1, "verdict": "missing"}], "score": 1}'
    replies = iter([_resp("bad"), _resp(good)])
    sent: list[list[dict]] = []

    def fake_chat(role: str, messages: list[dict], **kw: object) -> llm.LLMResponse:
        sent.append(messages)
        return next(replies)

    monkeypatch.setattr(llm, "chat", fake_chat)
    j, calls, _ = answer_eval.judge("q", "ref", ["fact"], "cand")
    assert j is not None and j.nuggets[0].verdict == "missing" and len(calls) == 2
    assert "could not be used" in sent[1][-1]["content"]

    monkeypatch.setattr(llm, "chat", lambda role, messages, **kw: _resp("still bad"))
    j, calls, error = answer_eval.judge("q", "ref", ["fact"], "cand")
    assert j is None and len(calls) == 2 and error
