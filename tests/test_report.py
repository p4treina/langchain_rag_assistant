"""Tests for the report helpers."""

from eval.report import score_by_refusal, table


def test_score_by_refusal_splits_answered_and_refused() -> None:
    rows = [
        {"score": 5, "abstained": False, "sufficient": True},
        {"score": 3, "abstained": False, "sufficient": True},
        {"score": 1, "abstained": False, "sufficient": False},
        {"score": 1, "abstained": True, "sufficient": False},
        {"score": None, "abstained": False, "sufficient": True},  # judge error: skipped
    ]
    assert score_by_refusal(rows) == {"answered": (2, 4.0), "refused": (2, 1.0)}


def test_score_by_refusal_empty_group() -> None:
    assert score_by_refusal([])["answered"] == (0, None)


def test_table() -> None:
    assert table(["a", "b"], [["1", "2"]]) == ["| a | b |", "| --- | --- |", "| 1 | 2 |"]
