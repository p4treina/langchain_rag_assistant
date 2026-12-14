import pytest

from rag.retrieval import rrf_fuse


def test_rrf_scores_and_order() -> None:
    fused = rrf_fuse([["a", "b", "c"], ["b", "d"]], k=60)
    scores = dict(fused)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["d"] == pytest.approx(1 / 62)
    assert [i for i, _ in fused] == ["b", "a", "d", "c"]


def test_rrf_ties_keep_first_appearance_and_duplicates_count_once() -> None:
    assert [i for i, _ in rrf_fuse([["x", "y"], ["y", "x"]])] == ["x", "y"]
    assert dict(rrf_fuse([["a", "a", "b"]], k=0)) == pytest.approx({"a": 1.0, "b": 1 / 3})


def test_rrf_empty_inputs() -> None:
    assert rrf_fuse([]) == []
    assert [i for i, _ in rrf_fuse([[], ["a"]])] == ["a"]
