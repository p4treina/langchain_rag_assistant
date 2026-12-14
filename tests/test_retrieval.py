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


def test_make_query_truncates_body() -> None:
    from rag.retrieval import make_query

    assert make_query("Title", "abcdef", max_chars=3) == "Title\nabc"
    assert make_query("  Title ", "") == "Title"


def test_best_per_doc_keeps_first_chunk_of_each_doc() -> None:
    from rag.retrieval import best_per_doc

    doc_of = {"a#1": "a", "b#0": "b", "a#0": "a", "c#2": "c"}
    assert best_per_doc(["a#1", "b#0", "a#0", "c#2"], doc_of) == ["a#1", "b#0", "c#2"]
