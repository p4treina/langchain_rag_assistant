import math

import pytest

from eval.retrieval_eval import mrr, ndcg_at_k, recall_at_k
from eval.split import make_split


def test_recall_at_k() -> None:
    ranked = ["a", "x", "b", "y"]
    assert recall_at_k(ranked, {"a", "b", "c", "d"}, 2) == 0.25
    assert recall_at_k(ranked, {"a", "b", "c", "d"}, 4) == 0.5
    assert recall_at_k(ranked, set(), 4) == 0.0


def test_ndcg_at_k() -> None:
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 10) == pytest.approx(1.0)
    # one relevant doc at rank 2, two relevant overall: (1/log2 3) / (1 + 1/log2 3)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["x", "a", "y"], {"a", "b"}, 10) == pytest.approx(expected)
    assert ndcg_at_k(["x", "y"], {"a"}, 10) == 0.0


def test_mrr() -> None:
    assert mrr(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert mrr(["a"], {"a"}) == 1.0
    assert mrr(["x"], {"a"}) == 0.0


def test_split_is_seeded_disjoint_and_70_30() -> None:
    ids = [str(i) for i in range(203)]
    split = make_split(ids, seed=42, dev_fraction=0.7)
    assert split == make_split(list(reversed(ids)), seed=42, dev_fraction=0.7)
    assert len(split["dev"]) == 142 and len(split["test"]) == 61
    assert not set(split["dev"]) & set(split["test"])
