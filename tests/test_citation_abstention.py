from eval.abstention_eval import is_refusal, load_unanswerable, refusal_stats
from eval.citation_eval import aggregate, citation_checks


def test_citation_checks() -> None:
    row = citation_checks(["a", "b"], ["x"], ["a", "b", "c"], {"b", "c", "z"})
    assert row["n_cited"] == 3 and row["n_valid"] == 2 and row["n_invalid"] == 1
    assert row["n_cited_relevant"] == 1 and row["cited_relevant_ids"] == ["b"]
    assert row["n_retrieved_relevant"] == 2


def test_citation_aggregate_micro_averages_and_skips_abstained() -> None:
    def row(valid: list[str], invalid: list[str], qrels: set[str], **flags: bool) -> dict:
        flags = {"abstained": False, "format_error": False, **flags}
        return {**flags, **citation_checks(valid, invalid, valid, qrels)}

    agg = aggregate(
        [
            row(["a", "b", "c"], ["x"], {"a"}),
            row([], [], set()),
            row(["q"], [], {"q"}, abstained=True),
        ]
    )
    assert agg["n_answered"] == 2 and agg["n_citations"] == 4
    assert agg["cited_in_retrieved"] == 0.75
    assert agg["cited_in_qrels"] == round(1 / 3, 4)
    assert agg["answers_without_citations"] == 1


def test_is_refusal() -> None:
    assert is_refusal(abstained=True, sufficient=False, format_error=False)
    assert is_refusal(abstained=False, sufficient=False, format_error=False)
    assert not is_refusal(abstained=False, sufficient=True, format_error=False)
    assert not is_refusal(abstained=False, sufficient=False, format_error=True)


def test_refusal_stats() -> None:
    rows = [
        {"abstained": True, "sufficient": False, "format_error": False},
        {"abstained": False, "sufficient": False, "format_error": False},
        {"abstained": False, "sufficient": True, "format_error": False},
        {"abstained": False, "sufficient": False, "format_error": True},
    ]
    stats = refusal_stats(rows)
    assert stats["refused"] == 2 and stats["refusal_rate"] == 0.5
    assert stats["gate_abstained"] == 1 and stats["model_insufficient"] == 1
    assert stats["format_errors"] == 1


def test_unanswerable_set_is_well_formed() -> None:
    questions = load_unanswerable()
    assert len(questions) >= 15
    assert len({q["id"] for q in questions}) == len(questions)
    assert all(q["question"] and q["category"] for q in questions)
