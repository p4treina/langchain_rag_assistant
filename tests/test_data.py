import re

from rag.data import chunk_documents, parse_doc_id, rows_to_documents, token_windows


def _row(doc_id: str, text: str) -> dict:
    return {"_id": doc_id, "text": text, "metadata": {"url": "u", "start_byte": 0, "end_byte": 1}}


def _whitespace_tokenize(texts: list[str]) -> list[list[tuple[int, int]]]:
    return [[m.span() for m in re.finditer(r"\S+", t)] for t in texts]


def test_parse_doc_id() -> None:
    assert parse_doc_id("langchain/docs/how_to/json.mdx_8253_9680") == (
        "langchain",
        "docs/how_to/json.mdx",
    )


def test_rows_to_documents_drops_duplicates_and_empty() -> None:
    rows = [
        _row("r/a.py_0_10", "first"),
        _row("r/a.py_0_10", "different text, same id"),
        _row("r/b.py_0_5", "   \n"),
        _row("r/c.py_0_5", "third"),
    ]
    docs = rows_to_documents(rows)
    assert [d.metadata["doc_id"] for d in docs] == ["r/a.py_0_10", "r/c.py_0_5"]
    assert docs[0].page_content == "first"
    assert docs[0].metadata["repo"] == "r" and docs[0].metadata["path"] == "a.py"


def test_token_windows_overlap_and_coverage() -> None:
    offsets = [(i * 2, i * 2 + 1) for i in range(10)]  # 10 one-char tokens
    assert token_windows(offsets, 19, size=4, overlap=1) == [(0, 7), (6, 13), (12, 19)]
    assert token_windows(offsets, 19, size=10, overlap=2) == [(0, 19)]


def test_chunks_have_unique_ids_non_empty_text_and_parent_metadata() -> None:
    docs = rows_to_documents(
        [_row("r/long.py_0_99", " ".join(f"w{i}" for i in range(10))), _row("r/short.py_0_9", "hi")]
    )
    chunks = chunk_documents(docs, _whitespace_tokenize, size=4, overlap=1, batch_size=1)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.page_content.strip() for c in chunks)
    long_chunks = [c for c in chunks if c.metadata["doc_id"] == "r/long.py_0_99"]
    assert [c.page_content for c in long_chunks] == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]
    assert {c.metadata["n_chunks"] for c in long_chunks} == {3}
    assert all(c.metadata["path"] == "long.py" and c.metadata["url"] == "u" for c in long_chunks)
    assert ids[-1] == "r/short.py_0_9#0" and chunks[-1].page_content == "hi"
