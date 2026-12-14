from rag.data import parse_doc_id, rows_to_documents


def _row(doc_id: str, text: str) -> dict:
    return {"_id": doc_id, "text": text, "metadata": {"url": "u", "start_byte": 0, "end_byte": 1}}


def test_parse_doc_id() -> None:
    assert parse_doc_id("langchain/docs/how_to/json.mdx_8253_9680") == (
        "langchain",
        "docs/how_to/json.mdx",
    )


def test_unique_ids_and_non_empty_text() -> None:
    rows = [
        _row("r/a.py_0_10", "first"),
        _row("r/a.py_0_10", "different text, same id"),
        _row("r/b.py_0_5", "   \n"),
        _row("r/c.py_0_5", "third"),
    ]
    docs = rows_to_documents(rows)
    ids = [d.metadata["doc_id"] for d in docs]
    assert ids == ["r/a.py_0_10", "r/c.py_0_5"]
    assert len(ids) == len(set(ids))
    assert all(d.page_content.strip() for d in docs)
    assert docs[0].page_content == "first"
    assert docs[0].id == docs[0].metadata["doc_id"]
    assert docs[0].metadata["repo"] == "r" and docs[0].metadata["path"] == "a.py"
