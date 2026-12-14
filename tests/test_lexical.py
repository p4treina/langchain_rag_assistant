from pathlib import Path

from langchain_core.documents import Document

from rag import lexical


def test_tokenize_splits_camel_and_snake_case_and_keeps_identifiers() -> None:
    assert lexical.tokenize("RecursiveCharacterTextSplitter(chunk_size=10)") == [
        "recursivecharactertextsplitter",
        "recursive",
        "character",
        "text",
        "splitter",
        "chunk_size",
        "chunk",
        "size",
        "10",
    ]
    assert lexical.tokenize("getHTTPResponse") == ["gethttpresponse", "get", "http", "response"]
    assert lexical.tokenize("the Loader") == ["the", "loader"]
    assert lexical.tokenize("__init__") == ["__init__", "init"]


def _chunks() -> list[Document]:
    texts = {
        "a#0": "from langchain.text_splitter import RecursiveCharacterTextSplitter",
        "b#0": "Load a JSON file with the JSONLoader and a jq schema.",
        "c#0": "Vector stores keep embeddings; Chroma is one of them.",
        "d#0": "Split long text into smaller chunks before embedding.",
    }
    return [Document(id=i, page_content=t) for i, t in texts.items()]


def test_exact_identifier_query_returns_chunk_containing_it(tmp_path: Path) -> None:
    lexical.build_index(_chunks(), tmp_path)
    index = lexical.load_index(tmp_path)
    hits = lexical.retrieve(index, "How do I use RecursiveCharacterTextSplitter?", k=2)
    assert hits[0][0] == "a#0"
    assert lexical.retrieve(index, "JSONLoader", k=4)[0][0] == "b#0"
    assert lexical.retrieve(index, "zzz qqq", k=3) == []


def test_build_is_skipped_when_index_is_up_to_date(tmp_path: Path) -> None:
    lexical.build_index(_chunks(), tmp_path)
    data_file = tmp_path / "chunk_ids.json"
    mtime = data_file.stat().st_mtime_ns
    lexical.build_index(_chunks(), tmp_path)
    assert data_file.stat().st_mtime_ns == mtime
