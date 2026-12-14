from pathlib import Path

import numpy as np
from langchain_core.documents import Document

from rag import vectordb


def test_load_retrieve_remove(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(100, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    docs = [
        Document(id=f"d{i}#0", page_content=f"text {i}", metadata={"doc_id": f"d{i}"})
        for i in range(100)
    ]
    col = vectordb.get_collection(tmp_path, "test")
    vectordb.load(col, docs, emb)
    vectordb.load(col, docs, emb)  # idempotent
    assert col.count() == 100

    hits = vectordb.retrieve(col, emb[42], k=3)
    assert hits[0][0].id == "d42#0"
    assert abs(hits[0][1] - 1.0) < 1e-4
    assert hits[0][0].metadata["doc_id"] == "d42"

    vectordb.remove(col, ["d42#0"])
    assert col.count() == 99
    assert all(d.id != "d42#0" for d, _ in vectordb.retrieve(col, emb[42], k=10))
