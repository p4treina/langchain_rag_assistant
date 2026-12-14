"""Interactive chat loop."""

import openai
from langchain_core.documents import Document

from rag import config, generate

HELP = "Ask a LangChain question. Commands: /sources (last retrieval), /quit"


def snippet(text: str, max_chars: int = 160) -> str:
    """One-line preview of a chunk."""
    flat = " ".join(text.split())
    return flat if len(flat) <= max_chars else flat[: max_chars - 3] + "..."


def format_result(result: generate.Result) -> str:
    """Answer, cited sources with snippets, and notes on abstention/citation problems."""
    lines = [result.answer.strip()]
    if result.abstained:
        lines.append(
            f"\n(abstained: top rerank score {result.top_rerank_score:.3f} is below the "
            f"threshold {config.ABSTAIN_RERANK_THRESHOLD}; the generator was not called)"
        )
        return "\n".join(lines)
    if result.format_error:
        lines.append("\n(the model did not return valid JSON; showing its raw reply)")
    elif not result.sufficient:
        lines.append("\n(the model reported that the retrieved context is insufficient)")

    by_doc: dict[str, Document] = {}
    for d in result.docs:  # several chunks can share a doc_id; show the best-ranked one
        by_doc.setdefault(d.metadata["doc_id"], d)
    if result.cited_ids:
        lines.append("\nSources:")
        for doc_id in result.cited_ids:
            lines.append(f"  [{doc_id}]\n      {snippet(by_doc[doc_id].page_content)}")
    if result.invalid_cited_ids:
        lines.append(
            f"\n(dropped {len(result.invalid_cited_ids)} citation(s) not in the retrieved set)"
        )
    return "\n".join(lines)


def format_sources(result: generate.Result) -> str:
    """All retrieved chunks of the last question with their scores and URLs."""
    lines = []
    for i, d in enumerate(result.docs, start=1):
        m = d.metadata
        cited = "*" if m["doc_id"] in result.cited_ids else " "
        lines.append(f"{cited}{i}. rerank {m['rerank_score']:.3f}  {m['doc_id']}\n     {m['url']}")
    return "\n".join(lines) or "(no sources)"


def run() -> None:
    """Read questions until /quit or EOF and print grounded answers."""
    print(HELP)
    last: generate.Result | None = None
    while True:
        try:
            line = input("\nask > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line == "/quit":
            return
        if line == "/sources":
            print(format_sources(last) if last else "(ask a question first)")
            continue
        if line.startswith("/"):
            print(HELP)
            continue
        try:
            last = generate.answer(line)
        except openai.OpenAIError as err:
            print(f"LLM error: {type(err).__name__}: {err}")
            continue
        print()
        print(format_result(last))
