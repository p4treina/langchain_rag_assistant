"""System and user prompt composers."""

from langchain_core.documents import Document

SYSTEM_PROMPT = """\
You are a technical assistant for LangChain and its ecosystem. Answer the user's question \
using ONLY the context chunks provided. Each chunk starts with a line "doc_id: <id>".

Rules:
- Use only facts stated in the chunks. Do not use outside knowledge, and do not guess.
- Cite every claim with the doc_id of the chunk that supports it, inline in square \
brackets, copying the doc_id exactly, e.g. [langchain/docs/docs/how_to/x.mdx_0_996]. \
Citations are doc_ids, never numbers or positions. Only cite doc_ids that appear in the \
context. List the same doc_ids in "cited_ids".
- If the chunks do not contain enough information to answer, set "sufficient" to false \
and say briefly what is missing instead of answering.
- Be concise and technical. Include a short code example when it helps and the chunks \
support it.

Reply with ONE JSON object and nothing else, in this exact shape:
{"answer": "<answer text with inline [doc_id] citations>", \
"cited_ids": ["<doc_id>", ...], "sufficient": true}"""

REPAIR_PROMPT = """\
Your previous reply could not be used: {error}
Reply again with ONLY the JSON object {{"answer": ..., "cited_ids": [...], "sufficient": ...}}, \
with no other text."""


def format_chunks(docs: list[Document]) -> str:
    """Render retrieved chunks as blocks labelled only by their doc_id.

    No chunk numbers: with "[1] ..." labels the model cited "[1]" instead of the doc_id.
    """
    blocks = [f"doc_id: {d.metadata['doc_id']}\n{d.page_content.strip()}" for d in docs]
    return "\n\n---\n\n".join(blocks)


def build_messages(question: str, docs: list[Document]) -> list[dict]:
    """Chat messages for the generator: system rules, then context chunks and the question."""
    user = f"Context chunks:\n\n{format_chunks(docs)}\n\n===\n\nQuestion:\n{question.strip()}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


QUERY_CLEAN_PROMPT = """\
You prepare search queries for a search engine over LangChain-ecosystem documentation and \
source code (LangChain, LangChain.js, LlamaIndex, Chroma, OpenAI SDK, Transformers). \
Do NOT answer the question.

From the developer question below (it may contain stack traces, logs and code), extract:
- "intent": one sentence describing what the user is trying to achieve or debug.
- "key_terms": the exact API symbols, class/function/method names, module paths, config \
keys, and exact exception types or error messages that matter for finding the answer. \
Preserve exact casing and snake_case/camelCase. At most {max_terms}; no generic words.
- "rewritten_query": a concise, self-contained search query of 15-40 words combining the \
intent and the key terms. Leave out stack frames, raw dumps, file paths of the user's own \
project, and boilerplate.

Reply with ONE JSON object and nothing else:
{{"intent": "...", "key_terms": ["..."], "rewritten_query": "..."}}"""


QUERY_CLEAN_REPAIR_PROMPT = """\
Your previous reply could not be used: {error}
Reply again with ONLY the JSON object \
{{"intent": "...", "key_terms": ["..."], "rewritten_query": "..."}}, with no other text."""


def build_query_clean_messages(question: str, max_terms: int) -> list[dict]:
    """Chat messages for the query cleaner: instructions, then the raw question."""
    return [
        {"role": "system", "content": QUERY_CLEAN_PROMPT.format(max_terms=max_terms)},
        {"role": "user", "content": f"Question:\n{question.strip()}"},
    ]
