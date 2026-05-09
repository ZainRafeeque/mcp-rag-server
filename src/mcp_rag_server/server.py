"""MCP server exposing semantic search over a local docs folder."""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .indexer import RagIndex

DOCS_DIR = Path(os.environ.get("DOCS_DIR", "./sample_docs")).resolve()
TOP_K = int(os.environ.get("TOP_K", "3"))

mcp = FastMCP("mcp-rag-server")
_index = RagIndex(DOCS_DIR)


def _ensure_built() -> RagIndex:
    if _index.embeddings is None:
        _index.build()
    return _index


@mcp.tool()
def search_docs(query: str, top_k: int = TOP_K) -> list[dict]:
    """Semantic search over the indexed document corpus.

    Returns the top matching chunks with their source doc_id and a similarity score.
    """
    idx = _ensure_built()
    return idx.search(query, top_k=top_k)


@mcp.resource("docs://list")
def list_documents() -> str:
    """List every indexed document with chunk counts."""
    idx = _ensure_built()
    docs = idx.list_documents()
    if not docs:
        return f"No documents found in {DOCS_DIR}."
    lines = [f"Indexed documents (from {DOCS_DIR}):", ""]
    for d in docs:
        lines.append(f"- {d['doc_id']} ({d['chunks']} chunks) — {d['path']}")
    return "\n".join(lines)


@mcp.resource("docs://{doc_id}")
def get_document(doc_id: str) -> str:
    """Return the full text of a single document by doc_id."""
    idx = _ensure_built()
    text = idx.get_document(doc_id)
    if text is None:
        return f"Document not found: {doc_id}"
    return text


@mcp.prompt()
def summarize_doc(doc_id: str) -> str:
    """Prompt template that summarises a specific document."""
    return (
        f"Read the document available at resource `docs://{doc_id}` and write a "
        "concise 5-bullet summary covering: purpose, key facts, named entities, "
        "any decisions or recommendations, and open questions."
    )


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
