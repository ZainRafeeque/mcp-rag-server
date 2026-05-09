"""Build the index and run a sample search end-to-end (no MCP transport)."""

from __future__ import annotations

from pathlib import Path

from mcp_rag_server.indexer import RagIndex


def main() -> None:
    docs_dir = Path(__file__).resolve().parent.parent / "sample_docs"
    idx = RagIndex(docs_dir)
    print(f"Building index from {docs_dir} ...")
    idx.build()
    print(f"Indexed {len(idx.chunks)} chunks across {len(idx.list_documents())} docs.\n")

    print("Documents:")
    for d in idx.list_documents():
        print(f"  - {d['doc_id']}: {d['chunks']} chunks")

    query = "How does retrieval-augmented generation actually work?"
    print(f"\nQuery: {query}\n")
    for hit in idx.search(query, top_k=3):
        snippet = hit["text"].replace("\n", " ")[:140]
        print(f"  [{hit['score']:.3f}] {hit['doc_id']}#{hit['chunk_index']}: {snippet}...")


if __name__ == "__main__":
    main()
