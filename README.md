# mcp-rag-server

A small, self-contained **Model Context Protocol** server that does **local semantic search** over a folder of text documents. Drop in any `.md` or `.txt` files, point Claude Desktop (or any MCP host) at it, and ask questions.

It demonstrates all three MCP primitives — **tool**, **resource**, **prompt** — and a complete RAG pipeline (chunk → embed → index → retrieve) running entirely on CPU with no API keys.

---

## Quick start

```bash
git clone <this-repo>
cd mcp-rag-server

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -e .
python scripts/smoke_test.py    # builds index + runs a sample query
```

First run downloads the `bge-small-en-v1.5` ONNX model (~30 MB) once and caches it.

---

## Connect to Claude Desktop

Add this to `claude_desktop_config.json` (Settings → Developer → Edit Config):

```json
{
  "mcpServers": {
    "rag": {
      "command": "C:\\path\\to\\mcp-rag-server\\.venv\\Scripts\\python.exe",
      "args": ["-m", "mcp_rag_server.server"],
      "env": {
        "DOCS_DIR": "C:\\path\\to\\your\\docs",
        "TOP_K": "3"
      }
    }
  }
}
```

Restart Claude Desktop. The `search_docs` tool, `docs://list` resource, and `/summarize_doc` prompt will appear.

---

## What it exposes

| Primitive  | Name             | Purpose                                                  |
| ---------- | ---------------- | -------------------------------------------------------- |
| Tool       | `search_docs`    | Semantic search; returns top-k chunks with scores        |
| Resource   | `docs://list`    | Lists every indexed document and chunk count             |
| Resource   | `docs://{doc_id}`| Returns the full text of one document                    |
| Prompt     | `summarize_doc`  | Reusable template for a structured 5-bullet summary      |

---

## How it works

1. **Chunking** — paragraph-aware splits, ~800 chars per chunk, with hard fall-back for over-long paragraphs.
2. **Embedding** — `BAAI/bge-small-en-v1.5` via [`fastembed`](https://github.com/qdrant/fastembed). ONNX-quantised, CPU-only, no PyTorch.
3. **Indexing** — L2-normalised vectors held in a numpy matrix. Cosine similarity is then a single dot product.
4. **Caching** — index cached to `.index_cache/` keyed by a fingerprint of file sizes + mtimes. Restart is instant when nothing has changed.

---

## Layout

```
mcp-rag-server/
├── pyproject.toml
├── README.md
├── sample_docs/                     # bundled docs to demo against
├── scripts/
│   └── smoke_test.py                # end-to-end: build index + run a query
└── src/mcp_rag_server/
    ├── __init__.py
    ├── indexer.py                   # chunking, embedding, search
    └── server.py                    # FastMCP server: tool, resources, prompt
```

---

## Tech choices

- **`fastembed` over `sentence-transformers`** — same model family, ~10× smaller install, no PyTorch. Better default for a demo a reviewer should be able to run in under a minute.
- **Numpy matrix over a vector DB** — at this scale (hundreds to a few thousand chunks) a flat matrix outperforms anything you'd add a service for.
- **Stdio transport** — the FastMCP default. Works directly with Claude Desktop with no extra plumbing.

---

## Where to take it next

- Swap the bundled docs for a real corpus (notes, internal wiki, API reference).
- Add a cross-encoder re-ranker for higher precision on top-k.
- Persist the index to disk via FAISS or Qdrant once the corpus outgrows numpy.
- Add a second tool that fetches a chunk by ID for citation rendering.

---

## License

MIT.
