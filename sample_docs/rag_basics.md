# Retrieval-Augmented Generation (RAG) — Basics

Retrieval-Augmented Generation grounds a language model's response in an external knowledge source. Instead of relying purely on parametric memory, the model is given relevant passages retrieved at query time and asked to answer using that evidence.

## The Pipeline

1. **Ingest** — split documents into chunks small enough to embed but large enough to carry meaning. Paragraph-sized chunks of around 500 to 1,000 characters are a common starting point.
2. **Embed** — convert each chunk into a dense vector using an embedding model. Modern open-source models like `bge-small-en-v1.5` produce 384-dimensional vectors and run comfortably on CPU.
3. **Index** — store the vectors so that nearest-neighbour lookup is fast. For small corpora a flat numpy matrix is enough; for larger ones you reach for FAISS, Qdrant, or pgvector.
4. **Retrieve** — at query time, embed the user question, compute cosine similarity against the index, and return the top-k passages.
5. **Generate** — pass those passages to the model as context and let it answer.

## Common Pitfalls

- **Chunk boundaries that cut sentences.** Prefer splitting on paragraph or sentence boundaries.
- **Mismatched embedding models** at index and query time — the vectors will not be comparable.
- **No re-ranking.** Top-k by cosine similarity is a baseline; a cross-encoder re-ranker often improves precision noticeably.
- **Stale indexes.** A fingerprint of the corpus (file sizes plus modification times) makes rebuilds fast and predictable.
