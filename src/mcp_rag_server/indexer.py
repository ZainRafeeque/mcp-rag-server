"""Build and query an in-memory semantic index over a folder of text docs."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
SUPPORTED_EXTS = {".txt", ".md"}
CACHE_DIR = Path(".index_cache")


@dataclass
class Chunk:
    doc_id: str
    path: str
    chunk_index: int
    text: str


def _split_into_chunks(text: str, max_chars: int = 800) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paragraphs:
        if len(buf) + len(p) + 2 <= max_chars:
            buf = f"{buf}\n\n{p}" if buf else p
        else:
            if buf:
                chunks.append(buf)
            if len(p) <= max_chars:
                buf = p
            else:
                for i in range(0, len(p), max_chars):
                    chunks.append(p[i : i + max_chars])
                buf = ""
    if buf:
        chunks.append(buf)
    return chunks


def _corpus_fingerprint(docs_dir: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(docs_dir.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_EXTS or not path.is_file():
            continue
        stat = path.stat()
        h.update(str(path.relative_to(docs_dir)).encode())
        h.update(str(stat.st_size).encode())
        h.update(str(int(stat.st_mtime)).encode())
    return h.hexdigest()[:16]


class RagIndex:
    def __init__(self, docs_dir: Path):
        self.docs_dir = docs_dir
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None
        self._embedder: TextEmbedding | None = None

    @property
    def embedder(self) -> TextEmbedding:
        if self._embedder is None:
            self._embedder = TextEmbedding(model_name=EMBED_MODEL)
        return self._embedder

    def list_documents(self) -> list[dict]:
        seen: dict[str, dict] = {}
        for c in self.chunks:
            entry = seen.setdefault(
                c.doc_id, {"doc_id": c.doc_id, "path": c.path, "chunks": 0}
            )
            entry["chunks"] += 1
        return sorted(seen.values(), key=lambda x: x["doc_id"])

    def get_document(self, doc_id: str) -> str | None:
        for c in self.chunks:
            if c.doc_id == doc_id:
                return Path(c.path).read_text(encoding="utf-8", errors="replace")
        return None

    def build(self) -> None:
        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Docs dir not found: {self.docs_dir}")

        fingerprint = _corpus_fingerprint(self.docs_dir)
        cache_file = CACHE_DIR / f"{fingerprint}.npz"
        meta_file = CACHE_DIR / f"{fingerprint}.json"

        if cache_file.exists() and meta_file.exists():
            data = np.load(cache_file)
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.embeddings = data["embeddings"]
            self.chunks = [Chunk(**c) for c in meta["chunks"]]
            return

        self.chunks = []
        for path in sorted(self.docs_dir.rglob("*")):
            if path.suffix.lower() not in SUPPORTED_EXTS or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            doc_id = path.stem
            for i, chunk_text in enumerate(_split_into_chunks(text)):
                self.chunks.append(
                    Chunk(
                        doc_id=doc_id,
                        path=str(path),
                        chunk_index=i,
                        text=chunk_text,
                    )
                )

        if not self.chunks:
            self.embeddings = np.zeros((0, 384), dtype=np.float32)
            return

        vectors = list(self.embedder.embed([c.text for c in self.chunks]))
        self.embeddings = np.array(vectors, dtype=np.float32)
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.embeddings = self.embeddings / np.clip(norms, 1e-12, None)

        CACHE_DIR.mkdir(exist_ok=True)
        np.savez(cache_file, embeddings=self.embeddings)
        meta_file.write_text(
            json.dumps({"chunks": [c.__dict__ for c in self.chunks]}),
            encoding="utf-8",
        )

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if self.embeddings is None or len(self.chunks) == 0:
            return []
        q_vec = next(iter(self.embedder.embed([query])))
        q = np.array(q_vec, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        scores = self.embeddings @ q
        top_idx = np.argsort(-scores)[:top_k]
        return [
            {
                "doc_id": self.chunks[i].doc_id,
                "chunk_index": self.chunks[i].chunk_index,
                "score": float(scores[i]),
                "text": self.chunks[i].text,
            }
            for i in top_idx
        ]
