"""Local RAG store for novel text: chunk -> embed -> retrieve top-k.

Follows the reference workflow: never dump a whole novel into the prompt.
Documents are chopped into small chunks, converted to vectors, and only the
top-k most relevant chunks for a query are handed to the LLM. That keeps
answers fast/cheap and avoids the "lost in the middle" problem.

Embedders (auto-selected, persisted per collection):
  * "local"  - sentence-transformers (already in requirements.txt for EC2).
  * "tfidf"  - pure-NumPy TF-IDF fallback, works offline with no torch.

Storage layout under RAG_DIR/<collection>/:
  meta.json    - embedder name, model, chunk count, created info
  chunks.json  - [{chunk_id, doc_id, title, index, char_start, text}]
  vectors.npy  - float32 matrix aligned with chunks.json
  vocab.json   - TF-IDF vocabulary/idf (tfidf embedder only)
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
from collections import Counter
from pathlib import Path

import numpy as np

RAG_DIR = Path(os.getenv("RAG_DIR", str(Path(__file__).resolve().parent / "rag_data")))
CHUNK_CHARS = int(os.getenv("RAG_CHUNK_CHARS", "900"))
CHUNK_OVERLAP_CHARS = int(os.getenv("RAG_CHUNK_OVERLAP_CHARS", "150"))
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
_lock = threading.Lock()

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def est_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token (see reference notes)."""
    return max(1, len(text) // 4) if text else 0


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
def chunk_text(text: str, chunk_chars: int = CHUNK_CHARS,
               overlap_chars: int = CHUNK_OVERLAP_CHARS) -> list[dict]:
    """Sentence-aware chunking with overlap. Returns [{text, char_start}]."""
    text = (text or "").strip()
    if not text:
        return []
    sentences = [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]
    if not sentences:  # no sentence punctuation: hard-split
        return [{"text": text[i:i + chunk_chars], "char_start": i}
                for i in range(0, len(text), max(1, chunk_chars - overlap_chars))]

    chunks: list[dict] = []
    current: list[str] = []
    current_len = 0
    # Track approximate char offset of the first sentence in `current`.
    search_from = 0
    for sentence in sentences:
        if current and current_len + 1 + len(sentence) > chunk_chars:
            joined = " ".join(current)
            start = text.find(current[0][:40], search_from)
            chunks.append({"text": joined, "char_start": max(0, start)})
            search_from = max(0, start) + max(1, len(joined) - overlap_chars)
            # Carry the tail of the finished chunk as overlap context.
            tail = joined[-overlap_chars:] if overlap_chars else ""
            tail_sentences = [s.strip() for s in _SENTENCE_RE.split(tail) if s.strip()] if tail else []
            current = tail_sentences
            current_len = len(" ".join(current))
            if current and current_len + 1 + len(sentence) > chunk_chars:
                current, current_len = [], 0
        current.append(sentence)
        current_len += len(sentence) + 1
    if current:
        joined = " ".join(current)
        start = text.find(current[0][:40], search_from)
        chunks.append({"text": joined, "char_start": max(0, start)})
    return chunks


# --------------------------------------------------------------------------
# Embedders
# --------------------------------------------------------------------------
def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class TfidfEmbedder:
    """Pure-NumPy TF-IDF embedder. No torch, no network, deterministic."""

    name = "tfidf"

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.idf = np.zeros(0, dtype=np.float64)

    def fit(self, corpus: list[str]) -> None:
        df: Counter = Counter()
        for doc in corpus:
            for tok in set(_tokenize(doc)):
                df[tok] += 1
        terms = sorted(df)
        self.vocab = {t: i for i, t in enumerate(terms)}
        n = max(1, len(corpus))
        self.idf = np.array(
            [math.log((1 + n) / (1 + df[t])) + 1.0 for t in terms], dtype=np.float64
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self.vocab:
            self.fit(texts)
        out = np.zeros((len(texts), len(self.vocab)), dtype=np.float64)
        for row, text in enumerate(texts):
            counts = Counter(t for t in _tokenize(text) if t in self.vocab)
            for tok, c in counts.items():
                out[row, self.vocab[tok]] = (1.0 + math.log(c)) * self.idf[self.vocab[tok]]
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out.astype(np.float32)

    def to_dict(self) -> dict:
        return {"vocab": self.vocab, "idf": self.idf.tolist()}

    def from_dict(self, data: dict) -> None:
        self.vocab = {k: int(v) for k, v in data.get("vocab", {}).items()}
        self.idf = np.array(data.get("idf", []), dtype=np.float64)


class LocalEmbedder:
    """sentence-transformers embedder (used on EC2 where torch is installed)."""

    name = "local"

    def __init__(self, model: str = EMBED_MODEL):
        from sentence_transformers import SentenceTransformer  # heavy, lazy

        self.model_name = model
        self._model = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, batch_size=32, show_progress_bar=False)
        vecs = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms


def get_embedder() -> object:
    """Auto-select: local sentence-transformers if importable, else TF-IDF."""
    choice = os.getenv("RAG_EMBEDDER", "auto").strip().lower()
    if choice in {"auto", "local"}:
        try:
            import sentence_transformers  # noqa: F401

            return LocalEmbedder()
        except Exception:
            if choice == "local":
                raise
    return TfidfEmbedder()


# --------------------------------------------------------------------------
# Collection store
# --------------------------------------------------------------------------
def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", (name or "").strip()).strip("-.")
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("invalid collection name")
    return cleaned[:80]


def collection_dir(name: str) -> Path:
    return RAG_DIR / _safe_name(name)


def list_collections() -> list[dict]:
    if not RAG_DIR.exists():
        return []
    out = []
    for child in sorted(RAG_DIR.iterdir()):
        meta_file = child / "meta.json"
        if child.is_dir() and meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            out.append({"collection": child.name, **meta})
    return out


class RagCollection:
    def __init__(self, name: str):
        self.name = _safe_name(name)
        self.dir = RAG_DIR / self.name
        self.chunks: list[dict] = []
        self.vectors: np.ndarray | None = None
        self.embedder_name = ""
        self._embedder = None  # TfidfEmbedder restored from vocab.json

    # -- persistence -------------------------------------------------------
    def load(self) -> bool:
        meta_file = self.dir / "meta.json"
        if not meta_file.exists():
            return False
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        self.embedder_name = meta.get("embedder", "")
        self.chunks = json.loads((self.dir / "chunks.json").read_text(encoding="utf-8"))
        self.vectors = np.load(self.dir / "vectors.npy")
        if self.embedder_name == "tfidf":
            emb = TfidfEmbedder()
            emb.from_dict(json.loads((self.dir / "vocab.json").read_text(encoding="utf-8")))
            self._embedder = emb
        return True

    def save(self, embedder, embedder_name: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "chunks.json").write_text(
            json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")
        np.save(self.dir / "vectors.npy", self.vectors)
        meta = {
            "embedder": embedder_name,
            "chunks": len(self.chunks),
            "documents": len({c["doc_id"] for c in self.chunks}),
            "total_chars": sum(len(c["text"]) for c in self.chunks),
            "total_tokens_est": sum(est_tokens(c["text"]) for c in self.chunks),
        }
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if embedder_name == "tfidf" and hasattr(embedder, "to_dict"):
            (self.dir / "vocab.json").write_text(
                json.dumps(embedder.to_dict()), encoding="utf-8")

    # -- indexing ----------------------------------------------------------
    def index_documents(self, documents: list[dict]) -> dict:
        """documents: [{id/doc_id, title, text}]. Rebuilds the collection."""
        chunks: list[dict] = []
        for doc in documents:
            doc_id = str(doc.get("id") or doc.get("doc_id") or "doc")
            title = str(doc.get("title") or doc_id)
            for i, part in enumerate(chunk_text(str(doc.get("text") or ""))):
                chunks.append({
                    "chunk_id": f"{doc_id}:{i}",
                    "doc_id": doc_id,
                    "title": title,
                    "index": i,
                    "char_start": part["char_start"],
                    "text": part["text"],
                })
        if not chunks:
            raise ValueError("no text to index (empty documents)")

        embedder = get_embedder()
        texts = [c["text"] for c in chunks]
        if isinstance(embedder, TfidfEmbedder):
            embedder.fit(texts)
        vectors = embedder.embed(texts)

        with _lock:
            self.chunks, self.vectors = chunks, vectors
            self.embedder_name = embedder.name
            self._embedder = embedder
            self.save(embedder, embedder.name)
        return {
            "collection": self.name,
            "documents": len(documents),
            "chunks": len(chunks),
            "embedder": embedder.name,
            "total_chars": sum(len(t) for t in texts),
            "total_tokens_est": sum(est_tokens(t) for t in texts),
        }

    # -- retrieval ---------------------------------------------------------
    def search(self, query: str, top_k: int = 4) -> list[dict]:
        if not self.chunks or self.vectors is None:
            raise ValueError(f"collection '{self.name}' is empty or not indexed")
        top_k = max(1, min(int(top_k or 4), 20))
        if self.embedder_name == "local":
            qvec = LocalEmbedder(EMBED_MODEL).embed([query])[0]
        else:
            emb = self._embedder or TfidfEmbedder()
            if not emb.vocab:  # vectors exist but vocab missing: rebuild index
                raise ValueError("TF-IDF vocabulary missing; re-index the collection")
            qvec = emb.embed([query])[0]
        scores = self.vectors @ qvec
        order = np.argsort(-scores)[:top_k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 4)} for i in order]
