"""
MatrixFlow KnowledgeBase
========================
Provides document indexing and semantic search over the MatrixFlow / RISCV-Supercomputer
codebase.  Uses ChromaDB for vector storage when available; falls back to an in-memory
TF-IDF index with cosine similarity that requires zero additional dependencies.

Embed model (default): nomic-embed-text served via Ollama.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional ChromaDB import
# ---------------------------------------------------------------------------
try:
    import chromadb  # type: ignore
    _CHROMA_AVAILABLE = True
except ImportError:
    _CHROMA_AVAILABLE = False
    logger.info("chromadb not available – using TF-IDF fallback backend")


# ---------------------------------------------------------------------------
# TF-IDF Fallback
# ---------------------------------------------------------------------------
class _TFIDFIndex:
    """
    Pure-Python TF-IDF index using cosine similarity.

    Documents are stored in memory as a list of dicts:
        {"id": str, "content": str, "metadata": dict, "tfidf": dict}

    TF-IDF is computed incrementally; IDF values are recomputed on every search
    (sufficient for <=50k chunks; can be cached for larger corpora).
    """

    def __init__(self) -> None:
        self._docs: list[dict[str, Any]] = []
        self._id_set: set[str] = set()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lower-case, strip punctuation, split on whitespace."""
        return re.findall(r"[a-z0-9_]+", text.lower())

    @staticmethod
    def _tf(tokens: list[str]) -> dict[str, float]:
        """Compute raw term frequency (log-normalised)."""
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        return {term: count / total for term, count in counts.items()}

    def _idf(self, term: str) -> float:
        """Inverse document frequency (add-1 smoothing)."""
        n = len(self._docs)
        df = sum(1 for doc in self._docs if term in doc["tf"])
        return math.log((n + 1) / (df + 1)) + 1.0

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        """Cosine similarity between two TF-IDF sparse vectors."""
        shared = set(a) & set(b)
        if not shared:
            return 0.0
        dot = sum(a[t] * b[t] for t in shared)
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        denom = norm_a * norm_b
        return dot / denom if denom > 0 else 0.0

    def _tfidf_vec(self, tf: dict[str, float]) -> dict[str, float]:
        return {term: tf_val * self._idf(term) for term, tf_val in tf.items()}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def upsert(self, doc_id: str, content: str, metadata: dict) -> None:
        """Insert or update a document."""
        tokens = self._tokenize(content)
        tf = self._tf(tokens)
        record = {"id": doc_id, "content": content, "metadata": metadata, "tf": tf}
        if doc_id in self._id_set:
            self._docs = [d for d in self._docs if d["id"] != doc_id]
        self._docs.append(record)
        self._id_set.add(doc_id)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return top_k most relevant documents with cosine similarity scores."""
        q_tokens = self._tokenize(query)
        q_tf = self._tf(q_tokens)
        q_vec = self._tfidf_vec(q_tf)

        scored: list[tuple[float, dict]] = []
        for doc in self._docs:
            doc_vec = self._tfidf_vec(doc["tf"])
            score = self._cosine(q_vec, doc_vec)
            scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "content": doc["content"],
                "source": doc["metadata"].get("source", ""),
                "score": round(score, 4),
                "chunk_id": doc["id"],
            }
            for score, doc in scored[:top_k]
        ]

    def delete_all(self) -> None:
        self._docs.clear()
        self._id_set.clear()

    @property
    def count(self) -> int:
        return len(self._docs)


# ---------------------------------------------------------------------------
# KnowledgeBase
# ---------------------------------------------------------------------------
class KnowledgeBase:
    """
    Semantic knowledge base for MatrixFlow.

    Indexes files into ChromaDB (preferred) or an in-memory TF-IDF index,
    and provides semantic search via the nomic-embed-text embed model.

    Parameters
    ----------
    persist_dir : str
        Directory where ChromaDB persists its data.
    collection_name : str
        Name of the ChromaDB collection.
    embed_model : str
        Ollama embed model name (default: ``nomic-embed-text``).
    """

    def __init__(
        self,
        persist_dir: str = "./data/chroma_db",
        collection_name: str = "matrixflow",
        embed_model: str = "nomic-embed-text",
    ) -> None:
        # Lazy import to avoid circular dependency
        from ..router.ollama_client import OllamaClient  # type: ignore

        self.persist_dir = str(persist_dir)
        self.collection_name = collection_name
        self.embed_model = embed_model
        self.ollama = OllamaClient()

        # Initialise storage backend
        if _CHROMA_AVAILABLE:
            self._backend = "chromadb"
            self._chroma_client = chromadb.PersistentClient(path=self.persist_dir)
            self._collection = self._chroma_client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(
                "KnowledgeBase initialised with ChromaDB (collection=%s, dir=%s)",
                collection_name,
                persist_dir,
            )
        else:
            self._backend = "tfidf"
            self._tfidf = _TFIDFIndex()
            logger.info("KnowledgeBase initialised with TF-IDF fallback backend")

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------
    def _chunk_text(
        self, text: str, chunk_size: int = 500, overlap: int = 50
    ) -> list[str]:
        """
        Split *text* into overlapping word-level chunks.

        Parameters
        ----------
        text : str
            Raw document text.
        chunk_size : int
            Target number of words per chunk.
        overlap : int
            Number of words shared between consecutive chunks.

        Returns
        -------
        list[str]
            List of text chunks.
        """
        words = text.split()
        if not words:
            return []

        step = max(1, chunk_size - overlap)
        chunks: list[str] = []
        for i in range(0, len(words), step):
            chunk = " ".join(words[i : i + chunk_size])
            if chunk:
                chunks.append(chunk)
            if i + chunk_size >= len(words):
                break
        return chunks

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------
    def _get_embedding(self, text: str) -> list[float]:
        """
        Obtain a dense vector embedding for *text*.

        First tries ``OllamaClient.embed()``; if that fails (model not loaded,
        Ollama down, etc.) falls back to a deterministic 384-dim hash-based
        pseudo-embedding so indexing is never blocked.

        Parameters
        ----------
        text : str
            Text to embed.

        Returns
        -------
        list[float]
            Embedding vector.
        """
        try:
            result = self.ollama.embed(text, model=self.embed_model)
            if result and isinstance(result, list):
                return result
        except Exception as exc:
            logger.warning("Embedding via Ollama failed (%s); using hash fallback", exc)

        # Hash-based fallback: 384-dimensional, normalised
        dim = 384
        seed = int(hashlib.sha256(text.encode()).hexdigest(), 16)
        vec: list[float] = []
        for i in range(dim):
            seed = (seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            vec.append(((seed >> 33) / 0x7FFFFFFF) - 1.0)
        # Normalise
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------
    def index_file(self, path: "str | Path") -> int:
        """
        Read a file, chunk it, and upsert every chunk into the knowledge base.

        Parameters
        ----------
        path : str | Path
            Absolute or relative path to the file.

        Returns
        -------
        int
            Number of chunks successfully indexed.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception as exc:
            raise OSError(f"Cannot read {path}: {exc}") from exc

        if not text.strip():
            logger.debug("Skipping empty file: %s", path)
            return 0

        chunks = self._chunk_text(text)
        source = str(path)

        ids: list[str] = []
        embeddings: list[list[float]] = []
        documents: list[str] = []
        metadatas: list[dict] = []

        for idx, chunk in enumerate(chunks):
            chunk_id = hashlib.md5(f"{source}::{idx}::{chunk[:64]}".encode()).hexdigest()
            embedding = self._get_embedding(chunk)
            ids.append(chunk_id)
            embeddings.append(embedding)
            documents.append(chunk)
            metadatas.append({"source": source, "chunk_index": idx, "file": path.name})

        if self._backend == "chromadb":
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        else:
            for cid, doc, meta in zip(ids, documents, metadatas):
                self._tfidf.upsert(cid, doc, meta)

        logger.debug("Indexed %d chunks from %s", len(chunks), path)
        return len(chunks)

    def index_directory(
        self,
        path: "str | Path",
        extensions: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Recursively index all matching files in *path*.

        Parameters
        ----------
        path : str | Path
            Root directory to scan.
        extensions : list[str] | None
            File extensions to include (e.g. ``['.py', '.md']``).
            Defaults to ``['.py', '.md', '.txt', '.json']``.

        Returns
        -------
        dict
            ``{files_indexed, chunks_total, errors}``
        """
        if extensions is None:
            extensions = [".py", ".md", ".txt", ".json"]

        root = Path(path)
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {root}")

        files_indexed = 0
        chunks_total = 0
        errors: list[str] = []

        for file_path in root.rglob("*"):
            if not file_path.is_file():
                continue
            if file_path.suffix not in extensions:
                continue
            # Skip hidden / __pycache__ directories
            if any(part.startswith((".", "__")) for part in file_path.parts):
                continue

            try:
                n = self.index_file(file_path)
                chunks_total += n
                files_indexed += 1
                logger.info("Indexed %s (%d chunks)", file_path.name, n)
            except Exception as exc:
                errors.append(f"{file_path}: {exc}")
                logger.warning("Failed to index %s: %s", file_path, exc)

        logger.info(
            "Directory indexing complete: %d files, %d chunks, %d errors",
            files_indexed,
            chunks_total,
            len(errors),
        )
        return {
            "files_indexed": files_indexed,
            "chunks_total": chunks_total,
            "errors": errors,
        }

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Semantic search over the indexed knowledge base.

        Parameters
        ----------
        query : str
            Natural-language query string.
        top_k : int
            Maximum number of results to return.

        Returns
        -------
        list[dict]
            Each result has keys: ``content``, ``source``, ``score``, ``chunk_id``.
        """
        if self._backend == "chromadb":
            embedding = self._get_embedding(query)
            try:
                results = self._collection.query(
                    query_embeddings=[embedding],
                    n_results=min(top_k, max(self._collection.count(), 1)),
                    include=["documents", "metadatas", "distances"],
                )
            except Exception as exc:
                logger.error("ChromaDB query failed: %s", exc)
                return []

            hits: list[dict[str, Any]] = []
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            ids = results.get("ids", [[]])[0]

            for doc, meta, dist, chunk_id in zip(docs, metas, distances, ids):
                # ChromaDB cosine distance → similarity = 1 - distance
                score = round(max(0.0, 1.0 - dist), 4)
                hits.append(
                    {
                        "content": doc,
                        "source": meta.get("source", ""),
                        "score": score,
                        "chunk_id": chunk_id,
                    }
                )
            return hits

        else:
            return self._tfidf.search(query, top_k=top_k)

    # ------------------------------------------------------------------
    # Management
    # ------------------------------------------------------------------
    def clear(self) -> None:
        """Delete all documents from the collection / index."""
        if self._backend == "chromadb":
            self._chroma_client.delete_collection(self.collection_name)
            self._collection = self._chroma_client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("ChromaDB collection '%s' cleared", self.collection_name)
        else:
            self._tfidf.delete_all()
            logger.info("TF-IDF index cleared")

    def get_stats(self) -> dict[str, Any]:
        """
        Return high-level statistics about the knowledge base.

        Returns
        -------
        dict
            ``{total_chunks, collection_name, backend}``
        """
        if self._backend == "chromadb":
            total = self._collection.count()
        else:
            total = self._tfidf.count

        return {
            "total_chunks": total,
            "collection_name": self.collection_name,
            "backend": self._backend,
        }


# ---------------------------------------------------------------------------
# __main__ – quick smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    RISCV_DIR = r"C:\Users\Alex\Desktop\MatrixFlow-RISCV-Supercomputer"
    QUERY = "Chebyshev routing topology"

    print("=" * 60)
    print("MatrixFlow KnowledgeBase – smoke test")
    print("=" * 60)

    kb = KnowledgeBase(
        persist_dir="./data/chroma_db",
        collection_name="matrixflow_test",
        embed_model="nomic-embed-text",
    )

    print(f"\nIndexing directory: {RISCV_DIR}")
    stats_before = kb.get_stats()
    print(f"Stats before: {stats_before}")

    result = kb.index_directory(RISCV_DIR)
    print(f"\nIndexing result: {json.dumps(result, indent=2)}")

    stats_after = kb.get_stats()
    print(f"Stats after:  {stats_after}")

    print(f"\nSearching for: '{QUERY}'")
    hits = kb.search(QUERY, top_k=5)
    for i, hit in enumerate(hits, 1):
        print(f"\n[{i}] score={hit['score']:.4f} | source={Path(hit['source']).name}")
        print(f"    {hit['content'][:200]}...")

    sys.exit(0)
