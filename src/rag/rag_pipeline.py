"""
MatrixFlow RAGPipeline
======================
Retrieval-Augmented Generation pipeline that combines semantic search over the
MatrixFlow / RISCV-Supercomputer codebase (via KnowledgeBase) with the
Mixture-of-Experts dispatcher (MoEDispatcher) to route each augmented query to
the best available LLM phase.

Typical usage::

    pipeline = RAGPipeline()
    pipeline.index_directory(r"C:\\Users\\Alex\\Desktop\\MatrixFlow-RISCV-Supercomputer")
    result = pipeline.ask("How does Chebyshev routing work?")
    print(result["response"])
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from .knowledge_base import KnowledgeBase
from ..router.moe_dispatcher import MoEDispatcher  # type: ignore

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    High-level Retrieval-Augmented Generation pipeline.

    Combines :class:`KnowledgeBase` (semantic retrieval) with
    :class:`MoEDispatcher` (model routing) to answer questions with
    grounded, citation-backed responses.

    Parameters
    ----------
    ollama_url : str
        Base URL for the Ollama API.
    persist_dir : str
        Directory used by ChromaDB (or TF-IDF fallback) to persist the index.
    """

    # Context block template injected before the user query
    _RAG_CONTEXT_TEMPLATE = (
        "### Retrieved Context (from MatrixFlow codebase)\n\n"
        "{context_blocks}\n\n"
        "---\n\n"
        "### User Question\n\n"
        "{query}"
    )

    _CHUNK_TEMPLATE = "[{n}] (source: {source}, relevance: {score:.3f})\n{content}"

    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        persist_dir: str = "./data/chroma_db",
    ) -> None:
        self.kb = KnowledgeBase(
            persist_dir=persist_dir,
            collection_name="matrixflow",
            embed_model="nomic-embed-text",
        )
        self.dispatcher = MoEDispatcher(base_url=ollama_url)
        logger.info(
            "RAGPipeline ready (ollama_url=%s, persist_dir=%s)", ollama_url, persist_dir
        )

    # ------------------------------------------------------------------
    # Core RAG method
    # ------------------------------------------------------------------
    def ask(
        self,
        query: str,
        image_path: "str | None" = None,
        use_rag: bool = True,
        top_k: int = 5,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> dict[str, Any]:
        """
        Ask the pipeline a question, optionally grounding the answer in the
        indexed codebase.

        Parameters
        ----------
        query : str
            The user's natural-language question.
        image_path : str | None
            Optional path to an image for multimodal queries.
        use_rag : bool
            Whether to prepend retrieved context to the query before
            dispatching to the LLM.
        top_k : int
            Maximum number of knowledge base chunks to retrieve.
        temperature : float
            Sampling temperature passed to the LLM.
        max_tokens : int
            Maximum tokens the LLM may generate.

        Returns
        -------
        dict
            Keys: ``response``, ``sources``, ``phase_idx``, ``phase_label``,
            ``model_used``, ``latency``, ``rag_used``, ``chunks_retrieved``.
        """
        t0 = time.perf_counter()

        sources: list[dict[str, Any]] = []
        chunks_retrieved = 0
        augmented_query = query

        # --- Retrieval -------------------------------------------------------
        if use_rag:
            try:
                hits = self.kb.search(query, top_k=top_k)
            except Exception as exc:
                logger.warning("Knowledge base search failed: %s", exc)
                hits = []

            if hits:
                chunks_retrieved = len(hits)
                context_blocks = "\n\n".join(
                    self._CHUNK_TEMPLATE.format(
                        n=i + 1,
                        source=Path(h["source"]).name if h.get("source") else "unknown",
                        score=h.get("score", 0.0),
                        content=h["content"][:800],  # truncate very long chunks
                    )
                    for i, h in enumerate(hits)
                )
                augmented_query = self._RAG_CONTEXT_TEMPLATE.format(
                    context_blocks=context_blocks,
                    query=query,
                )

                # Build citations list
                sources = [
                    {
                        "file": Path(h["source"]).name if h.get("source") else "unknown",
                        "snippet": h["content"][:200].replace("\n", " "),
                        "score": round(h.get("score", 0.0), 4),
                    }
                    for h in hits
                ]
                logger.debug(
                    "RAG retrieved %d chunks for query '%s...'", chunks_retrieved, query[:40]
                )

        # --- Dispatch to LLM -------------------------------------------------
        try:
            llm_result = self.dispatcher.chat(
                message=augmented_query,
                image_path=image_path,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            logger.error("MoEDispatcher.chat() failed: %s", exc)
            llm_result = {
                "response": f"[Error: LLM dispatch failed – {exc}]",
                "phase_idx": -1,
                "phase_label": "error",
                "model_used": "none",
                "latency": 0.0,
            }

        latency = round(time.perf_counter() - t0, 3)

        return {
            "response": llm_result.get("response", ""),
            "sources": sources,
            "phase_idx": llm_result.get("phase_idx", -1),
            "phase_label": llm_result.get("phase_label", "unknown"),
            "model_used": llm_result.get("model_used", "unknown"),
            "latency": latency,
            "rag_used": use_rag and chunks_retrieved > 0,
            "chunks_retrieved": chunks_retrieved,
        }

    # ------------------------------------------------------------------
    # Delegation helpers
    # ------------------------------------------------------------------
    def index_directory(
        self,
        path: "str | Path",
        extensions: "list[str] | None" = None,
    ) -> dict[str, Any]:
        """
        Index all matching files in *path* into the knowledge base.

        Parameters
        ----------
        path : str | Path
            Root directory to scan recursively.
        extensions : list[str] | None
            File extensions to index.  Defaults to
            ``['.py', '.md', '.txt', '.json']``.

        Returns
        -------
        dict
            ``{files_indexed, chunks_total, errors}``
        """
        kwargs: dict[str, Any] = {"path": path}
        if extensions is not None:
            kwargs["extensions"] = extensions
        return self.kb.index_directory(**kwargs)

    def reset_conversation(self) -> None:
        """
        Clear the MoEDispatcher's conversation history.

        Delegates to :meth:`MoEDispatcher.reset_history`.
        """
        self.dispatcher.reset_history()
        logger.info("Conversation history reset")

    def print_stats(self) -> None:
        """
        Print dispatcher routing statistics to stdout.

        Delegates to :meth:`MoEDispatcher.print_stats`.
        """
        self.dispatcher.print_stats()

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------
    def __repr__(self) -> str:  # pragma: no cover
        kb_stats = self.kb.get_stats()
        return (
            f"RAGPipeline("
            f"backend={kb_stats['backend']!r}, "
            f"chunks={kb_stats['total_chunks']})"
        )


# ---------------------------------------------------------------------------
# __main__ – quick smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

    RISCV_DIR = r"C:\Users\Alex\Desktop\MatrixFlow-RISCV-Supercomputer"
    QUESTION = "Explain how Chebyshev distance routing is implemented in the RISCV supercomputer topology."

    print("=" * 70)
    print("MatrixFlow RAGPipeline – smoke test")
    print("=" * 70)

    pipeline = RAGPipeline(
        ollama_url="http://localhost:11434",
        persist_dir="./data/chroma_db",
    )

    print(f"\n[1] Indexing {RISCV_DIR} ...")
    index_result = pipeline.index_directory(RISCV_DIR)
    print(f"    → {index_result}")

    print(f"\n[2] Asking: '{QUESTION}'")
    result = pipeline.ask(QUESTION, use_rag=True, top_k=5)

    print(f"\n[RESPONSE] (phase={result['phase_label']}, model={result['model_used']}, latency={result['latency']}s)")
    print(result["response"])

    if result["sources"]:
        print("\n[SOURCES]")
        for i, src in enumerate(result["sources"], 1):
            print(f"  [{i}] {src['file']} (score={src['score']:.3f}) – {src['snippet'][:100]}...")

    print(f"\n[STATS] rag_used={result['rag_used']}, chunks_retrieved={result['chunks_retrieved']}")

    sys.exit(0)
