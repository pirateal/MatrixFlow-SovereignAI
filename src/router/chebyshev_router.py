"""
MatrixFlow SovereignAI - Chebyshev DNA Router
==============================================
Deterministic, hash-seeded routing of natural-language queries to specialist
AI models using a Chebyshev polynomial basis projected over a random vector.

Algorithm
---------
1.  Build a (NUM_PHASES × DIM) Chebyshev basis matrix once at construction.
2.  For each query, derive a deterministic seed from its MD5 digest.
3.  Generate a DIM-dimensional standard-normal vector from that seed.
4.  Project the basis onto the vector → one scalar activation per phase.
5.  Select the phase with the highest activation; compute a confidence score.

The routing is *deterministic*: identical queries always map to the same phase.

Phase Map
---------
Phase 0 – DeepSeek-R1-Distill-Llama-8B-GGUF:latest  (Reasoning)
Phase 1 – tinyllama:latest                            (Fast)
Phase 2 – gemma4:latest                               (Math/Science)
Phase 3 – deepseek-coder-v2:16b                       (Code)
Phase 4 – mistral-nemo:latest                         (Conversation)
Phase 5 – llama3.1:8b                                 (Creative)
Phase 6 – phi4-mini:latest                            (Instructions)
Phase 7 – qwen2.5vl:7b                                (Multimodal)
Phase 8 – llava:7b-v1.6                               (Vision)
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Phase configuration
# ---------------------------------------------------------------------------

PHASE_MAP: dict[str, dict[str, str]] = {
    "0": {"label": "Reasoning",     "model": "DeepSeek-R1-Distill-Llama-8B-GGUF:latest"},
    "1": {"label": "Fast",          "model": "tinyllama:latest"},
    "2": {"label": "Math/Science",  "model": "gemma4:latest"},
    "3": {"label": "Code",          "model": "deepseek-coder-v2:16b"},
    "4": {"label": "Conversation",  "model": "mistral-nemo:latest"},
    "5": {"label": "Creative",      "model": "llama3.1:8b"},
    "6": {"label": "Instructions",  "model": "phi4-mini:latest"},
    "7": {"label": "Multimodal",    "model": "qwen2.5vl:7b"},
    "8": {"label": "Vision",        "model": "llava:7b-v1.6"},
}


# ---------------------------------------------------------------------------
# ChebyshevDNARouter
# ---------------------------------------------------------------------------

class ChebyshevDNARouter:
    """
    Routes natural-language queries to specialist AI phases using a
    Chebyshev polynomial basis as the routing manifold.

    Attributes
    ----------
    NUM_PHASES : int
        Number of routing phases (9).
    DIM : int
        Dimensionality of the projection space (128).

    Parameters
    ----------
    None – the basis is built deterministically at instantiation time.

    Examples
    --------
    >>> router = ChebyshevDNARouter()
    >>> result = router.route("Explain Fermat's Last Theorem")
    >>> print(result["phase_label"], result["model"])
    """

    NUM_PHASES: int = 9
    DIM: int = 128

    def __init__(self) -> None:
        self._basis: np.ndarray = self._build_chebyshev_basis()

    # ------------------------------------------------------------------
    # Basis construction
    # ------------------------------------------------------------------

    def _build_chebyshev_basis(self) -> np.ndarray:
        """
        Construct the Chebyshev polynomial basis matrix.

        Returns
        -------
        np.ndarray
            Array of shape (NUM_PHASES, DIM).  Row *n* contains
            cos(n · arccos(x)) evaluated at DIM linearly-spaced points
            in [-1, 1], i.e. the *n*-th Chebyshev polynomial of the
            first kind T_n(x).
        """
        x = np.linspace(-1.0, 1.0, self.DIM)          # (DIM,)
        theta = np.arccos(np.clip(x, -1.0, 1.0))       # (DIM,)
        ns = np.arange(self.NUM_PHASES)                 # (NUM_PHASES,)
        # basis[n, i] = cos(n * theta[i])
        basis: np.ndarray = np.cos(np.outer(ns, theta))  # (NUM_PHASES, DIM)
        return basis

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def route(self, query: str) -> dict[str, Any]:
        """
        Route a query string to a specialist AI phase.

        The routing is fully deterministic: the same *query* string will
        always produce the same routing decision regardless of when or
        where it is called.

        Parameters
        ----------
        query : str
            The user's natural-language input.

        Returns
        -------
        dict with keys:
            phase_idx       – int, selected phase index (0-8)
            phase_label     – str, human-readable phase name
            model           – str, Ollama model tag to use
            confidence      – float, max_activation / sum_abs_activations
            activation      – float, raw activation value of chosen phase
            all_activations – list[float], all 9 activation values
        """
        # Deterministic seed from MD5 digest prefix
        seed: int = int(hashlib.md5(query.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        vec: np.ndarray = rng.standard_normal(self.DIM)   # (DIM,)

        activations: np.ndarray = self._basis @ vec        # (NUM_PHASES,)
        phase_idx: int = int(np.argmax(activations))

        phase_cfg: dict[str, str] = PHASE_MAP.get(str(phase_idx), {})
        confidence: float = float(
            np.max(activations) / (np.sum(np.abs(activations)) + 1e-8)
        )

        return {
            "phase_idx":       phase_idx,
            "phase_label":     phase_cfg.get("label", f"Phase-{phase_idx}"),
            "model":           phase_cfg.get("model", "llama3.1:8b"),
            "activation":      float(activations[phase_idx]),
            "confidence":      confidence,
            "all_activations": activations.tolist(),
        }

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def route_batch(self, queries: list[str]) -> list[dict[str, Any]]:
        """
        Route multiple queries at once.

        Parameters
        ----------
        queries : list[str]
            Batch of query strings.

        Returns
        -------
        list[dict]
            One routing result dict per query (same structure as
            :meth:`route`).
        """
        return [self.route(q) for q in queries]

    def phase_info(self, phase_idx: int) -> dict[str, str]:
        """
        Return metadata for a given phase index.

        Parameters
        ----------
        phase_idx : int
            Phase index in the range [0, NUM_PHASES).

        Returns
        -------
        dict with 'label' and 'model' keys, or empty dict if unknown.
        """
        return PHASE_MAP.get(str(phase_idx), {})

    def __repr__(self) -> str:
        return (
            f"ChebyshevDNARouter("
            f"NUM_PHASES={self.NUM_PHASES}, DIM={self.DIM}, "
            f"basis_shape={self._basis.shape})"
        )


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json

    TEST_QUERIES = [
        "Explain the Riemann hypothesis step by step",
        "Write a Python quicksort implementation",
        "What is the capital of France?",
        "Generate a haiku about autumn leaves",
        "Debug this segmentation fault in my C++ code",
        "Describe the process of photosynthesis",
        "How do transformers work in NLP?",
        "Analyze this image of a circuit board",
        "Tell me a funny joke",
        "Solve the integral of x^2 sin(x) dx",
    ]

    router = ChebyshevDNARouter()
    print(router)
    print("=" * 70)
    print(f"{'Query':<45} {'Phase':>5} {'Label':<15} {'Conf':>6}")
    print("-" * 70)

    for q in TEST_QUERIES:
        r = router.route(q)
        truncated = q[:43] + ".." if len(q) > 45 else q
        print(
            f"{truncated:<45} {r['phase_idx']:>5}  "
            f"{r['phase_label']:<15} {r['confidence']:>6.3f}"
        )

    print("=" * 70)
    print("\nSample full result (JSON):")
    sample = router.route(TEST_QUERIES[0])
    sample_display = {k: v for k, v in sample.items() if k != "all_activations"}
    sample_display["all_activations"] = "[...9 floats...]"
    print(json.dumps(sample_display, indent=2))
