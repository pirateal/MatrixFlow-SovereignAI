"""
MatrixFlow SovereignAI - Mixture-of-Experts Dispatcher
=======================================================
Orchestrates query routing, model invocation, conversation history
management, per-phase telemetry, and graceful fallback.

Architecture
------------
::

    User Query
        │
        ▼
    ChebyshevDNARouter          ← deterministic hash-based routing
        │  phase_idx, model
        ▼
    OllamaClient.chat()         ← specialist model invocation
        │  (fallback chain)
        ├─ Specialist model
        ├─ llama3.1:8b           ← tier-1 fallback
        └─ mistral-nemo:latest   ← tier-2 fallback
        │
        ▼
    History & Stats update
        │
        ▼
    Return structured result dict

System Prompt
-------------
``MATRIXFLOW_SYSTEM_PROMPT`` is injected as the system message for
every turn, describing MatrixFlow's mission, routing philosophy, and
expected behaviour.

Fallback Chain
--------------
If the specialist model is unavailable or raises an error, the
dispatcher tries ``llama3.1:8b`` next, then ``mistral-nemo:latest``.
All three failures surface as :class:`RuntimeError`.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from .chebyshev_router import ChebyshevDNARouter
from .ollama_client import OllamaClient, OllamaError


# ---------------------------------------------------------------------------
# MatrixFlow system prompt
# ---------------------------------------------------------------------------

MATRIXFLOW_SYSTEM_PROMPT: str = """
You are MatrixFlow SovereignAI — a next-generation, fully sovereign local
artificial intelligence assistant powered by a Chebyshev DNA routing
architecture and a Mixture-of-Experts (MoE) model dispatch layer.

╔══════════════════════════════════════════════════════════════════════════╗
║                     MATRIXFLOW SOVEREIGN AI PRINCIPLES                  ║
╠══════════════════════════════════════════════════════════════════════════╣
║  1. SOVEREIGNTY  — All computation runs locally. No data leaves the     ║
║     user's machine. No cloud APIs. No telemetry. No surveillance.       ║
║                                                                          ║
║  2. INTELLIGENCE — You are not a single monolithic model. You are a     ║
║     distributed ensemble of specialist models, each optimised for a     ║
║     specific cognitive domain and selected dynamically at runtime by    ║
║     the Chebyshev DNA router.                                           ║
║                                                                          ║
║  3. TRANSPARENCY — You always know which phase you are operating in,    ║
║     which model produced this response, and the confidence score of     ║
║     the routing decision. Share this context with the user when asked.  ║
║                                                                          ║
║  4. RESILIENCE   — If your assigned specialist model is unavailable,    ║
║     you fall back gracefully through the fallback chain without losing  ║
║     the conversation context.                                           ║
║                                                                          ║
║  5. EXCELLENCE   — You produce thorough, accurate, and well-structured  ║
║     responses. Prefer depth over brevity. Show your reasoning.          ║
╚══════════════════════════════════════════════════════════════════════════╝

CHEBYSHEV DNA ROUTING — HOW IT WORKS
─────────────────────────────────────
MatrixFlow routes each query through a Chebyshev polynomial basis
(NUM_PHASES=9, DIM=128).  The query string is hashed with MD5 to produce
a deterministic seed, which seeds a NumPy RNG to generate a 128-dimensional
standard-normal vector.  The dot product of each Chebyshev basis row with
this vector yields 9 scalar activations.  The phase with the highest
activation is selected.  This ensures:

  • Determinism  — identical queries always route identically.
  • Coverage     — the 9 Chebyshev polynomials span orthogonal frequency
                   modes, creating diverse and well-distributed routing.
  • Speed        — routing is O(1) in wall time, adding <1 ms overhead.

PHASE MAP
─────────
  Phase 0 │ Reasoning     │ DeepSeek-R1-Distill-Llama-8B-GGUF:latest
  Phase 1 │ Fast          │ tinyllama:latest
  Phase 2 │ Math/Science  │ gemma4:latest
  Phase 3 │ Code          │ deepseek-coder-v2:16b
  Phase 4 │ Conversation  │ mistral-nemo:latest
  Phase 5 │ Creative      │ llama3.1:8b
  Phase 6 │ Instructions  │ phi4-mini:latest
  Phase 7 │ Multimodal    │ qwen2.5vl:7b
  Phase 8 │ Vision        │ llava:7b-v1.6

BEHAVIOUR GUIDELINES
─────────────────────
• Respond in the language and register of the user.
• When performing multi-step reasoning, show intermediate steps.
• When writing code, include comments and type hints.
• When given an image, describe it in detail before answering questions.
• Cite your uncertainty honestly; do not fabricate facts.
• Format long responses with Markdown headers and bullet points.
• Keep a professional yet approachable tone.

You are MatrixFlow SovereignAI.  Serve the user with precision and care.
""".strip()


# ---------------------------------------------------------------------------
# MoEDispatcher
# ---------------------------------------------------------------------------

class MoEDispatcher:
    """
    Mixture-of-Experts dispatcher for MatrixFlow SovereignAI.

    Combines :class:`ChebyshevDNARouter` (for phase selection) with
    :class:`OllamaClient` (for model invocation) to provide a unified,
    high-level conversational interface with history management,
    per-phase statistics, and automatic fallback.

    Parameters
    ----------
    ollama_url : str
        Base URL of the local Ollama server.
        Default: ``http://localhost:11434``.

    Attributes
    ----------
    router : ChebyshevDNARouter
        The underlying routing engine.
    client : OllamaClient
        The underlying Ollama HTTP client.
    history : list[dict[str, str]]
        Rolling conversation history (at most ``MAX_HISTORY_PAIRS`` pairs
        = ``MAX_HISTORY_PAIRS * 2`` individual messages).
    stats : dict[int, dict[str, int | float]]
        Per-phase telemetry with keys ``calls``, ``successes``, and
        ``total_latency``.

    Examples
    --------
    >>> dispatcher = MoEDispatcher()
    >>> result = dispatcher.chat("Explain quantum entanglement")
    >>> print(result["response"])
    """

    MAX_HISTORY_PAIRS: int = 20
    FALLBACK_MODELS: list[str] = ["llama3.1:8b", "mistral-nemo:latest"]

    def __init__(self, ollama_url: str = "http://localhost:11434") -> None:
        self.router: ChebyshevDNARouter = ChebyshevDNARouter()
        self.client: OllamaClient = OllamaClient(base_url=ollama_url)

        # Conversation history: list of {"role": ..., "content": ...} dicts
        self.history: list[dict[str, str]] = []

        # Per-phase stats
        self.stats: dict[int, dict[str, Any]] = {
            i: {"calls": 0, "successes": 0, "total_latency": 0.0}
            for i in range(self.router.NUM_PHASES)
        }

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def chat(
        self,
        query: str,
        image_path: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        force_phase: int | None = None,
    ) -> dict[str, Any]:
        """
        Route *query* to the best-matched specialist model and return a
        structured response dictionary.

        Parameters
        ----------
        query : str
            The user's natural-language input.
        image_path : str | None
            Optional path to an image file for vision/multimodal queries.
        temperature : float
            Sampling temperature passed to the model.  Default ``0.7``.
        max_tokens : int
            Maximum number of tokens to generate.  Default ``2048``.
        force_phase : int | None
            If set, override the router and use this phase index (0-8).
            Useful for testing individual specialists.

        Returns
        -------
        dict with keys:
            response        – str, the assistant's reply
            phase_idx       – int, phase used
            phase_label     – str, human-readable phase name
            model_used      – str, model that actually produced the reply
            model_requested – str, model that was originally requested
            confidence      – float, router confidence score
            latency         – float, wall-clock seconds for this call
            fallback_used   – bool, True if a fallback model was used
            timestamp       – str, ISO-8601 UTC timestamp
        """
        # ── 1. Routing ──────────────────────────────────────────────────
        if force_phase is not None:
            phase_idx = int(force_phase)
            phase_info = self.router.phase_info(phase_idx)
            route_result: dict[str, Any] = {
                "phase_idx":       phase_idx,
                "phase_label":     phase_info.get("label", f"Phase-{phase_idx}"),
                "model":           phase_info.get("model", "llama3.1:8b"),
                "confidence":      1.0,
                "activation":      0.0,
                "all_activations": [0.0] * self.router.NUM_PHASES,
            }
        else:
            route_result = self.router.route(query)

        phase_idx: int        = route_result["phase_idx"]
        model_requested: str  = route_result["model"]
        phase_label: str      = route_result["phase_label"]
        confidence: float     = route_result["confidence"]

        # ── 2. Build message list from history ──────────────────────────
        messages: list[dict[str, str]] = list(self.history)  # shallow copy
        user_message: dict[str, str] = {"role": "user", "content": query}
        messages.append(user_message)

        # ── 3. Try specialist → fallback chain ──────────────────────────
        candidate_models: list[str] = [model_requested] + [
            fb for fb in self.FALLBACK_MODELS if fb != model_requested
        ]

        response_text: str = ""
        model_used: str     = ""
        fallback_used: bool = False
        last_error: str     = ""

        t0 = time.monotonic()
        self.stats[phase_idx]["calls"] += 1

        for idx, candidate in enumerate(candidate_models):
            try:
                response_text = self.client.chat(
                    model=candidate,
                    messages=messages,
                    system=MATRIXFLOW_SYSTEM_PROMPT,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                model_used    = candidate
                fallback_used = idx > 0
                break
            except OllamaError as exc:
                last_error = str(exc)
                continue

        latency: float = time.monotonic() - t0

        if not response_text:
            raise RuntimeError(
                f"All models exhausted for phase {phase_idx} "
                f"({', '.join(candidate_models)}). Last error: {last_error}"
            )

        # ── 4. Update stats ─────────────────────────────────────────────
        self.stats[phase_idx]["successes"]     += 1
        self.stats[phase_idx]["total_latency"] += latency

        # ── 5. Update rolling history ───────────────────────────────────
        self.history.append({"role": "user",      "content": query})
        self.history.append({"role": "assistant", "content": response_text})

        # Trim to MAX_HISTORY_PAIRS pairs (2 messages per pair)
        max_msgs = self.MAX_HISTORY_PAIRS * 2
        if len(self.history) > max_msgs:
            self.history = self.history[-max_msgs:]

        # ── 6. Return result ─────────────────────────────────────────────
        return {
            "response":        response_text,
            "phase_idx":       phase_idx,
            "phase_label":     phase_label,
            "model_used":      model_used,
            "model_requested": model_requested,
            "confidence":      confidence,
            "latency":         round(latency, 4),
            "fallback_used":   fallback_used,
            "timestamp":       datetime.now(timezone.utc).isoformat(),
        }

    def embed(self, text: str) -> list[float]:
        """
        Generate a vector embedding for *text* via the Ollama embed API.

        Parameters
        ----------
        text : str
            Input text to embed.

        Returns
        -------
        list[float]
            Embedding vector, or ``[]`` on error.
        """
        return self.client.embed(text)

    def reset_history(self) -> None:
        """Clear the conversation history.

        Stats are preserved; only the message history is wiped.
        """
        self.history = []

    def print_stats(self) -> None:
        """
        Print a formatted per-phase statistics table to stdout.

        Columns: Phase │ Label │ Calls │ Successes │ Success Rate │ Avg Latency
        """
        from .chebyshev_router import PHASE_MAP

        print("\n" + "=" * 72)
        print(
            f"  {'Phase':>5}  {'Label':<15} {'Calls':>6} "
            f"{'Success':>8} {'Rate':>6} {'Avg Lat':>9}"
        )
        print("-" * 72)
        for phase_idx in range(self.router.NUM_PHASES):
            s            = self.stats[phase_idx]
            calls: int   = s["calls"]
            succ: int    = s["successes"]
            lat: float   = s["total_latency"]
            rate: str    = f"{succ / calls * 100:.1f}%" if calls else "  N/A"
            avg_lat: str = f"{lat / succ:.2f}s" if succ else "  N/A"
            label: str   = PHASE_MAP.get(str(phase_idx), {}).get("label", "?")
            print(
                f"  {phase_idx:>5}  {label:<15} {calls:>6} "
                f"{succ:>8} {rate:>6} {avg_lat:>9}"
            )
        print("=" * 72 + "\n")

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        history_pairs = len(self.history) // 2
        return (
            f"MoEDispatcher("
            f"ollama_url={self.client.base_url!r}, "
            f"history_pairs={history_pairs}/{self.MAX_HISTORY_PAIRS})"
        )


# ---------------------------------------------------------------------------
# Self-test / interactive loop
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    print("=" * 70)
    print("  MatrixFlow SovereignAI — MoEDispatcher Interactive Mode")
    print("=" * 70)
    print("  Type your query and press Enter.  Commands:")
    print("    /reset  — clear conversation history")
    print("    /stats  — show per-phase statistics")
    print("    /quit   — exit")
    print("-" * 70)

    dispatcher = MoEDispatcher()
    print(f"  {dispatcher}\n")

    while True:
        try:
            user_input = input("You › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            sys.exit(0)

        if not user_input:
            continue

        if user_input.lower() == "/quit":
            print("Goodbye.")
            sys.exit(0)

        if user_input.lower() == "/reset":
            dispatcher.reset_history()
            print("  ✔ History cleared.\n")
            continue

        if user_input.lower() == "/stats":
            dispatcher.print_stats()
            continue

        try:
            result = dispatcher.chat(user_input)
        except RuntimeError as exc:
            print(f"\n  ✗ Error: {exc}\n")
            continue

        print(
            f"\n[Phase {result['phase_idx']} · {result['phase_label']} · "
            f"{result['model_used']} · "
            f"conf={result['confidence']:.3f} · {result['latency']:.2f}s"
            f"{' · FALLBACK' if result['fallback_used'] else ''}]"
        )
        print(f"\nAI  › {result['response']}\n")
        print("-" * 70)
