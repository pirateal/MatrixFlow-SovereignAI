#!/usr/bin/env python3
"""
start_chat.py — MatrixFlow SovereignAI Interactive Chat
=========================================================
Launch the full sovereign AI pipeline from the terminal.

Features
--------
- Phase-aware routing (9 expert phases, local-only)
- Optional RAG retrieval over indexed knowledge base
- Slash-command interface (/rag, /phase, /vision, /stats, /reset, /help, /quit)
- ANSI-coloured output: user=cyan, AI=green, phase info=yellow, errors=red
- Latency and word-count display per response
- Graceful Ctrl+C / EOF handling

Usage
-----
    python scripts/start_chat.py
    python scripts/start_chat.py --no-rag
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Project root on sys.path (scripts/ lives one level below project root)
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Optional imports — graceful degradation if RAG not yet installed
# ---------------------------------------------------------------------------
try:
    from src.rag.rag_pipeline import RAGPipeline  # type: ignore
    _RAG_AVAILABLE = True
except ImportError as _rag_import_err:
    _RAG_AVAILABLE = False
    _RAG_IMPORT_MESSAGE = (
        f"RAG pipeline unavailable: {_rag_import_err}\n"
        "Run:  pip install chromadb sentence-transformers\n"
        "Then: python scripts/index_codebase.py"
    )

try:
    from src.router.phase_router import PhaseRouter  # type: ignore
    _ROUTER_AVAILABLE = True
except ImportError:
    _ROUTER_AVAILABLE = False

try:
    from src.multimodal.vision_handler import VisionHandler  # type: ignore
    _VISION_AVAILABLE = True
except ImportError:
    _VISION_AVAILABLE = False

# ---------------------------------------------------------------------------
# ANSI colour constants
# ---------------------------------------------------------------------------
CYAN    = "\033[96m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
RED     = "\033[91m"
BLUE    = "\033[94m"
MAGENTA = "\033[95m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
RESET   = "\033[0m"

# Detect Windows and disable ANSI if the terminal doesn't support it
if sys.platform == "win32":
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except Exception:  # noqa: BLE001
        # Fallback: strip colours
        CYAN = GREEN = YELLOW = RED = BLUE = MAGENTA = BOLD = DIM = RESET = ""


# ---------------------------------------------------------------------------
# Phase metadata table (mirrors default_config.json phase_map)
# ---------------------------------------------------------------------------
PHASE_LABELS: Dict[int, Dict[str, str]] = {
    0: {"label": "General / Catchall",             "model": "gemma4:latest"},
    1: {"label": "Code Generation & Debugging",    "model": "gemma4:latest"},
    2: {"label": "Reasoning & Analysis",           "model": "llama3.1:8b"},
    3: {"label": "Creative Writing & Ideation",    "model": "mistral-nemo:latest"},
    4: {"label": "Math & STEM",                    "model": "llama3.1:8b"},
    5: {"label": "Document Q&A / RAG",             "model": "mistral-nemo:latest"},
    6: {"label": "System & DevOps",                "model": "gemma4:latest"},
    7: {"label": "Vision / Multimodal (Primary)",  "model": "qwen2.5vl:7b"},
    8: {"label": "Vision / Multimodal (Secondary)","model": "llava:7b-v1.6"},
}


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

def print_banner() -> None:
    """Print a stylised ASCII art banner for MatrixFlow SovereignAI."""
    banner = f"""
{BOLD}{MAGENTA}
  ███╗   ███╗ █████╗ ████████╗██████╗ ██╗██╗  ██╗███████╗██╗      ██████╗ ██╗    ██╗
  ████╗ ████║██╔══██╗╚══██╔══╝██╔══██╗██║╚██╗██╔╝██╔════╝██║     ██╔═══██╗██║    ██║
  ██╔████╔██║███████║   ██║   ██████╔╝██║ ╚███╔╝ █████╗  ██║     ██║   ██║██║ █╗ ██║
  ██║╚██╔╝██║██╔══██║   ██║   ██╔══██╗██║ ██╔██╗ ██╔══╝  ██║     ██║   ██║██║███╗██║
  ██║ ╚═╝ ██║██║  ██║   ██║   ██║  ██║██║██╔╝ ██╗██║     ███████╗╚██████╔╝╚███╔███╔╝
  ╚═╝     ╚═╝╚═╝  ╚═╝   ╚═╝   ╚═╝  ╚═╝╚═╝╚═╝  ╚═╝╚═╝     ╚══════╝ ╚═════╝  ╚══╝╚══╝
{RESET}{BOLD}{CYAN}
            ███████╗ ██████╗ ██╗   ██╗███████╗██████╗ ███████╗██╗ ██████╗ ███╗   ██╗ █████╗ ██╗
            ██╔════╝██╔═══██╗██║   ██║██╔════╝██╔══██╗██╔════╝██║██╔════╝ ████╗  ██║██╔══██╗██║
            ███████╗██║   ██║██║   ██║█████╗  ██████╔╝█████╗  ██║██║  ███╗██╔██╗ ██║███████║██║
            ╚════██║██║   ██║╚██╗ ██╔╝██╔══╝  ██╔══██╗██╔══╝  ██║██║   ██║██║╚██╗██║██╔══██║██║
            ███████║╚██████╔╝ ╚████╔╝ ███████╗██║  ██║███████╗██║╚██████╔╝██║ ╚████║██║  ██║██║
            ╚══════╝ ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝╚═╝  ╚═╝╚═╝
{RESET}"""
    print(banner)
    print(f"{BOLD}{DIM}{'─' * 88}{RESET}")
    print(f"{BOLD}{YELLOW}  🛡  Sovereign Local AI  •  RTX 3060 12 GB  •  No Cloud  •  No Telemetry{RESET}")
    print(f"{DIM}{'─' * 88}{RESET}\n")


# ---------------------------------------------------------------------------
# Help text
# ---------------------------------------------------------------------------

def print_help() -> None:
    """Display all available slash commands."""
    cmds = [
        ("/rag on|off",         "Toggle RAG retrieval from the indexed knowledge base"),
        ("/phase <0-8>",        "Force a specific expert phase (overrides auto-routing)"),
        ("/vision <path>",      "Analyze a local image file with the vision models"),
        ("/stats",              "Show routing statistics for this session"),
        ("/reset",              "Clear conversation history (start fresh)"),
        ("/help",               "Show this help message"),
        ("/quit  or  /exit",    "Exit MatrixFlow SovereignAI"),
    ]
    print(f"\n{BOLD}{YELLOW}━━━  Slash Commands  ━━━{RESET}")
    for cmd, desc in cmds:
        print(f"  {CYAN}{cmd:<22}{RESET} — {desc}")
    print()


# ---------------------------------------------------------------------------
# Phase display
# ---------------------------------------------------------------------------

def print_phase_info(result: Dict) -> None:
    """
    Pretty-print routing metadata returned by the pipeline.

    Parameters
    ----------
    result : dict
        Expected keys: ``phase`` (int), ``model`` (str), ``confidence`` (float),
        ``latency_ms`` (float), ``word_count`` (int).
        All keys are optional — missing ones are shown as «unknown».
    """
    phase_id   = result.get("phase", "?")
    model      = result.get("model", "unknown")
    confidence = result.get("confidence")
    latency    = result.get("latency_ms")
    words      = result.get("word_count")

    # Resolve human label
    label = "Unknown"
    if isinstance(phase_id, int) and phase_id in PHASE_LABELS:
        label = PHASE_LABELS[phase_id]["label"]

    conf_str = f"{confidence:.1%}" if confidence is not None else "n/a"
    lat_str  = f"{latency:.0f} ms" if latency is not None else "n/a"
    wc_str   = f"{words} words" if words is not None else ""

    print(
        f"\n{DIM}{'─' * 60}{RESET}\n"
        f"  {YELLOW}⚡ Phase {phase_id}:{RESET} {label}\n"
        f"  {YELLOW}🤖 Model:{RESET} {model}\n"
        f"  {YELLOW}🎯 Confidence:{RESET} {conf_str}   "
        f"{YELLOW}⏱ Latency:{RESET} {lat_str}   "
        f"{DIM}{wc_str}{RESET}\n"
        f"{DIM}{'─' * 60}{RESET}"
    )


# ---------------------------------------------------------------------------
# Session statistics tracker
# ---------------------------------------------------------------------------

class SessionStats:
    """Lightweight in-session statistics tracker."""

    def __init__(self) -> None:
        self.total_queries: int = 0
        self.phase_counts: Dict[int, int] = {}
        self.total_latency_ms: float = 0.0
        self.rag_hits: int = 0
        self.vision_queries: int = 0

    def record(self, phase: int, latency_ms: float, rag_hit: bool = False) -> None:
        self.total_queries += 1
        self.phase_counts[phase] = self.phase_counts.get(phase, 0) + 1
        self.total_latency_ms += latency_ms
        if rag_hit:
            self.rag_hits += 1

    def print_stats(self) -> None:
        if self.total_queries == 0:
            print(f"{YELLOW}No queries yet this session.{RESET}")
            return

        avg_lat = self.total_latency_ms / self.total_queries
        print(f"\n{BOLD}{YELLOW}━━━  Session Statistics  ━━━{RESET}")
        print(f"  Total queries   : {self.total_queries}")
        print(f"  Avg latency     : {avg_lat:.0f} ms")
        print(f"  RAG hits        : {self.rag_hits}")
        print(f"  Vision queries  : {self.vision_queries}")
        print(f"\n  {YELLOW}Phase breakdown:{RESET}")
        for phase_id in sorted(self.phase_counts):
            count = self.phase_counts[phase_id]
            label = PHASE_LABELS.get(phase_id, {}).get("label", "unknown")
            bar = "█" * count
            print(f"    Phase {phase_id:>2}  {bar:<20} ({count})  {DIM}{label}{RESET}")
        print()


# ---------------------------------------------------------------------------
# Main chat loop
# ---------------------------------------------------------------------------

def main(args: argparse.Namespace) -> None:
    """Entry point for the interactive chat session."""
    print_banner()

    # Determine RAG state
    use_rag: bool = not args.no_rag and _RAG_AVAILABLE
    if not args.no_rag and not _RAG_AVAILABLE:
        print(f"{YELLOW}[WARNING] {_RAG_IMPORT_MESSAGE}{RESET}\n")
    elif use_rag:
        print(f"{GREEN}✅ RAG pipeline loaded.{RESET}")
    else:
        print(f"{DIM}ℹ  RAG disabled (--no-rag).{RESET}")

    # Initialise components
    rag: Optional[RAGPipeline] = None
    if use_rag and _RAG_AVAILABLE:
        try:
            rag = RAGPipeline()
        except Exception as exc:  # noqa: BLE001
            print(f"{YELLOW}[WARNING] RAG init failed: {exc}{RESET}")
            use_rag = False

    router = None
    if _ROUTER_AVAILABLE:
        try:
            router = PhaseRouter()
        except Exception:  # noqa: BLE001
            pass

    vision: Optional[VisionHandler] = None
    if _VISION_AVAILABLE:
        try:
            vision = VisionHandler()
        except Exception:  # noqa: BLE001
            pass

    stats = SessionStats()
    history: List[Dict[str, str]] = []
    forced_phase: Optional[int] = None

    print(f"\n{DIM}Type {CYAN}/help{DIM} for commands, {CYAN}/quit{DIM} to exit.{RESET}\n")

    while True:
        # ── prompt ──────────────────────────────────────────────────────────
        try:
            raw = input(f"{BOLD}{CYAN}You ▸{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{YELLOW}Goodbye! 👋{RESET}")
            break

        if not raw:
            continue

        # ── slash commands ──────────────────────────────────────────────────
        lower = raw.lower()

        if lower in ("/quit", "/exit"):
            print(f"\n{YELLOW}Goodbye! Stay sovereign. 👋{RESET}")
            break

        if lower == "/help":
            print_help()
            continue

        if lower == "/reset":
            history.clear()
            forced_phase = None
            print(f"{GREEN}✅ Conversation history cleared.{RESET}\n")
            continue

        if lower == "/stats":
            stats.print_stats()
            continue

        if lower.startswith("/rag "):
            sub = raw.split(None, 1)[1].strip().lower()
            if sub == "on":
                if _RAG_AVAILABLE:
                    use_rag = True
                    if rag is None:
                        try:
                            rag = RAGPipeline()
                        except Exception as exc:  # noqa: BLE001
                            print(f"{RED}[ERROR] RAG init: {exc}{RESET}")
                            use_rag = False
                    if use_rag:
                        print(f"{GREEN}✅ RAG enabled.{RESET}\n")
                else:
                    print(f"{RED}RAG unavailable — {_RAG_IMPORT_MESSAGE}{RESET}\n")
            elif sub == "off":
                use_rag = False
                print(f"{YELLOW}RAG disabled.{RESET}\n")
            else:
                print(f"{RED}Usage: /rag on | off{RESET}\n")
            continue

        if lower.startswith("/phase "):
            try:
                phase_arg = int(raw.split(None, 1)[1].strip())
                if 0 <= phase_arg <= 8:
                    forced_phase = phase_arg
                    info = PHASE_LABELS.get(phase_arg, {})
                    print(
                        f"{GREEN}✅ Forced phase {phase_arg}: "
                        f"{info.get('label','?')} ({info.get('model','?')}){RESET}\n"
                    )
                else:
                    print(f"{RED}Phase must be 0–8.{RESET}\n")
            except (ValueError, IndexError):
                print(f"{RED}Usage: /phase <0-8>{RESET}\n")
            continue

        if lower.startswith("/vision "):
            image_path = raw[len("/vision "):].strip()
            if not _VISION_AVAILABLE or vision is None:
                print(f"{RED}[ERROR] Vision handler unavailable. Check src/multimodal/vision_handler.py.{RESET}\n")
                continue
            print(f"{DIM}Analyzing image: {image_path} …{RESET}")
            t0 = time.perf_counter()
            try:
                result_text = vision.analyze_image(image_path)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                stats.vision_queries += 1
                print(f"\n{GREEN}{result_text}{RESET}")
                print_phase_info({
                    "phase": 7,
                    "model": "qwen2.5vl:7b",
                    "confidence": 1.0,
                    "latency_ms": elapsed_ms,
                    "word_count": len(result_text.split()),
                })
            except Exception as exc:  # noqa: BLE001
                print(f"{RED}[Vision ERROR] {exc}{RESET}")
            print()
            continue

        # ── normal chat query ───────────────────────────────────────────────
        history.append({"role": "user", "content": raw})

        t0 = time.perf_counter()
        response_text: str = ""
        route_result: Dict = {}

        try:
            # RAG context retrieval
            rag_context: str = ""
            rag_hit = False
            if use_rag and rag is not None:
                try:
                    rag_docs = rag.retrieve(raw, top_k=5)
                    if rag_docs:
                        rag_context = "\n\n".join(
                            d.get("content", d) if isinstance(d, dict) else str(d)
                            for d in rag_docs
                        )
                        rag_hit = True
                except Exception:  # noqa: BLE001
                    pass

            # Build prompt (optionally with RAG context)
            prompt = raw
            if rag_context:
                prompt = (
                    f"[Context from knowledge base]\n{rag_context}\n\n"
                    f"[User query]\n{raw}"
                )

            # Route through PhaseRouter or fall back to raw Ollama call
            if router is not None:
                try:
                    route_result = router.route(
                        query=prompt,
                        history=history[:-1],  # exclude current turn
                        forced_phase=forced_phase,
                    )
                    response_text = route_result.get("response", "")
                except Exception as exc:  # noqa: BLE001
                    response_text = f"[Router error: {exc}]"
            else:
                # Minimal fallback — call Ollama directly
                try:
                    from src.router.ollama_client import OllamaClient  # type: ignore
                    _cli = OllamaClient()
                    model = (
                        PHASE_LABELS.get(forced_phase or 0, {}).get("model", "gemma4:latest")
                    )
                    response_text = str(_cli.generate(model=model, prompt=prompt))
                    route_result = {
                        "phase": forced_phase if forced_phase is not None else 0,
                        "model": model,
                        "confidence": None,
                    }
                except Exception as exc:  # noqa: BLE001
                    response_text = f"[ERROR] Could not reach Ollama: {exc}"
                    print(f"{RED}{response_text}{RESET}\n")
                    history.pop()
                    continue

        except Exception as exc:  # noqa: BLE001
            response_text = f"[Unexpected error] {exc}"
            print(f"{RED}{response_text}{RESET}\n")
            history.pop()
            continue

        elapsed_ms = (time.perf_counter() - t0) * 1000
        word_count = len(response_text.split())

        # Add assistant turn to history
        history.append({"role": "assistant", "content": response_text})

        # Record stats
        phase_id = route_result.get("phase", 0)
        if isinstance(phase_id, int):
            stats.record(phase_id, elapsed_ms, rag_hit=rag_hit)

        # ── print response ──────────────────────────────────────────────────
        print(f"\n{BOLD}{GREEN}AI  ▸{RESET}", end=" ")
        print(f"{GREEN}{response_text}{RESET}")

        # Phase info block
        print_phase_info({
            "phase":      route_result.get("phase", 0),
            "model":      route_result.get("model", "unknown"),
            "confidence": route_result.get("confidence"),
            "latency_ms": elapsed_ms,
            "word_count": word_count,
        })
        print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="start_chat",
        description="MatrixFlow SovereignAI — Interactive Chat",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/start_chat.py\n"
            "  python scripts/start_chat.py --no-rag\n"
        ),
    )
    parser.add_argument(
        "--no-rag",
        action="store_true",
        default=False,
        help="Disable RAG retrieval (useful for quick testing).",
    )
    _args = parser.parse_args()
    main(_args)
