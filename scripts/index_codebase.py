#!/usr/bin/env python3
"""
index_codebase.py — MatrixFlow SovereignAI Knowledge-Base Indexer
==================================================================
One-shot script to scan a source directory and index all matching
files into the ChromaDB knowledge base used by the RAG pipeline.

Default source: C:\\Users\\Alex\\Desktop\\MatrixFlow-RISCV-Supercomputer

Usage
-----
    python scripts/index_codebase.py
    python scripts/index_codebase.py --source /path/to/codebase
    python scripts/index_codebase.py --clear
    python scripts/index_codebase.py --extensions py,md,txt
    python scripts/index_codebase.py --source /alt/path --clear --extensions py,md

Exit codes: 0 = success, 1 = partial failure, 2 = critical error.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

# ---------------------------------------------------------------------------
# Project root on sys.path
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# KnowledgeBase import (hard-fail if unavailable)
# ---------------------------------------------------------------------------
try:
    from src.rag.knowledge_base import KnowledgeBase  # type: ignore
except ImportError as _kb_err:
    print(
        f"[CRITICAL] Cannot import KnowledgeBase: {_kb_err}\n"
        "Ensure ChromaDB and the project dependencies are installed:\n"
        "  pip install chromadb sentence-transformers\n",
        file=sys.stderr,
    )
    sys.exit(2)

# ---------------------------------------------------------------------------
# ANSI colours (Windows-safe)
# ---------------------------------------------------------------------------
if sys.platform == "win32":
    try:
        import ctypes
        ctypes.windll.kernel32.SetConsoleMode(  # type: ignore[attr-defined]
            ctypes.windll.kernel32.GetStdHandle(-11), 7  # type: ignore[attr-defined]
        )
        _ANSI = True
    except Exception:  # noqa: BLE001
        _ANSI = False
else:
    _ANSI = True

def _c(code: str, text: str) -> str:
    return f"{code}{text}\033[0m" if _ANSI else text

CYAN    = "\033[96m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
RED     = "\033[91m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
RESET   = "\033[0m"

# ---------------------------------------------------------------------------
# Hardcoded default source directory
# ---------------------------------------------------------------------------
DEFAULT_SOURCE_DIR = r"C:\Users\Alex\Desktop\MatrixFlow-RISCV-Supercomputer"
DEFAULT_EXTENSIONS = ["py", "md"]

# Approximate tokens-per-character ratio for estimation
_CHARS_PER_TOKEN = 4


# ---------------------------------------------------------------------------
# Pure-Python progress bar
# ---------------------------------------------------------------------------

def print_progress(
    current: int,
    total: int,
    prefix: str = "",
    width: int = 40,
    suffix: str = "",
) -> None:
    """
    Print an in-place progress bar to stdout.

    Parameters
    ----------
    current : int
        Number of items completed so far.
    total : int
        Total number of items.
    prefix : str
        Text displayed to the left of the bar.
    width : int
        Width of the filled portion of the bar in characters.
    suffix : str
        Additional text appended after the percentage.
    """
    if total == 0:
        pct = 100.0
        filled = width
    else:
        pct = current / total * 100
        filled = int(width * current / total)

    bar_filled = "█" * filled
    bar_empty  = "░" * (width - filled)

    if _ANSI:
        bar_str = f"{GREEN}{bar_filled}{DIM}{bar_empty}{RESET}"
    else:
        bar_str = bar_filled + bar_empty

    line = f"\r{prefix}[{bar_str}] {pct:5.1f}% ({current}/{total}) {suffix}"
    sys.stdout.write(line)
    sys.stdout.flush()

    if current >= total:
        sys.stdout.write("\n")
        sys.stdout.flush()


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

def print_header() -> None:
    """Print the indexer header banner."""
    print(f"\n{BOLD}{CYAN}")
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║         MatrixFlow SovereignAI — Codebase Indexer           ║")
    print("║         RAG Knowledge-Base Builder  •  Local Only           ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print(f"{RESET}")


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def discover_files(
    source_dir: Path,
    extensions: List[str],
) -> List[Path]:
    """
    Recursively collect all files matching *extensions* under *source_dir*.

    Parameters
    ----------
    source_dir : Path
        Root directory to scan.
    extensions : List[str]
        File extensions to include (without leading dot, e.g. ``['py', 'md']``).

    Returns
    -------
    List[Path]
        Sorted list of matching file paths.
    """
    normalised = {f".{ext.lstrip('.')}" for ext in extensions}
    found: List[Path] = []

    for root, dirs, files in os.walk(source_dir):
        # Skip common noise directories
        dirs[:] = [
            d for d in dirs
            if d not in {
                ".git", "__pycache__", ".venv", "venv", "env",
                "node_modules", ".mypy_cache", ".pytest_cache",
                "dist", "build", ".tox", "chroma_db", "data",
            }
        ]
        for fname in files:
            p = Path(root) / fname
            if p.suffix.lower() in normalised:
                found.append(p)

    return sorted(found)


# ---------------------------------------------------------------------------
# Report table
# ---------------------------------------------------------------------------

def print_final_report(
    files_indexed: int,
    files_failed: int,
    chunks_total: int,
    tokens_estimated: int,
    elapsed_seconds: float,
    source_dir: Path,
    persist_dir: str,
) -> None:
    """Print a formatted summary table after indexing completes."""
    minutes, seconds = divmod(int(elapsed_seconds), 60)
    time_str = f"{minutes}m {seconds}s" if minutes else f"{seconds}s"
    files_total = files_indexed + files_failed

    sep = "─" * 50
    print(f"\n{BOLD}{CYAN}{'═' * 50}{RESET}")
    print(f"{BOLD}  Indexing Complete — Final Report{RESET}")
    print(f"{DIM}{sep}{RESET}")
    print(f"  {'Source directory':<24}: {source_dir}")
    print(f"  {'Persist directory':<24}: {persist_dir}")
    print(f"{DIM}{sep}{RESET}")
    print(f"  {'Files discovered':<24}: {files_total}")
    print(f"  {'Files indexed':<24}: {GREEN}{files_indexed}{RESET}")
    print(f"  {'Files failed':<24}: {(RED if files_failed else DIM)}{files_failed}{RESET}")
    print(f"  {'Total chunks':<24}: {chunks_total}")
    print(f"  {'Tokens (estimated)':<24}: {tokens_estimated:,}")
    print(f"  {'Time elapsed':<24}: {time_str}")
    print(f"{BOLD}{CYAN}{'═' * 50}{RESET}\n")

    if files_failed:
        print(
            f"{YELLOW}⚠  {files_failed} file(s) could not be indexed. "
            f"Check stderr for details.{RESET}\n"
        )
    else:
        print(f"{GREEN}✅ All files indexed successfully.{RESET}\n")


# ---------------------------------------------------------------------------
# Core indexing logic
# ---------------------------------------------------------------------------

def run_indexing(
    source_dir: Path,
    persist_dir: str,
    extensions: List[str],
    clear_existing: bool,
) -> int:
    """
    Main indexing workflow.

    Parameters
    ----------
    source_dir : Path
        Directory to scan for source files.
    persist_dir : str
        ChromaDB persistence directory.
    extensions : List[str]
        File extensions to index.
    clear_existing : bool
        If ``True``, wipe the existing collection before indexing.

    Returns
    -------
    int
        Exit code: 0 for full success, 1 for partial failure.
    """
    print_header()

    # Validate source directory
    if not source_dir.exists():
        print(f"{RED}[ERROR] Source directory not found: {source_dir}{RESET}", file=sys.stderr)
        return 2
    if not source_dir.is_dir():
        print(f"{RED}[ERROR] Source path is not a directory: {source_dir}{RESET}", file=sys.stderr)
        return 2

    print(f"  {YELLOW}Source   :{RESET} {source_dir}")
    print(f"  {YELLOW}Persist  :{RESET} {persist_dir}")
    print(f"  {YELLOW}Types    :{RESET} {', '.join(f'.{e}' for e in extensions)}")
    print(f"  {YELLOW}Clear DB :{RESET} {clear_existing}\n")

    # Initialise KnowledgeBase
    print(f"{DIM}Initialising knowledge base …{RESET}")
    try:
        kb = KnowledgeBase(persist_dir=persist_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"{RED}[ERROR] KnowledgeBase init failed: {exc}{RESET}", file=sys.stderr)
        return 2

    if clear_existing:
        print(f"{YELLOW}Clearing existing index …{RESET}")
        try:
            kb.clear()
            print(f"{GREEN}✅ Index cleared.{RESET}\n")
        except Exception as exc:  # noqa: BLE001
            print(f"{YELLOW}[WARNING] Could not clear index: {exc}{RESET}", file=sys.stderr)

    # Discover files
    print(f"{DIM}Scanning for files …{RESET}")
    files: List[Path] = discover_files(source_dir, extensions)
    total = len(files)

    if total == 0:
        print(
            f"{YELLOW}No files found matching extensions "
            f"{[f'.{e}' for e in extensions]} in {source_dir}.{RESET}"
        )
        return 0

    ext_breakdown: dict = {}
    for f in files:
        ext = f.suffix.lower()
        ext_breakdown[ext] = ext_breakdown.get(ext, 0) + 1

    print(f"\n{BOLD}Found {total} file(s):{RESET}")
    for ext, count in sorted(ext_breakdown.items()):
        print(f"    {ext:<8} {count}")
    print()

    # Index each file
    files_indexed = 0
    files_failed  = 0
    chunks_total  = 0
    tokens_estimated = 0
    failed_files: List[Tuple[Path, str]] = []

    t_start = time.perf_counter()

    for idx, fpath in enumerate(files, start=1):
        rel = fpath.relative_to(source_dir) if fpath.is_relative_to(source_dir) else fpath.name
        print_progress(
            idx - 1,
            total,
            prefix=f"  Indexing ",
            width=38,
            suffix=f"  {str(rel)[:35]:<35}",
        )

        try:
            content = fpath.read_text(encoding="utf-8", errors="replace")
            if not content.strip():
                # Skip empty files silently
                print_progress(idx, total, prefix="  Indexing ", width=38, suffix=" (skipped empty)")
                continue

            result = kb.add_document(
                content=content,
                metadata={
                    "source": str(fpath),
                    "filename": fpath.name,
                    "extension": fpath.suffix.lower(),
                    "relative_path": str(rel),
                },
            )

            # KnowledgeBase.add_document() may return chunk count or a dict
            if isinstance(result, int):
                n_chunks = result
            elif isinstance(result, dict):
                n_chunks = result.get("chunks", 1)
            else:
                n_chunks = 1

            chunks_total     += n_chunks
            tokens_estimated += len(content) // _CHARS_PER_TOKEN
            files_indexed    += 1

        except Exception as exc:  # noqa: BLE001
            files_failed += 1
            failed_files.append((fpath, str(exc)))
            print(
                f"\n{RED}  [FAIL] {fpath.name}: {exc}{RESET}",
                file=sys.stderr,
            )

    elapsed = time.perf_counter() - t_start

    # Ensure progress bar ends on a complete line
    if files_indexed + files_failed < total:
        print_progress(total, total, prefix="  Indexing ", width=38)

    # Final report
    print_final_report(
        files_indexed=files_indexed,
        files_failed=files_failed,
        chunks_total=chunks_total,
        tokens_estimated=tokens_estimated,
        elapsed_seconds=elapsed,
        source_dir=source_dir,
        persist_dir=persist_dir,
    )

    if failed_files:
        print(f"{RED}Failed files:{RESET}")
        for fp, reason in failed_files:
            print(f"  • {fp}  →  {reason}", file=sys.stderr)
        print()

    return 1 if files_failed else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="index_codebase",
        description="MatrixFlow SovereignAI — Index a codebase into the RAG knowledge base.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/index_codebase.py\n"
            "  python scripts/index_codebase.py --source /alt/repo\n"
            "  python scripts/index_codebase.py --clear\n"
            "  python scripts/index_codebase.py --extensions py,md,txt\n"
        ),
    )
    parser.add_argument(
        "--source",
        metavar="DIR",
        default=DEFAULT_SOURCE_DIR,
        help=(
            f"Root directory to scan (default: {DEFAULT_SOURCE_DIR})."
        ),
    )
    parser.add_argument(
        "--persist-dir",
        metavar="DIR",
        default="./data/chroma_db",
        help="ChromaDB persist directory (default: ./data/chroma_db).",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        default=False,
        help="Clear the existing index before re-indexing.",
    )
    parser.add_argument(
        "--extensions",
        metavar="EXT[,EXT...]",
        default=",".join(DEFAULT_EXTENSIONS),
        help=(
            f"Comma-separated file extensions to index, without dots "
            f"(default: {','.join(DEFAULT_EXTENSIONS)})."
        ),
    )
    return parser


if __name__ == "__main__":
    _parser = build_parser()
    _args = _parser.parse_args()

    _source = Path(_args.source).resolve()
    _extensions = [e.strip().lstrip(".") for e in _args.extensions.split(",") if e.strip()]

    if not _extensions:
        print(f"{RED}[ERROR] No valid extensions specified.{RESET}", file=sys.stderr)
        sys.exit(2)

    _code = run_indexing(
        source_dir=_source,
        persist_dir=_args.persist_dir,
        extensions=_extensions,
        clear_existing=_args.clear,
    )
    sys.exit(_code)
