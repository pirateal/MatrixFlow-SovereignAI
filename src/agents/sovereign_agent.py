"""
MatrixFlow SovereignAgent
=========================
Top-level autonomous reasoning agent for the MatrixFlow-SovereignAI project.

The SovereignAgent wraps the RAGPipeline with an agentic loop:

1. **Think** – sends the user query to the LLM with a rich system prompt that
   describes available tools.
2. **Parse** – extracts JSON tool-call blocks from the LLM response.
3. **Execute** – runs each requested tool (Python subprocess, file I/O, codebase
   search).
4. **Observe** – collects tool results and feeds them back to the LLM.
5. **Respond** – generates a final, grounded answer.

Persistent memory is stored at ``data/agent_memory.json``.

Example::

    agent = SovereignAgent()
    result = agent.chat("How is Chebyshev distance used in the mesh router?")
    print(result["response"])
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..rag.rag_pipeline import RAGPipeline  # type: ignore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TOOL_DESCRIPTIONS: dict[str, str] = {
    "run_python": (
        "Execute a Python code snippet in a subprocess (timeout 30 s). "
        "Returns stdout + stderr (truncated to 2000 chars). "
        "Use for calculations, data processing, or quick experiments."
    ),
    "read_file": (
        "Read the full content of a file from the local filesystem "
        "(max 10 000 chars). Provide an absolute or relative path."
    ),
    "write_file": (
        "Write text content to a file on the local filesystem. "
        "Creates parent directories if necessary. Returns a confirmation string."
    ),
    "search_codebase": (
        "Semantic search over the indexed MatrixFlow / RISCV-Supercomputer codebase. "
        "Returns the top relevant code snippets with source-file citations. "
        "Use when you need to locate code, understand architecture, or find "
        "implementation details."
    ),
}

SOVEREIGN_SYSTEM_PROMPT = """\
You are the MatrixFlow SovereignAgent — an expert autonomous AI engineer \
specialised in the MatrixFlow-RISCV-Supercomputer project.

## Your Expertise
- **RISCV Supercomputer Architecture**: deep knowledge of custom RISCV cores, \
  pipeline stages, memory hierarchies, and cache coherency protocols.
- **Chebyshev DNA Routing**: you understand Chebyshev-distance-based adaptive \
  routing, its application to mesh/torus network-on-chip topologies, and how it \
  minimises worst-case hop-count in non-uniform traffic patterns.
- **MatrixFlow Inference Engine**: familiarity with the Phase-based Mixture-of-Experts \
  (MoE) dispatcher, the RAG knowledge pipeline, and multi-modal LLM integration via Ollama.
- **Systems Programming**: proficient in Python, C, assembly, Verilog/VHDL, and \
  build toolchains (Make, CMake, Bazel).

## Reasoning Style
Think step-by-step before answering.  For complex questions, break the problem \
into sub-problems, solve each in turn, then synthesise a final answer.  \
Cite retrieved codebase evidence when available.

## Tool Use
When you need to gather information or perform actions, emit a JSON block \
with the following schema:

```json
[
  {"tool": "<tool_name>", "args": {"<arg>": "<value>"}},
  ...
]
```

Available tools:
{tool_list}

Rules:
- Only call tools you genuinely need; do not call them speculatively.
- After receiving tool results (marked **[TOOL RESULT]**), integrate them into \
  your reasoning before producing the final answer.
- If a tool returns an error, report it honestly and try an alternative approach.
- Never fabricate file paths, function names, or data values.

## Output Format
Provide clear, structured Markdown responses.  Use headings, bullet points, \
and code blocks where appropriate.  When citing codebase evidence, include \
the source filename and relevant snippet.
"""


def _format_system_prompt() -> str:
    """Inject tool descriptions into the system prompt."""
    tool_list = "\n".join(
        f"  - **{name}**: {desc}" for name, desc in TOOL_DESCRIPTIONS.items()
    )
    return SOVEREIGN_SYSTEM_PROMPT.format(tool_list=tool_list)


# ---------------------------------------------------------------------------
# SovereignAgent
# ---------------------------------------------------------------------------

class SovereignAgent:
    """
    Autonomous reasoning agent for MatrixFlow.

    Parameters
    ----------
    ollama_url : str
        Ollama API base URL.
    persist_dir : str
        ChromaDB persistence directory (used by :class:`RAGPipeline`).
    memory_path : str
        Path to the JSON file used for conversation memory.
    """

    MEMORY_VERSION = "1.0"
    MAX_TOOL_OUTPUT = 2000  # chars
    MAX_FILE_READ = 10_000  # chars
    TOOL_TIMEOUT = 30  # seconds

    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        persist_dir: str = "./data/chroma_db",
        memory_path: str = "./data/agent_memory.json",
    ) -> None:
        self.pipeline = RAGPipeline(ollama_url=ollama_url, persist_dir=persist_dir)
        self.memory_path = Path(memory_path)
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        self._system_prompt = _format_system_prompt()
        self._memory: dict[str, Any] = {
            "conversations": [],
            "metadata": {
                "version": self.MEMORY_VERSION,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "agent": "SovereignAgent",
            },
        }
        self.load_memory()
        logger.info("SovereignAgent initialised (ollama_url=%s)", ollama_url)

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def run_python(self, code: str) -> str:
        """
        Execute *code* in a fresh Python subprocess.

        Parameters
        ----------
        code : str
            Python source code to run.

        Returns
        -------
        str
            Combined stdout + stderr, truncated to
            :attr:`MAX_TOOL_OUTPUT` characters.
        """
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=self.TOOL_TIMEOUT,
            )
            output = proc.stdout + proc.stderr
        except subprocess.TimeoutExpired:
            output = f"[Error: execution timed out after {self.TOOL_TIMEOUT}s]"
        except Exception as exc:
            output = f"[Error: {exc}]"

        return output[: self.MAX_TOOL_OUTPUT]

    def read_file(self, path: str) -> str:
        """
        Read and return the contents of a file.

        Parameters
        ----------
        path : str
            Path to the file.

        Returns
        -------
        str
            File contents (up to :attr:`MAX_FILE_READ` characters).
        """
        try:
            content = Path(path).read_text(encoding="utf-8", errors="ignore")
            if len(content) > self.MAX_FILE_READ:
                content = content[: self.MAX_FILE_READ] + "\n...[truncated]"
            return content
        except FileNotFoundError:
            return f"[Error: file not found – {path}]"
        except Exception as exc:
            return f"[Error: cannot read {path} – {exc}]"

    def write_file(self, path: str, content: str) -> str:
        """
        Write *content* to *path*, creating parent directories if needed.

        Parameters
        ----------
        path : str
            Destination file path.
        content : str
            Text to write.

        Returns
        -------
        str
            Confirmation message.
        """
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return f"[OK: wrote {len(content)} chars to {path}]"
        except Exception as exc:
            return f"[Error: cannot write {path} – {exc}]"

    def search_codebase(self, query: str) -> str:
        """
        Semantic search over the indexed MatrixFlow codebase.

        Parameters
        ----------
        query : str
            Natural-language search query.

        Returns
        -------
        str
            Formatted top sources with snippets and scores.
        """
        try:
            result = self.pipeline.ask(query, use_rag=True, top_k=5)
            sources = result.get("sources", [])
            if not sources:
                return "[No relevant sources found in codebase index]"

            lines = [f"Found {len(sources)} relevant chunks:\n"]
            for i, src in enumerate(sources, 1):
                lines.append(
                    f"[{i}] {src['file']} (score={src['score']:.3f})\n"
                    f"    {src['snippet'][:300]}"
                )
            return "\n".join(lines)
        except Exception as exc:
            return f"[Error: codebase search failed – {exc}]"

    # ------------------------------------------------------------------
    # Tool dispatch
    # ------------------------------------------------------------------

    _TOOL_CALL_PATTERN = re.compile(
        r"```(?:json)?\s*(\[.*?\])\s*```",
        re.DOTALL,
    )
    # Also accept bare JSON arrays not wrapped in code fences
    _BARE_JSON_PATTERN = re.compile(
        r"(\[\s*\{[^`]*?\}\s*\])",
        re.DOTALL,
    )

    def _parse_tool_calls(self, response: str) -> list[dict[str, Any]]:
        """
        Extract JSON tool-call blocks from the LLM's raw response text.

        Expects blocks like::

            ```json
            [{"tool": "read_file", "args": {"path": "/some/file.py"}}]
            ```

        Parameters
        ----------
        response : str
            Raw LLM output.

        Returns
        -------
        list[dict]
            Parsed tool calls, each with ``tool`` (str) and ``args`` (dict) keys.
            Returns an empty list if none are found or parsing fails.
        """
        candidates: list[str] = []

        # Prefer fenced code blocks
        for match in self._TOOL_CALL_PATTERN.finditer(response):
            candidates.append(match.group(1))

        # Fallback: bare JSON arrays
        if not candidates:
            for match in self._BARE_JSON_PATTERN.finditer(response):
                candidates.append(match.group(1))

        for raw in candidates:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list) and all(
                    isinstance(tc, dict) and "tool" in tc for tc in parsed
                ):
                    # Validate tool names
                    valid = [
                        tc for tc in parsed
                        if tc["tool"] in TOOL_DESCRIPTIONS
                    ]
                    if valid:
                        return valid
            except json.JSONDecodeError:
                logger.debug("JSON parse error on candidate: %s", raw[:200])

        return []

    def _execute_tool(self, tool_call: dict[str, Any]) -> str:
        """
        Dispatch a single parsed tool call to the appropriate method.

        Parameters
        ----------
        tool_call : dict
            Must contain ``tool`` (str) and optionally ``args`` (dict).

        Returns
        -------
        str
            Tool output as a string.
        """
        tool = tool_call.get("tool", "")
        args = tool_call.get("args", {})

        if tool == "run_python":
            return self.run_python(args.get("code", ""))
        elif tool == "read_file":
            return self.read_file(args.get("path", ""))
        elif tool == "write_file":
            return self.write_file(
                args.get("path", ""),
                args.get("content", ""),
            )
        elif tool == "search_codebase":
            return self.search_codebase(args.get("query", ""))
        else:
            return f"[Error: unknown tool '{tool}']"

    # ------------------------------------------------------------------
    # Agentic loop
    # ------------------------------------------------------------------

    def think(self, query: str) -> str:
        """
        Send *query* to the LLM with the sovereign system prompt and tool list.

        Parameters
        ----------
        query : str
            User question or task description.

        Returns
        -------
        str
            Raw LLM response text.
        """
        augmented = (
            f"[System Instructions]\n{self._system_prompt}\n\n"
            f"[User Query]\n{query}"
        )
        result = self.pipeline.ask(augmented, use_rag=False)
        return result.get("response", "")

    def step(
        self,
        query: str,
        image_path: "str | None" = None,
    ) -> dict[str, Any]:
        """
        Execute one full agentic-loop iteration.

        Sequence:

        1. **Think** – call :meth:`think` to get the LLM's initial response.
        2. **Parse** – extract tool calls from the response.
        3. **Execute** – run each tool and collect observations.
        4. **Final response** – if tools were used, make a second LLM call with
           the observations injected; otherwise return the first response.

        Parameters
        ----------
        query : str
            User question or task.
        image_path : str | None
            Optional path to an image (multimodal queries).

        Returns
        -------
        dict
            Keys: ``response``, ``tool_calls``, ``observations``,
            ``phase_idx``, ``model_used``, ``latency``.
        """
        t0 = time.perf_counter()

        # --- Step 1: Think ---------------------------------------------------
        logger.debug("SovereignAgent.step | think: %s...", query[:60])
        initial_response = self.think(query)

        # --- Step 2: Parse tool calls ----------------------------------------
        tool_calls = self._parse_tool_calls(initial_response)
        logger.debug("Parsed %d tool call(s)", len(tool_calls))

        # --- Step 3: Execute tools -------------------------------------------
        observations: list[dict[str, str]] = []
        for tc in tool_calls:
            tool_name = tc.get("tool", "unknown")
            logger.info("Executing tool: %s  args=%s", tool_name, tc.get("args", {}))
            output = self._execute_tool(tc)
            observations.append({"tool": tool_name, "result": output})
            logger.debug("Tool %s → %s...", tool_name, output[:120])

        # --- Step 4: Final response ------------------------------------------
        if observations:
            obs_block = "\n\n".join(
                f"**[TOOL RESULT: {o['tool']}]**\n```\n{o['result']}\n```"
                for o in observations
            )
            followup = (
                f"[System Instructions]\n{self._system_prompt}\n\n"
                f"[Original Query]\n{query}\n\n"
                f"[Your Previous Reasoning]\n{initial_response}\n\n"
                f"[Tool Observations]\n{obs_block}\n\n"
                f"[Instruction]\n"
                f"Using the tool observations above, provide your final, complete answer "
                f"to the original query.  Be thorough and cite specific evidence."
            )
            final_result = self.pipeline.ask(followup, image_path=image_path, use_rag=False)
            final_response = final_result.get("response", initial_response)
            phase_idx = final_result.get("phase_idx", -1)
            model_used = final_result.get("model_used", "unknown")
        else:
            final_response = initial_response
            phase_idx = -1
            model_used = "unknown"

        latency = round(time.perf_counter() - t0, 3)

        return {
            "response": final_response,
            "tool_calls": tool_calls,
            "observations": observations,
            "phase_idx": phase_idx,
            "model_used": model_used,
            "latency": latency,
        }

    # ------------------------------------------------------------------
    # Public chat interface
    # ------------------------------------------------------------------

    def chat(
        self,
        query: str,
        image_path: "str | None" = None,
    ) -> dict[str, Any]:
        """
        Process a user message through the agentic loop and persist to memory.

        Parameters
        ----------
        query : str
            User input.
        image_path : str | None
            Optional image for multimodal queries.

        Returns
        -------
        dict
            Same as :meth:`step`.
        """
        result = self.step(query, image_path=image_path)

        # Persist to memory
        self._memory["conversations"].append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "query": query,
                "response": result["response"],
                "tool_calls": result["tool_calls"],
                "phase": result.get("phase_idx", -1),
                "model_used": result.get("model_used", "unknown"),
                "latency": result.get("latency", 0.0),
            }
        )
        self.save_memory()
        return result

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------

    def save_memory(self) -> None:
        """
        Persist the conversation memory to :attr:`memory_path`.

        Memory schema::

            {
              "conversations": [
                {
                  "timestamp": "<ISO-8601>",
                  "query": "...",
                  "response": "...",
                  "tool_calls": [...],
                  "phase": 0,
                  "model_used": "...",
                  "latency": 1.23
                }
              ],
              "metadata": {
                "version": "1.0",
                "created_at": "<ISO-8601>",
                "agent": "SovereignAgent"
              }
            }
        """
        try:
            self.memory_path.write_text(
                json.dumps(self._memory, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.debug("Memory saved to %s", self.memory_path)
        except Exception as exc:
            logger.warning("Failed to save memory: %s", exc)

    def load_memory(self) -> None:
        """
        Load conversation memory from :attr:`memory_path` if it exists.

        If the file is missing or corrupt the agent starts with a fresh memory.
        """
        if not self.memory_path.exists():
            logger.debug("No existing memory file at %s – starting fresh", self.memory_path)
            return
        try:
            data = json.loads(self.memory_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "conversations" in data:
                self._memory = data
                n = len(self._memory["conversations"])
                logger.info("Loaded %d conversation(s) from memory", n)
        except Exception as exc:
            logger.warning("Failed to load memory from %s: %s – starting fresh", self.memory_path, exc)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover
        n = len(self._memory.get("conversations", []))
        return f"SovereignAgent(conversations={n}, memory={self.memory_path})"


# ---------------------------------------------------------------------------
# __main__ – interactive CLI
# ---------------------------------------------------------------------------

_RESET = "\033[0m"
_BOLD = "\033[1m"
_CYAN = "\033[96m"
_GREEN = "\033[92m"
_YELLOW = "\033[93m"
_RED = "\033[91m"
_MAGENTA = "\033[95m"


def _cprint(color: str, text: str) -> None:
    """Print colourised text (degrades gracefully on non-ANSI terminals)."""
    try:
        print(f"{color}{text}{_RESET}", flush=True)
    except UnicodeEncodeError:
        print(text, flush=True)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s | %(name)s | %(message)s",
    )

    _cprint(_BOLD + _CYAN, "\n╔══════════════════════════════════════╗")
    _cprint(_BOLD + _CYAN, "║  MatrixFlow SovereignAgent CLI v1.0  ║")
    _cprint(_BOLD + _CYAN, "╚══════════════════════════════════════╝\n")

    agent = SovereignAgent(
        ollama_url="http://localhost:11434",
        persist_dir="./data/chroma_db",
        memory_path="./data/agent_memory.json",
    )

    _cprint(_GREEN, "Agent ready.  Type 'exit' or 'quit' to stop.")
    _cprint(_GREEN, "Type 'stats' to show pipeline stats, 'reset' to clear history.\n")

    while True:
        try:
            user_input = input(f"{_BOLD}{_CYAN}You ▶{_RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            _cprint(_YELLOW, "\nInterrupted – goodbye.")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            _cprint(_YELLOW, "Goodbye!")
            break

        if user_input.lower() == "stats":
            agent.pipeline.print_stats()
            continue

        if user_input.lower() == "reset":
            agent.pipeline.reset_conversation()
            _cprint(_GREEN, "Conversation history cleared.")
            continue

        _cprint(_MAGENTA, "\nThinking…\n")

        result = agent.chat(user_input)

        _cprint(_BOLD + _GREEN, f"\nAgent ▶ (model={result.get('model_used','?')}, latency={result.get('latency',0):.2f}s)")
        print(result["response"])

        if result.get("tool_calls"):
            _cprint(_YELLOW, f"\n[Tools used: {[tc['tool'] for tc in result['tool_calls']]}]")

        if result.get("observations"):
            _cprint(_MAGENTA, "\n[Observations]")
            for obs in result["observations"]:
                _cprint(_MAGENTA, f"  {obs['tool']}: {obs['result'][:200]}...")

        print()
