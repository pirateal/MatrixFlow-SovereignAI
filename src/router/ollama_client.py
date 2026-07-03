"""
MatrixFlow SovereignAI - Ollama HTTP Client
===========================================
A zero-dependency (stdlib-only) client for the Ollama REST API.

Supports:
* Model listing and availability checking
* Text generation  (``/api/generate``)
* Multi-turn chat  (``/api/chat``)
* Embedding        (``/api/embeddings``)
* Optional image attachment (base64-encoded) for multimodal models

All network I/O uses :mod:`urllib.request` so no third-party packages are
required.  Errors surface as :class:`OllamaError` (a subclass of
:class:`RuntimeError`) with human-readable messages.

Usage example
-------------
>>> client = OllamaClient()
>>> print(client.list_models())
>>> response = client.generate("llama3.1:8b", "Hello, world!")
>>> print(response)
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class OllamaError(RuntimeError):
    """Raised when the Ollama API returns an error or is unreachable."""


# ---------------------------------------------------------------------------
# OllamaClient
# ---------------------------------------------------------------------------

class OllamaClient:
    """
    Lightweight, stdlib-only HTTP client for the Ollama local AI server.

    Parameters
    ----------
    base_url : str
        Base URL of the running Ollama instance.
        Default: ``http://localhost:11434``.
    timeout : int
        Socket timeout in seconds for each request.
        Default: ``120``.

    Raises
    ------
    OllamaError
        On any network or API-level failure (unless otherwise documented).
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: int = 120,
    ) -> None:
        self.base_url: str = base_url.rstrip("/")
        self.timeout: int = timeout

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _request(
        self,
        endpoint: str,
        payload: dict[str, Any] | None = None,
        method: str = "POST",
    ) -> dict[str, Any]:
        """
        Send an HTTP request to the Ollama server and return the parsed JSON.

        Parameters
        ----------
        endpoint : str
            API endpoint path, e.g. ``/api/generate``.
        payload : dict | None
            JSON-serialisable request body (ignored for GET requests).
        method : str
            HTTP method, either ``"GET"`` or ``"POST"``.

        Returns
        -------
        dict
            Parsed JSON response body.

        Raises
        ------
        OllamaError
            On connection failure, HTTP error, or JSON decode failure.
        """
        url = f"{self.base_url}{endpoint}"
        headers = {"Content-Type": "application/json", "Accept": "application/json"}

        if method == "GET":
            req = urllib.request.Request(url, headers=headers, method="GET")
        else:
            body = json.dumps(payload or {}).encode("utf-8")
            req = urllib.request.Request(
                url, data=body, headers=headers, method="POST"
            )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="replace")
            raise OllamaError(
                f"Ollama HTTP {exc.code} on {url}: {body_text}"
            ) from exc
        except urllib.error.URLError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {url}: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise OllamaError(
                f"Request timed out after {self.timeout}s: {url}"
            ) from exc

        # Ollama streaming responses are newline-delimited JSON; we want
        # the final object which contains the complete response.
        lines = [l.strip() for l in raw.decode("utf-8").splitlines() if l.strip()]
        if not lines:
            return {}

        try:
            # For generate/chat, Ollama returns multiple JSON lines when
            # stream=True; with stream=False it returns a single object.
            return json.loads(lines[-1])
        except json.JSONDecodeError as exc:
            raise OllamaError(
                f"Failed to parse Ollama response JSON: {exc}\nRaw: {lines[-1][:200]}"
            ) from exc

    def _get(self, endpoint: str) -> dict[str, Any]:
        """Convenience wrapper for GET requests."""
        return self._request(endpoint, method="GET")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def list_models(self) -> list[str]:
        """
        Return the names of all models currently pulled in Ollama.

        Returns
        -------
        list[str]
            Model name strings (e.g. ``["llama3.1:8b", "phi4-mini:latest"]``).
            Returns an empty list if Ollama is unreachable or returns an error.
        """
        try:
            data = self._get("/api/tags")
            return [m["name"] for m in data.get("models", [])]
        except OllamaError:
            return []

    def is_available(self, model: str) -> bool:
        """
        Check whether *model* (or a model whose name starts with *model*)
        is available in the local Ollama instance.

        Prefix-matching is used so ``"llama3.1"`` matches ``"llama3.1:8b"``.

        Parameters
        ----------
        model : str
            Full or prefix model name to check.

        Returns
        -------
        bool
            ``True`` if a matching model is found, ``False`` otherwise.
        """
        models = self.list_models()
        model_lower = model.lower()
        return any(m.lower().startswith(model_lower) for m in models)

    def generate(
        self,
        model: str,
        prompt: str,
        system: str = "",
        image_path: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """
        Generate a completion for *prompt* using the specified *model*.

        Parameters
        ----------
        model : str
            Ollama model tag, e.g. ``"llama3.1:8b"``.
        prompt : str
            The user prompt to complete.
        system : str
            Optional system message prepended to the context.
        image_path : str | None
            Absolute path to an image file.  When provided the file is
            base64-encoded and attached to the request (for vision/
            multimodal models such as ``llava`` or ``qwen2.5vl``).
        temperature : float
            Sampling temperature in [0, 2].  Default ``0.7``.
        max_tokens : int
            Maximum number of tokens to generate.  Default ``2048``.

        Returns
        -------
        str
            The model's generated text response.

        Raises
        ------
        OllamaError
            On API or network failure.
        FileNotFoundError
            If *image_path* is provided but does not exist.
        """
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        if system:
            payload["system"] = system

        if image_path is not None:
            if not os.path.isfile(image_path):
                raise FileNotFoundError(
                    f"Image not found: {image_path}"
                )
            with open(image_path, "rb") as fh:
                encoded = base64.b64encode(fh.read()).decode("utf-8")
            payload["images"] = [encoded]

        data = self._request("/api/generate", payload)
        response: str = data.get("response", "")
        if not response:
            raise OllamaError(
                f"Ollama returned an empty response for model '{model}'."
            )
        return response

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        system: str = "",
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """
        Send a multi-turn chat request and return the assistant's reply.

        Parameters
        ----------
        model : str
            Ollama model tag.
        messages : list[dict]
            Conversation history in OpenAI-compatible format::

                [
                    {"role": "user",      "content": "Hello"},
                    {"role": "assistant", "content": "Hi there!"},
                    {"role": "user",      "content": "How are you?"},
                ]
        system : str
            Optional system message.  If provided it is prepended as a
            ``{"role": "system", ...}`` message.
        temperature : float
            Sampling temperature.  Default ``0.7``.
        max_tokens : int
            Maximum tokens to generate.  Default ``2048``.

        Returns
        -------
        str
            The assistant's reply text.

        Raises
        ------
        OllamaError
            On API or network failure.
        """
        full_messages: list[dict[str, str]] = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        payload: dict[str, Any] = {
            "model": model,
            "messages": full_messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        data = self._request("/api/chat", payload)
        message = data.get("message", {})
        content: str = message.get("content", "")
        if not content:
            raise OllamaError(
                f"Ollama returned an empty chat response for model '{model}'."
            )
        return content

    def embed(
        self,
        text: str,
        model: str = "nomic-embed-text",
    ) -> list[float]:
        """
        Generate a vector embedding for *text*.

        Parameters
        ----------
        text : str
            Input text to embed.
        model : str
            Embedding model to use.  Default ``"nomic-embed-text"``.

        Returns
        -------
        list[float]
            Embedding vector, or an empty list on error.
        """
        try:
            payload: dict[str, Any] = {"model": model, "prompt": text}
            data = self._request("/api/embeddings", payload)
            embedding: list[float] = data.get("embedding", [])
            return embedding
        except OllamaError:
            return []

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"OllamaClient(base_url={self.base_url!r}, timeout={self.timeout})"


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("OllamaClient self-test")
    print("=" * 60)

    client = OllamaClient()
    print(f"Client: {client}")

    # 1. Connectivity / model listing
    print("\n[1] Listing available models …")
    models = client.list_models()
    if models:
        print(f"    Found {len(models)} model(s):")
        for m in models:
            print(f"    • {m}")
    else:
        print("    ⚠  No models found or Ollama not running.")
        sys.exit(0)

    # 2. Quick generate with first available model
    test_model = models[0]
    print(f"\n[2] Quick generate with '{test_model}' …")
    try:
        t0 = time.monotonic()
        reply = client.generate(
            model=test_model,
            prompt="Reply with exactly one sentence: What is 2 + 2?",
            temperature=0.1,
            max_tokens=64,
        )
        elapsed = time.monotonic() - t0
        print(f"    Response ({elapsed:.2f}s): {reply.strip()}")
    except OllamaError as exc:
        print(f"    ✗ Generate failed: {exc}")

    # 3. Embed test
    print(f"\n[3] Embedding test …")
    vec = client.embed("The quick brown fox")
    if vec:
        print(f"    Embedding dim={len(vec)}, first 5 values: {vec[:5]}")
    else:
        print("    ⚠  Embedding returned empty (nomic-embed-text may not be pulled).")

    print("\nSelf-test complete.")
