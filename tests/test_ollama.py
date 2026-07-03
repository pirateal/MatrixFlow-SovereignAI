"""
Integration tests for OllamaClient.
File 20: tests/test_ollama.py

Online tests are skipped automatically when the Ollama server is not running.
Offline tests always execute and validate client behaviour without a live server.
"""

import sys
import os
import socket
import unittest

# ---------------------------------------------------------------------------
# Path setup — add project root so that `src` is importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.router.ollama_client import OllamaClient  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OLLAMA_HOST = "localhost"
OLLAMA_PORT = 11434
SKIP_REASON = "Ollama server not running"

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def check_ollama_running() -> bool:
    """
    Attempt a TCP connection to the Ollama server.

    Returns
    -------
    bool
        True if the server is accepting connections, False otherwise.
    """
    try:
        with socket.create_connection((OLLAMA_HOST, OLLAMA_PORT), timeout=2):
            return True
    except (OSError, ConnectionRefusedError, TimeoutError):
        return False


# ---------------------------------------------------------------------------
# Online test class
# ---------------------------------------------------------------------------


class TestOllamaClientConnectivity(unittest.TestCase):
    """
    Integration tests that require a live Ollama server.

    Each test is decorated with @unittest.skipUnless so that the entire
    suite degrades gracefully when the server is unavailable.
    """

    @classmethod
    def setUpClass(cls):
        """Check connectivity once for the whole class."""
        cls.ollama_available: bool = check_ollama_running()
        if cls.ollama_available:
            cls.client = OllamaClient(f"http://{OLLAMA_HOST}:{OLLAMA_PORT}")
        else:
            cls.client = None  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # Server reachability
    # ------------------------------------------------------------------

    @unittest.skipUnless(check_ollama_running(), SKIP_REASON)
    def test_server_connection(self):
        """Connecting to the Ollama server should not raise an exception."""
        client = OllamaClient(f"http://{OLLAMA_HOST}:{OLLAMA_PORT}")
        models = client.list_models()
        self.assertIsInstance(
            models, list, "list_models() should return a list when server is up."
        )

    # ------------------------------------------------------------------
    # list_models
    # ------------------------------------------------------------------

    @unittest.skipUnless(check_ollama_running(), SKIP_REASON)
    def test_list_models_returns_list(self):
        """list_models() must return a list type."""
        models = self.__class__.client.list_models()
        self.assertIsInstance(models, list, "list_models() did not return a list.")

    @unittest.skipUnless(check_ollama_running(), SKIP_REASON)
    def test_list_models_not_empty(self):
        """
        If Ollama has models installed (e.g. the expected 33), the list must
        be non-empty.
        """
        models = self.__class__.client.list_models()
        self.assertGreater(
            len(models),
            0,
            "Ollama is running but list_models() returned an empty list — "
            "is at least one model installed?",
        )

    # ------------------------------------------------------------------
    # is_available
    # ------------------------------------------------------------------

    @unittest.skipUnless(check_ollama_running(), SKIP_REASON)
    def test_is_available_tinyllama(self):
        """tinyllama:latest should be available (it is used in the phase map)."""
        available = self.__class__.client.is_available("tinyllama:latest")
        self.assertIsInstance(available, bool, "is_available() should return a bool.")
        # We assert it's available; if the model is missing this is a config issue.
        self.assertTrue(
            available,
            "tinyllama:latest is not available in Ollama — "
            "run `ollama pull tinyllama` to install it.",
        )

    # ------------------------------------------------------------------
    # embed
    # ------------------------------------------------------------------

    @unittest.skipUnless(check_ollama_running(), SKIP_REASON)
    def test_embed_returns_list(self):
        """embed() should return a list for a simple text input."""
        # Use a lightweight model for embedding; fall back gracefully if absent.
        result = self.__class__.client.embed("test")
        self.assertIsInstance(
            result, list, "embed('test') should return a list."
        )

    @unittest.skipUnless(check_ollama_running(), SKIP_REASON)
    def test_embed_returns_floats(self):
        """
        embed() result should contain float values when nomic-embed-text
        is available.
        """
        client = self.__class__.client
        if not client.is_available("nomic-embed-text:latest"):
            self.skipTest("nomic-embed-text:latest not installed — skipping float check.")

        result = client.embed("The quick brown fox", model="nomic-embed-text:latest")
        self.assertIsInstance(result, list, "embed() should return a list.")
        self.assertGreater(len(result), 0, "Embedding vector should not be empty.")
        for i, val in enumerate(result[:10]):  # Check first 10 elements
            self.assertIsInstance(
                val,
                float,
                f"Element {i} of the embedding is not a float: {val!r}",
            )


# ---------------------------------------------------------------------------
# Offline test class
# ---------------------------------------------------------------------------


class TestOllamaClientOffline(unittest.TestCase):
    """
    Tests that do NOT require a live Ollama server.

    These always run and validate the client's defensive behaviour when
    the server is absent or unreachable.
    """

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def test_client_init(self):
        """OllamaClient() should be constructable without raising an error."""
        try:
            client = OllamaClient()
            self.assertIsNotNone(client)
        except Exception as exc:  # noqa: BLE001
            self.fail(f"OllamaClient() raised an unexpected exception: {exc}")

    # ------------------------------------------------------------------
    # Invalid / unreachable URL
    # ------------------------------------------------------------------

    def test_invalid_url_returns_empty_list(self):
        """
        list_models() against an unreachable URL should return an empty list
        rather than raising an exception.
        """
        # Port 99999 is above the valid TCP port range — guaranteed unreachable.
        # Some platforms raise OverflowError; the client should absorb it.
        try:
            client = OllamaClient("http://localhost:99999")
            models = client.list_models()
            self.assertIsInstance(
                models, list, "list_models() should return a list even on failure."
            )
            self.assertEqual(
                models,
                [],
                "list_models() should return [] when the server is unreachable.",
            )
        except Exception as exc:  # noqa: BLE001
            self.fail(
                f"OllamaClient with invalid URL raised an unexpected exception: {exc}"
            )

    def test_is_available_false_when_offline(self):
        """
        is_available() against an unreachable URL should return False rather
        than raising an exception.
        """
        try:
            client = OllamaClient("http://localhost:99999")
            result = client.is_available("anymodel")
            self.assertIsInstance(
                result, bool, "is_available() should return a bool."
            )
            self.assertFalse(
                result,
                "is_available() should return False when the server is unreachable.",
            )
        except Exception as exc:  # noqa: BLE001
            self.fail(
                f"OllamaClient.is_available() raised an unexpected exception: {exc}"
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
