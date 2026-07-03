"""
Unit tests for ChebyshevDNARouter.
File 19: tests/test_router.py
"""

import sys
import os
import unittest
import random
import string

# ---------------------------------------------------------------------------
# Path setup — add project root so that `src` is importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.router.chebyshev_router import ChebyshevDNARouter  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_query(length: int = 40) -> str:
    """Return a random printable-ASCII query of the given length."""
    chars = string.ascii_letters + string.digits + " .,!?-"
    return "".join(random.choices(chars, k=length))


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------

class TestChebyshevDNARouter(unittest.TestCase):
    """Comprehensive unit tests for ChebyshevDNARouter."""

    # ------------------------------------------------------------------
    # Class-level fixture
    # ------------------------------------------------------------------

    @classmethod
    def setUpClass(cls):
        """Create a single router instance shared across all tests."""
        cls.router = ChebyshevDNARouter()

    # ------------------------------------------------------------------
    # Determinism
    # ------------------------------------------------------------------

    def test_determinism(self):
        """Same query must always return the same phase_idx."""
        query = "What is the meaning of distributed computing?"
        results = [self.router.route(query) for _ in range(3)]
        phases = [r["phase_idx"] for r in results]
        self.assertEqual(
            phases[0],
            phases[1],
            "Router is non-deterministic: run 1 vs run 2 differ.",
        )
        self.assertEqual(
            phases[1],
            phases[2],
            "Router is non-deterministic: run 2 vs run 3 differ.",
        )

    # ------------------------------------------------------------------
    # Phase coverage
    # ------------------------------------------------------------------

    def test_all_phases_reachable(self):
        """With 200 diverse queries all 9 phases (0-8) must be reachable."""
        diverse_queries = [
            # Deliberately varied topic / style / length to maximize spread
            "hello",
            "What is 2 + 2?",
            "Explain quantum entanglement in simple terms.",
            "Write a Python function that reverses a string.",
            "Translate 'good morning' to Japanese.",
            "Summarise the French Revolution in 3 bullet points.",
            "What are the best practices for REST API design?",
            "Debug this SQL query: SELECT * FORM users;",
            "Generate a haiku about autumn leaves.",
            "List 10 prime numbers.",
        ]
        # Pad out to 200 with random queries
        random.seed(42)
        all_queries = diverse_queries + [_random_query(random.randint(5, 120))
                                         for _ in range(190)]

        seen_phases = set()
        for q in all_queries:
            result = self.router.route(q)
            seen_phases.add(result["phase_idx"])
            if len(seen_phases) == 9:
                break  # Early-exit once all phases are covered

        self.assertEqual(
            seen_phases,
            set(range(9)),
            f"Not all 9 phases were reached. Seen: {sorted(seen_phases)}",
        )

    # ------------------------------------------------------------------
    # Confidence range
    # ------------------------------------------------------------------

    def test_confidence_range(self):
        """Confidence must always be in [0.0, 1.0]."""
        random.seed(7)
        queries = [_random_query() for _ in range(50)]
        for q in queries:
            result = self.router.route(q)
            conf = result["confidence"]
            self.assertGreaterEqual(
                conf, 0.0, f"Confidence {conf} < 0.0 for query: {q!r}"
            )
            self.assertLessEqual(
                conf, 1.0, f"Confidence {conf} > 1.0 for query: {q!r}"
            )

    # ------------------------------------------------------------------
    # Return-dict structure
    # ------------------------------------------------------------------

    def test_return_keys(self):
        """Result dict must contain the required keys."""
        required_keys = {
            "phase_idx",
            "phase_label",
            "model",
            "confidence",
            "activation",
            "all_activations",
        }
        result = self.router.route("Test query for key validation.")
        self.assertTrue(
            required_keys.issubset(result.keys()),
            f"Missing keys: {required_keys - result.keys()}",
        )

    # ------------------------------------------------------------------
    # phase_idx range
    # ------------------------------------------------------------------

    def test_phase_idx_range(self):
        """phase_idx must always be in 0-8 (inclusive)."""
        random.seed(13)
        queries = [_random_query(random.randint(3, 80)) for _ in range(50)]
        for q in queries:
            result = self.router.route(q)
            idx = result["phase_idx"]
            self.assertIn(
                idx,
                range(9),
                f"phase_idx {idx} out of range [0-8] for query: {q!r}",
            )

    # ------------------------------------------------------------------
    # all_activations length
    # ------------------------------------------------------------------

    def test_all_activations_length(self):
        """all_activations must always contain exactly 9 elements."""
        random.seed(21)
        queries = [_random_query() for _ in range(30)]
        for q in queries:
            result = self.router.route(q)
            activations = result["all_activations"]
            self.assertEqual(
                len(activations),
                9,
                f"Expected 9 activations, got {len(activations)} for query: {q!r}",
            )

    # ------------------------------------------------------------------
    # model field
    # ------------------------------------------------------------------

    def test_model_is_string(self):
        """model field must be a non-empty string."""
        random.seed(99)
        queries = [_random_query() for _ in range(30)]
        for q in queries:
            result = self.router.route(q)
            model = result["model"]
            self.assertIsInstance(
                model, str, f"model is not a string for query: {q!r}"
            )
            self.assertGreater(
                len(model), 0, f"model is an empty string for query: {q!r}"
            )

    # ------------------------------------------------------------------
    # phase_label field
    # ------------------------------------------------------------------

    def test_phase_label_not_empty(self):
        """phase_label must be a non-empty string."""
        random.seed(55)
        queries = [_random_query() for _ in range(30)]
        for q in queries:
            result = self.router.route(q)
            label = result["phase_label"]
            self.assertIsInstance(
                label, str, f"phase_label is not a string for query: {q!r}"
            )
            self.assertGreater(
                len(label), 0, f"phase_label is empty for query: {q!r}"
            )

    # ------------------------------------------------------------------
    # Diversity of results
    # ------------------------------------------------------------------

    def test_different_queries_different_phases(self):
        """100 random queries should not all map to the same phase."""
        random.seed(77)
        queries = [_random_query(random.randint(5, 100)) for _ in range(100)]
        phases = {self.router.route(q)["phase_idx"] for q in queries}
        self.assertGreater(
            len(phases),
            1,
            "All 100 random queries mapped to the same phase — router has no diversity.",
        )

    # ------------------------------------------------------------------
    # Edge cases — must not raise
    # ------------------------------------------------------------------

    def test_empty_query(self):
        """Empty string query must not raise an exception."""
        try:
            result = self.router.route("")
            self.assertIn("phase_idx", result)
        except Exception as exc:  # noqa: BLE001
            self.fail(f"router.route('') raised an unexpected exception: {exc}")

    def test_unicode_query(self):
        """Unicode / emoji query must not raise an exception."""
        unicode_query = "こんにちは！🌸 Привет мир. مرحبا بالعالم 日本語テスト 🚀"
        try:
            result = self.router.route(unicode_query)
            self.assertIn("phase_idx", result)
        except Exception as exc:  # noqa: BLE001
            self.fail(
                f"router.route(unicode_query) raised an unexpected exception: {exc}"
            )

    def test_long_query(self):
        """A 10 000-character query must not raise an exception."""
        long_query = "A" * 10_000
        try:
            result = self.router.route(long_query)
            self.assertIn("phase_idx", result)
        except Exception as exc:  # noqa: BLE001
            self.fail(
                f"router.route(long_query) raised an unexpected exception: {exc}"
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
