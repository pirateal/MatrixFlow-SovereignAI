#!/usr/bin/env python3
"""Small offline/ local-Ollama benchmark for SovereignAI routing.

Compares:
  1. Existing MD5-seeded Chebyshev router.
  2. Semantic embedding nearest-centroid routing.
  3. MatrixFlow-style INT4 lattice features over the same embeddings.

No model generation is performed. The embedding model is used only to build
class prototypes and classify the held-out examples.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from collections import defaultdict
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.router.chebyshev_router import ChebyshevDNARouter
from src.router.ollama_client import OllamaClient, OllamaError

# Two support examples and one held-out query per phase. Keep this set small
# so the first run is quick; expand only after checking the initial results.
DATA = [
    (0, "Explain why distributed systems need consensus and fault tolerance."),
    (0, "Compare the safety properties of replicated state machines."),
    (0, "Reason through a complex systems architecture trade-off."),
    (1, "Give me a very short greeting."),
    (1, "Answer this simple question in one sentence."),
    (1, "What is two plus two?"),
    (2, "Derive the integral of x squared using calculus."),
    (2, "Explain eigenvalues and eigenvectors with a numerical example."),
    (2, "Solve this differential equation and show the mathematics."),
    (3, "Write a Python function to parse a JSON file."),
    (3, "Debug this C++ segmentation fault and identify the bug."),
    (3, "Implement a binary search tree with unit tests."),
    (4, "Help me plan a friendly conversation with a colleague."),
    (4, "Rewrite this message so it sounds polite and natural."),
    (4, "What are some thoughtful questions to ask a new friend?"),
    (5, "Write a short science-fiction story about a lost robot."),
    (5, "Create a vivid poem about autumn rain."),
    (5, "Invent an imaginative character for a fantasy novel."),
    (6, "Give me numbered instructions to configure a router."),
    (6, "Create a checklist for safely replacing a hard drive."),
    (6, "Explain the steps to install this software."),
    (7, "Analyze the text and visual details in this attached diagram."),
    (7, "Combine image content with the user's written question."),
    (7, "Interpret a chart and explain its visual relationships."),
    (8, "Describe what is visible in this photograph."),
    (8, "Identify the components shown in this circuit-board image."),
    (8, "Read the labels and objects in this uploaded picture."),
]

PHASE_NAMES = {
    0: "Reasoning", 1: "Fast", 2: "Math/Science", 3: "Code",
    4: "Conversation", 5: "Creative", 6: "Instructions",
    7: "Multimodal", 8: "Vision",
}


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def quantize_int4(values: list[float]) -> list[int]:
    """Per-vector min/max affine quantization to unsigned 4-bit values."""
    lo, hi = min(values), max(values)
    if hi == lo:
        return [0] * len(values)
    scale = 15.0 / (hi - lo)
    return [max(0, min(15, round((v - lo) * scale))) for v in values]



def quantize_signed_int4(values: list[float]) -> tuple[list[int], float]:
    """Symmetric signed INT4 quantization in [-7, 7], with one scale per vector."""
    max_abs = max((abs(v) for v in values), default=0.0)
    scale = max_abs / 7.0 if max_abs else 1.0
    quantized = [
        max(-7, min(7, round(v / scale))) if scale else 0
        for v in values
    ]
    return quantized, scale


def pack_signed_int4(values: list[int]) -> bytes:
    """Pack two signed INT4 values per byte using two's-complement nibbles."""
    if any(v < -8 or v > 7 for v in values):
        raise ValueError("signed INT4 values must be in [-8, 7]")
    packed = bytearray()
    for i in range(0, len(values), 2):
        lo = values[i] & 0x0F
        hi = (values[i + 1] & 0x0F) if i + 1 < len(values) else 0
        packed.append(lo | (hi << 4))
    return bytes(packed)


def unpack_signed_int4(data: bytes, count: int) -> list[int]:
    """Unpack signed two's-complement INT4 nibbles."""
    values: list[int] = []
    for byte in data:
        for nibble in (byte & 0x0F, (byte >> 4) & 0x0F):
            values.append(nibble - 16 if nibble >= 8 else nibble)
            if len(values) == count:
                return values
    if len(values) < count:
        raise ValueError("packed data is shorter than requested value count")
    return values[:count]


def reconstruct_int4(values: list[int], scale: float) -> list[float]:
    return [v * scale for v in values]


def quantization_error(original: list[float], reconstructed: list[float]) -> tuple[float, float]:
    errors = [abs(a - b) for a, b in zip(original, reconstructed)]
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors)) if errors else 0.0
    return rmse, max(errors, default=0.0)


def verify_int4_codec() -> None:
    probe = [-7, -3, -1, 0, 1, 4, 7, -6, 2]
    if unpack_signed_int4(pack_signed_int4(probe), len(probe)) != probe:
        raise AssertionError("signed INT4 pack/unpack round-trip failed")

def lattice_features(values: list[float]) -> list[float]:
    """Build compact 4-wide INT4 tiles plus local nonlinear interactions."""
    q = quantize_int4(values)
    usable = len(q) - (len(q) % 4)
    tiles = [q[i:i + 4] for i in range(0, usable, 4)]
    out: list[float] = []
    for a, b, c, d in tiles:
        # Four local node values, one tile sum, and two nonlinear couplings.
        out.extend((a / 15, b / 15, c / 15, d / 15))
        out.append((a + b + c + d) / 60)
        out.append((a * c) / 225)
        out.append((b * d) / 225)
        out.append((abs(a - c) + abs(b - d)) / 30)
    return out


def nearest_centroid(
    vector: list[float], centroids: dict[int, list[float]]
) -> int:
    return max(centroids, key=lambda label: cosine(vector, centroids[label]))


def build_centroids(
    rows: list[tuple[int, list[float]]],
    transform: Callable[[list[float]], list[float]] = lambda x: x,
) -> dict[int, list[float]]:
    grouped: dict[int, list[list[float]]] = defaultdict(list)
    for label, vector in rows:
        grouped[label].append(transform(vector))
    result = {}
    for label, vectors in grouped.items():
        width = min(map(len, vectors))
        result[label] = [
            sum(v[i] for v in vectors) / len(vectors) for i in range(width)
        ]
    return result


def evaluate(name: str, predictions: list[int], expected: list[int]) -> None:
    correct = sum(p == y for p, y in zip(predictions, expected))
    print(f"{name:<28} {correct:>2}/{len(expected):<2}  {correct / len(expected):>6.1%}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--embedding-model", default="nomic-embed-text")
    args = parser.parse_args()

    router = ChebyshevDNARouter()
    support = [(label, text) for i, (label, text) in enumerate(DATA) if i % 3 != 2]
    heldout = [(label, text) for i, (label, text) in enumerate(DATA) if i % 3 == 2]
    expected = [label for label, _ in heldout]

    hash_predictions = [router.route(query)["phase_idx"] for _, query in heldout]
    print("SovereignAI router benchmark (held-out examples)")
    print(f"Support: {len(support)} | Held out: {len(heldout)} | Phases: 9")
    print("-" * 66)
    evaluate("Existing hash/Chebyshev", hash_predictions, expected)

    client = OllamaClient(base_url=args.ollama_url, timeout=30)
    start = time.perf_counter()
    support_vectors: list[tuple[int, list[float]]] = []
    test_vectors: list[tuple[int, list[float]]] = []
    try:
        for label, query in support:
            vector = client.embed(query, model=args.embedding_model)
            if not vector:
                raise OllamaError(
                    f"No embedding returned. Is '{args.embedding_model}' installed?"
                )
            support_vectors.append((label, vector))
        for label, query in heldout:
            vector = client.embed(query, model=args.embedding_model)
            if not vector:
                raise OllamaError("Embedding returned an empty vector.")
            test_vectors.append((label, vector))
    except (OllamaError, OSError) as exc:
        print(f"\nEmbedding comparisons skipped: {exc}")
        print("Install/start Ollama and pull the embedding model, then rerun.")
        return 2

    embedding_centroids = build_centroids(support_vectors)
    embedding_predictions = [
        nearest_centroid(vector, embedding_centroids)
        for _, vector in test_vectors
    ]
    evaluate("Semantic embedding", embedding_predictions, expected)

    lattice_centroids = build_centroids(support_vectors, lattice_features)
    lattice_predictions = [
        nearest_centroid(lattice_features(vector), lattice_centroids)
        for _, vector in test_vectors
    ]
    evaluate("Expanded INT4 lattice", lattice_predictions, expected)

    verify_int4_codec()
    packed_support: list[tuple[int, list[float]]] = []
    all_errors: list[float] = []
    for label, vector in support_vectors:
        q, scale = quantize_signed_int4(vector)
        packed = pack_signed_int4(q)
        restored_q = unpack_signed_int4(packed, len(q))
        restored = reconstruct_int4(restored_q, scale)
        packed_support.append((label, restored))
        all_errors.extend(abs(a - b) for a, b in zip(vector, restored))

    packed_centroids = build_centroids(packed_support)
    packed_predictions = []
    for _, vector in test_vectors:
        q, scale = quantize_signed_int4(vector)
        restored = reconstruct_int4(unpack_signed_int4(pack_signed_int4(q), len(q)), scale)
        packed_predictions.append(nearest_centroid(restored, packed_centroids))
    evaluate("Packed signed INT4", packed_predictions, expected)

    dimension = len(support_vectors[0][1])
    fp32_bytes = dimension * 4
    int4_bytes = (dimension + 1) // 2
    rmse = math.sqrt(sum(e * e for e in all_errors) / len(all_errors)) if all_errors else 0.0
    max_error = max(all_errors, default=0.0)
    print(f"\nEmbedding width: {dimension}")
    print(f"Per-vector storage: FP32={fp32_bytes} B | packed INT4={int4_bytes} B")
    print(f"Packed INT4 storage ratio: {fp32_bytes / int4_bytes:.2f}x smaller (vector payload only)")
    print(f"Support-vector quantization RMSE: {rmse:.6f} | max abs error: {max_error:.6f}")
    print(f"Expanded lattice feature width: {len(lattice_features(support_vectors[0][1]))} "
          f"({len(lattice_features(support_vectors[0][1])) / dimension:.2f}x original width)")

    elapsed = time.perf_counter() - start
    print("-" * 66)
    print(f"Embedding + classification time: {elapsed:.3f}s")
    print(f"Embedding model: {args.embedding_model}")
    print("\nPer-query results:")
    print(f"{'Expected':<15} {'Hash':<15} {'Embedding':<15} {'INT4 lattice':<15}")
    for y, h, e, q in zip(expected, hash_predictions,
                          embedding_predictions, lattice_predictions):
        print(f"{PHASE_NAMES[y]:<15} {PHASE_NAMES[h]:<15} "
              f"{PHASE_NAMES[e]:<15} {PHASE_NAMES[q]:<15}")
    print("\nNote: this is a small routing prototype, not a model-quality benchmark.")
    print("Packed INT4 reports payload size and quantization error, not end-to-end model memory.")
    print("The expanded lattice is a feature transform, not a compression format.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
