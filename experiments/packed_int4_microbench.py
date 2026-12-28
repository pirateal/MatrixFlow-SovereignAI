#!/usr/bin/env python3
"""Isolated packed-INT4 dot-product microbenchmark (CPU, deterministic)."""
from __future__ import annotations

import math
import statistics
import time

import numpy as np


def pack_int4(values: np.ndarray) -> bytes:
    q = [int(v) for v in values]
    out = bytearray()
    for i in range(0, len(q), 2):
        lo = q[i] & 0x0F
        hi = (q[i + 1] & 0x0F) if i + 1 < len(q) else 0
        out.append(lo | (hi << 4))
    return bytes(out)


def packed_dot(a: bytes, b: bytes, count: int) -> int:
    """Decode and accumulate signed INT4 products directly from packed bytes."""
    total = 0
    remaining = count
    for ba, bb in zip(a, b):
        for shift in (0, 4):
            if remaining == 0:
                break
            na = (ba >> shift) & 15
            nb = (bb >> shift) & 15
            va = na - 16 if na >= 8 else na
            vb = nb - 16 if nb >= 8 else nb
            total += va * vb
            remaining -= 1
    if remaining:
        raise ValueError("packed input shorter than requested dimension")
    return total


def timed_batches(fn, batches: int, iterations: int) -> list[float]:
    samples = []
    for _ in range(batches):
        start = time.perf_counter_ns()
        checksum = 0
        for _ in range(iterations):
            checksum += fn()
        elapsed = time.perf_counter_ns() - start
        if checksum == -1:  # Keep the accumulated result observable.
            raise AssertionError("unreachable checksum")
        samples.append(elapsed / iterations)
    return samples


def main() -> int:
    rng = np.random.default_rng(20261228)
    dimension = 768
    batches = 5
    iterations = 1000
    qa = rng.integers(-7, 8, size=dimension, dtype=np.int8)
    qb = rng.integers(-7, 8, size=dimension, dtype=np.int8)
    pa, pb = pack_int4(qa), pack_int4(qb)

    expected = int(np.dot(qa.astype(np.int32), qb.astype(np.int32)))
    actual = packed_dot(pa, pb, dimension)
    if actual != expected:
        raise AssertionError(f"packed dot mismatch: {actual} != {expected}")

    # Warm both paths before collecting repeated measurements.
    for _ in range(50):
        packed_dot(pa, pb, dimension)
        int(np.dot(qa.astype(np.int32), qb.astype(np.int32)))

    packed = timed_batches(
        lambda: packed_dot(pa, pb, dimension), batches, iterations
    )
    # This reference uses already-decoded INT4 arrays; it excludes unpack cost.
    a32, b32 = qa.astype(np.int32), qb.astype(np.int32)
    numpy_ref = timed_batches(lambda: int(np.dot(a32, b32)), batches, iterations)

    packed_median = statistics.median(packed)
    numpy_median = statistics.median(numpy_ref)
    print("MatrixFlow packed INT4 dot-product microbenchmark")
    print(f"CPU: {__import__('platform').processor() or 'runner-reported processor'}")
    print(f"Python: {__import__('platform').python_version()} | NumPy: {np.__version__}")
    print(f"Dimension: {dimension} | batches: {batches} | iterations/batch: {iterations}")
    print(f"Correctness: PASS | dot={actual}")
    print(f"Packed decode + scalar accumulation: {packed_median / 1000:.2f} us/op "
          f"({1e9 / packed_median:,.0f} ops/s)")
    print(f"NumPy INT32 dot (decoded arrays):     {numpy_median / 1000:.2f} us/op "
          f"({1e9 / numpy_median:,.0f} ops/s)")
    print("Note: NumPy reference excludes unpacking; this is a CPU baseline, not an ASIC/NPU comparison.")
    print("Packed path is a Python reference implementation, not hardware INT4 instructions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
