"""Portable random numbers shared bit-for-bit with the browser engine (web/js/rng.js).

xoshiro128** (Blackman & Vigna) seeded through splitmix32. Pure 32-bit integer arithmetic, so the JavaScript
port (Math.imul, >>> 0) produces the same uint32 stream; normals come from Box-Muller on that stream. Research
code uses numpy's Generator for speed; this generator exists so that any Monte Carlo run in the web terminal
can be reproduced exactly in Python (tests/test_parity_vectors.py).
"""
from __future__ import annotations

import math

M32 = 0xFFFFFFFF


def _rotl(x: int, k: int) -> int:
    return ((x << k) | (x >> (32 - k))) & M32


def _splitmix32(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B9) & M32
    z = state
    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & M32
    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & M32
    z = z ^ (z >> 16)
    return state, z


class Xoshiro128:
    def __init__(self, seed: int):
        st = seed & M32
        s = []
        for _ in range(4):
            st, z = _splitmix32(st)
            s.append(z)
        if not any(s):
            s[0] = 1
        self.s = s
        self._spare: float | None = None

    def next_u32(self) -> int:
        s0, s1, s2, s3 = self.s
        result = (_rotl((s1 * 5) & M32, 7) * 9) & M32
        t = (s1 << 9) & M32
        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = _rotl(s3, 11)
        self.s = [s0, s1, s2, s3]
        return result

    def random(self) -> float:
        """Uniform on [0, 1) with 32 bits of resolution."""
        return self.next_u32() / 4294967296.0

    def normal(self) -> float:
        """Standard normal by Box-Muller; u1 in (0, 1] avoids log(0)."""
        if self._spare is not None:
            z, self._spare = self._spare, None
            return z
        u1 = (self.next_u32() + 1.0) / 4294967296.0
        u2 = self.next_u32() / 4294967296.0
        r = math.sqrt(-2.0 * math.log(u1))
        self._spare = r * math.sin(2.0 * math.pi * u2)
        return r * math.cos(2.0 * math.pi * u2)
