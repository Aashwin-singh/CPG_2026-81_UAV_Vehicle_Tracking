"""Packet-level forward error correction: a systematic Reed-Solomon erasure code.

Why this exists
---------------
A detection frame travels as ~75 UDP datagrams with no retransmission
(``protocol.py``), so before FEC a single lost datagram lost the whole frame:
at 0.5% packet loss only 0.995**75 = 69% of frames arrived, and every lost
frame also stalled the edge for its full reply deadline. FEC adds ``m``
*parity* datagrams to the ``k`` data datagrams of a frame; the receiver can
rebuild the frame from **any** ``k`` of the ``k + m``. A frame is then lost
only when more than ``m`` of its datagrams are, and nothing waits for a
resend, so it fits a real-time deadline.

The code
--------
Each datagram's payload is one *symbol*: a vector of ``L`` bytes. Arithmetic
is in GF(2^8) byte by byte, so one coefficient matrix serves every byte
position at once (vectorised with numpy look-up tables).

* **Systematic**: the ``k`` data symbols are sent unchanged, so a frame that
  loses nothing needs no decoding and arrives exactly as before.
* **Parity**: ``parity_j = XOR_i C[j, i] * data_i`` with ``C`` a Cauchy
  matrix, ``C[j, i] = 1 / (x_j + y_i)`` for distinct field elements. Every
  square sub-matrix of a Cauchy matrix is invertible, so the code is MDS:
  *any* ``k`` received symbols suffice, whichever ones they are. Erasure
  position does not matter, so a burst of losses costs the same as the same
  number of scattered losses within one block.
* **Decoding** only solves for the missing data symbols: with ``e`` data
  symbols lost and ``e`` parity symbols received, subtract the known data's
  contribution from the parity and invert an ``e x e`` Cauchy sub-matrix.
  ``e`` is small (at most ``m``), so this is cheap even in pure Python.

A block holds at most 253 symbols (GF(2^8) has 256 elements and the Cauchy
construction needs ``k + m`` distinct ones). Larger messages are split into
blocks, with datagrams assigned round-robin so that a burst is spread across
blocks -- see ``Layout``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MAX_BLOCK = 253  # symbols per block: data + parity, with margin under GF(2^8)'s 256 elements
_PRIMITIVE = 0x11D  # x^8 + x^4 + x^3 + x^2 + 1, the usual Reed-Solomon field polynomial


def _tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    exp = np.zeros(512, dtype=np.int64)
    log = np.zeros(256, dtype=np.int64)
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= _PRIMITIVE
    exp[255:510] = exp[0:255]
    a = np.arange(256)
    mul = np.zeros((256, 256), dtype=np.uint8)
    nz = a[1:]
    mul[1:, 1:] = exp[(log[nz][:, None] + log[nz][None, :])]
    inv = np.zeros(256, dtype=np.int64)
    inv[1:] = exp[255 - log[nz]]
    return exp, log, mul, inv


_EXP, _LOG, MUL, _INV = _tables()


def gf_mul(a: int, b: int) -> int:
    return int(MUL[a, b])


def gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("0 has no inverse in GF(2^8)")
    return int(_INV[a])


def cauchy(m: int, k: int) -> np.ndarray:
    """``m x k`` Cauchy matrix over GF(2^8): ``C[j, i] = 1 / (x_j ^ y_i)``,
    ``y_i = i``, ``x_j = k + j`` (all distinct, so no denominator is zero)."""

    if k + m > 256:
        raise ValueError(f"k + m = {k + m} exceeds the 256 elements of GF(2^8)")
    x = np.arange(k, k + m)[:, None]
    y = np.arange(k)[None, :]
    return _INV[x ^ y].astype(np.uint8)


def _combine(coeffs: np.ndarray, symbols: np.ndarray) -> np.ndarray:
    """Rows of ``XOR_i coeffs[r, i] * symbols[i]``: (r, n) x (n, L) -> (r, L)."""

    if coeffs.shape[1] == 0:
        return np.zeros((coeffs.shape[0], symbols.shape[1]), dtype=np.uint8)
    return np.bitwise_xor.reduce(MUL[coeffs[:, :, None], symbols[None, :, :]], axis=1)


def _invert(matrix: np.ndarray) -> np.ndarray:
    """Gauss-Jordan inverse over GF(2^8). Small (e x e, e <= m), so plain Python."""

    n = matrix.shape[0]
    a = [[int(v) for v in row] + [int(i == j) for j in range(n)] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if a[r][col]), None)
        if pivot is None:
            raise ValueError("singular matrix (cannot happen for a Cauchy sub-matrix)")
        a[col], a[pivot] = a[pivot], a[col]
        scale = gf_inv(a[col][col])
        a[col] = [gf_mul(scale, v) for v in a[col]]
        for r in range(n):
            if r != col and a[r][col]:
                f = a[r][col]
                a[r] = [v ^ gf_mul(f, p) for v, p in zip(a[r], a[col])]
    return np.array([row[n:] for row in a], dtype=np.uint8)


def encode_block(data: np.ndarray, m: int) -> np.ndarray:
    """Parity symbols for one block: ``data`` is (k, L) uint8, returns (m, L)."""

    k = data.shape[0]
    if m == 0:
        return np.zeros((0, data.shape[1]), dtype=np.uint8)
    return _combine(cauchy(m, k), data)


def decode_block(k: int, m: int, received: dict[int, np.ndarray]) -> tuple[np.ndarray, int]:
    """Rebuild a block's ``k`` data symbols from any ``k`` of its ``k + m``.

    ``received`` maps position -> symbol (positions ``0..k-1`` are data,
    ``k..k+m-1`` parity; all symbols the same length). Returns the (k, L)
    data and how many data symbols had to be reconstructed.
    """

    if len(received) < k:
        raise ValueError(f"need {k} symbols to decode, have {len(received)}")
    length = len(next(iter(received.values())))
    missing = [i for i in range(k) if i not in received]
    data = np.zeros((k, length), dtype=np.uint8)
    for i in range(k):
        if i in received:
            data[i] = received[i]
    if not missing:
        return data, 0
    parity_rows = sorted(p - k for p in received if p >= k)[: len(missing)]
    c = cauchy(m, k)
    known = [i for i in range(k) if i in received]
    syndrome = np.stack([received[k + j] for j in parity_rows]) ^ _combine(c[parity_rows][:, known], data[known])
    solved = _combine(_invert(c[parity_rows][:, missing]), syndrome)
    data[missing] = solved
    return data, len(missing)


def parity_count(k: int, ratio: float) -> int:
    """Parity datagrams for ``k`` data datagrams at overhead ``ratio`` (0 = no FEC)."""

    return 0 if ratio <= 0 else math.ceil(ratio * k - 1e-9)


@dataclass(frozen=True)
class Layout:
    """How a message's ``k`` data and ``n - k`` parity datagrams map to blocks.

    Derived from ``(k, n)`` alone, which every FEC datagram carries, so sender
    and receiver agree without negotiation. Datagrams go to blocks
    round-robin -- data ``i`` to block ``i % B``, parity ``j`` to block
    ``j % B`` -- so a burst of consecutive losses is spread over the blocks.
    """

    k: int
    n: int

    @property
    def blocks(self) -> int:
        return max(1, math.ceil(self.n / MAX_BLOCK))

    def block_k(self, b: int) -> int:
        return len(range(b, self.k, self.blocks))

    def block_m(self, b: int) -> int:
        return len(range(b, self.n - self.k, self.blocks))

    def locate(self, index: int) -> tuple[int, int]:
        """Datagram index -> (block, position in block; data first, then parity)."""

        b = self.blocks
        if index < self.k:
            return index % b, index // b
        j = index - self.k
        return j % b, self.block_k(j % b) + j // b


def survival_probability(k: int, m: int, loss: float) -> float:
    """P(a message of ``k`` data + ``m`` parity datagrams in one block arrives)
    under independent packet loss ``loss``: at most ``m`` of ``k + m`` lost."""

    n = k + m
    return sum(math.comb(n, e) * loss**e * (1 - loss) ** (n - e) for e in range(m + 1))
