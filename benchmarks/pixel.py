"""NumPy reader for unfurled 2.5 and 3-bit MUL1 tiles. See docs/comparison.md."""

import numpy as np

from l19.source import SHAPES

MARKER = 0x83DCD12D


def codebook():
    words = np.arange(65536, dtype="<u4") * np.uint32(MARKER)
    # Summing the four bytes gives an integer in [0, 1020]. The codebook
    # specifies a fused half-precision affine transform with one rounding.
    sums = words.view("u1").reshape(-1, 4).sum(1)
    scale, bias = np.array([0x1EEE, 0xC931], "<u2").view("<f2").astype("f8")
    return ((1024 + sums) * scale + bias).astype("f2").astype("f8")


def hadamard():
    h = np.array([[1.0]])
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(128.0)


H = hadamard()
BOOK = codebook()


def inner(data, k, n, words_per_tile=48):
    # Half rates alternate two and three new bits, starting with two.
    if words_per_tile not in (40, 48):
        raise ValueError("Unsupported MUL1 tile")
    words = np.frombuffer(data, "<u4").reshape(k // 16, n // 16, words_per_tile // 2)
    windows = (np.roll(words, 1, axis=2).astype("u8") << 32) | words
    ends = np.arange(1, 257) * words_per_tile // 16 - 1
    states = (windows[:, :, (ends // 32)] >> (31 - ends % 32).astype("u8")).astype("u2")
    # Stream axes within one tile are column[2:0], row[2:1], column[3],
    # row[3], row[0]. Restore row-major order and concatenate the tiles.
    return (
        BOOK[states]
        .reshape(k // 16, n // 16, 8, 4, 2, 2, 2)
        .transpose(0, 5, 3, 6, 1, 4, 2)
        .reshape(k, n)
    )


def matrix(source, layer, expert, role, words_per_tile=48):
    n, k = SHAPES[role]
    key = f"layers.{layer}.ffn.experts.{expert}.{role}."
    tag = source.tensor(key + "mul1", "I32", ())
    if int.from_bytes(tag, "little") != MARKER:
        raise ValueError("expected the MUL1 codebook")
    packed = source.tensor(key + "trellis", "I16", (k // 16, n // 16, words_per_tile))
    left = np.frombuffer(source.tensor(key + "suh", "F16", (k,)), "<f2")
    right = np.frombuffer(source.tensor(key + "svh", "F16", (n,)), "<f2")
    tiles = (
        inner(packed, k, n, words_per_tile)
        .reshape(k // 128, 128, n // 128, 128)
        .transpose(0, 2, 1, 3)
    )
    decoded = (H @ tiles @ H).transpose(0, 2, 1, 3).reshape(k, n)
    return (decoded * left[:, None] * right).T, len(packed) + len(
        tag
    ) + left.nbytes + right.nbytes
