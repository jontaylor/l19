import numpy as np
import pytest

from l19 import packet as p
from l19.codebook import generate
from l19.encode import corrections, select
from l19.source import half, join, projection


def test_codebook_from_weight_counts():
    assert generate() == p.BOOK


def test_positions():
    rng = np.random.default_rng(4)
    for _ in range(30):
        err = np.sort(rng.integers(0, 8, (3, 5, 12), dtype="i4"))[:, :, ::-1].copy()
        weights = np.array([1, 2, 1, 4, 3])
        modes, score, cutoff = select(err, weights, 17)
        full = np.repeat(err[modes, np.arange(5)], weights, axis=0).ravel()
        indices = corrections(full, cutoff, 17)
        keep = np.argsort(-full, kind="stable")[:17]
        np.testing.assert_array_equal(indices, np.sort(keep))
        assert score == int(full.sum() - full[keep].sum())


def test_stripes_and_crc():
    rng = np.random.default_rng(3)
    digits = rng.integers(0, 8, (8640, 2048), dtype="u1")
    gains = rng.integers(0, 3, 8640, dtype="u1")
    pos = np.r_[
        np.arange(500),
        np.sort(rng.choice(3 * p.N - 500, p.BUDGET - 500, replace=False)) + 500,
    ]
    delta = rng.integers(-41, 41, p.BUDGET, dtype="i4")
    packet = bytearray(p.pack(digits, gains, pos, delta))
    ref = p.reconstruct(digits, gains)
    ref.ravel()[pos] += delta
    np.testing.assert_array_equal(p.decode(packet), ref)
    packet[-1] = 1
    with pytest.raises(ValueError, match="checksum"):
        p.decode(packet)
    packet[:32] = p._header(packet)
    with pytest.raises(ValueError, match="padding"):
        p.decode(packet)


def test_input():
    x = np.full(5898240, 0x9F, "u1")
    s = np.full(368640, 127, "u1")
    y = projection(x, s, "w1")
    assert tuple(y[0, :2]) == (-12288, -1024)
    s[0] = 112
    with pytest.raises(ValueError, match="lattice"):
        projection(x, s, "w3")
    s[0] = 128
    with pytest.raises(ValueError, match="exponent"):
        projection(x, s, "w2")


def test_split():
    pages = np.arange(2 * 8640 * 2048, dtype="i2").reshape(2, 8640, 2048)
    mats = join(pages)
    for rank in (0, 1):
        np.testing.assert_array_equal(half(mats, rank), pages[rank])
