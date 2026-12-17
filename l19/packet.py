"""L19S rank record. Integers are little-endian and values are in units of 2**-11."""

import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np

N = 5_898_240
PAGES = 8640
PAGE = 2048
BUDGET = 7642
SIZE = 6_672_768
LUT = 32 + 6_635_520
PARAM = LUT + 2048
GAINS = PARAM + 32
PTR = GAINS + 2176
REC = PTR + 1888
JOB = REC + 30592
PARAMS = struct.pack("<4I", 4, 19, 0x9E3779B9, 0x1F0F0A10)
BOOK = (Path(__file__).parent / "native/lut.bin").read_bytes()
if (
    hashlib.sha256(BOOK).hexdigest()
    != "d6d1121274cc6cb9806ad07a51b4b18d3d07cc1c571e564803dcecbecc8d7fef"
):
    raise ValueError("invalid L19 codebook")


def _header(packet):
    return struct.pack(
        "<4s7I",
        b"L19S",
        SIZE,
        LUT - 32,
        32,
        2176,
        1888,
        BUDGET,
        zlib.crc32(memoryview(packet)[32:]),
    )


def _column(c):
    return (c & ~120) | ((c & 24) << 2) | ((c & 96) >> 2)


def _jobs(off):
    return np.array(
        [
            (g << 16) | j
            for g in np.flatnonzero(np.diff(off) > 64)
            for j in range(off[g] + 64, off[g + 1], 64)
        ],
        "<u4",
    )


def _stripe(digits, cols):
    # A stripe holds eight rows of 128 codes. Each lane contributes three words.
    d = digits.reshape(-1, 8, cols // 128, 4, 32).transpose(0, 2, 1, 3, 4)
    bits = ((d[..., None] >> np.array([2, 1, 0], "u1")) & 1).reshape(-1, 8, 4, 96)
    words = np.packbits(bits, axis=-1).view(">u4")
    return words.transpose(0, 3, 1, 2).astype("<u4").tobytes()


def _unstripe(data, cols):
    w = np.frombuffer(data, "<u4").reshape(-1, 3, 8, 4)
    lanes = np.ascontiguousarray(w.transpose(0, 2, 3, 1), dtype=">u4")
    bits = np.unpackbits(lanes.view("u1"), axis=-1).reshape(-1, cols // 128, 8, 128, 3)
    return (bits @ np.array([4, 2, 1], "u1")).transpose(0, 2, 1, 3).reshape(-1, PAGE)


def pack(digits, gains, pos, delta):
    if digits.shape != (PAGES, PAGE) or digits.dtype != np.uint8 or digits.max() > 7:
        raise ValueError("bad trellis digits")
    gains = np.asarray(gains)
    pos = np.asarray(pos, dtype=np.int64)
    if gains.shape != (PAGES,) or not np.isin(gains, [0, 1, 2]).all():
        raise ValueError("invalid gains")
    if (
        pos.shape != (BUDGET,)
        or pos[0] < 0
        or pos[-1] >= 3 * N
        or (np.diff(pos) <= 0).any()
    ):
        raise ValueError("invalid correction positions")
    if delta.shape != pos.shape or not np.array_equal(delta, delta.astype("<i2")):
        raise ValueError("bad correction values")
    p = bytearray(SIZE)
    p[32:LUT] = _stripe(digits[:5760], 5120) + _stripe(digits[5760:], 1152)
    p[LUT:PARAM] = BOOK
    p[PARAM : PARAM + 16] = PARAMS
    p[GAINS : GAINS + 2160] = (
        gains.astype("u1").reshape(-1, 4) @ np.array([1, 4, 16, 64], "u1")
    ).tobytes()
    row = np.where(pos < 2 * N, pos // 5120, 2304 + (pos - 2 * N) // 1152)
    col = np.where(pos < 2 * N, pos % 5120, (pos - 2 * N) % 1152)
    words = (delta.astype("i4") << 16) | ((row % 8) << 13) | _column(col)
    off = np.r_[0, np.bincount(row // 8, minlength=928).cumsum()]
    p[PTR : PTR + 1858] = off.astype("<u2").tobytes()
    p[REC : REC + 4 * BUDGET] = words.astype("<i4").tobytes()
    jobs = _jobs(off)
    p[JOB : JOB + jobs.nbytes] = jobs.tobytes()
    struct.pack_into("<I", p, PARAM + 16, len(jobs))
    p[:32] = _header(p)
    return bytes(p)


def values(states):
    z = (states.astype("u4") & 524287) * np.uint32(0x9E3779B9)
    pairs = np.frombuffer(BOOK, "u1").reshape(-1, 2)[(z >> 16) & 1023].astype("i2")
    pairs[..., 0] *= 1 - 2 * ((z >> 15) & 1).astype("i2")
    pairs[..., 1] *= 1 - 2 * (z >> 31).astype("i2")
    return pairs * 8


def reconstruct(digits, gains):
    pair = digits[:, ::2].astype("u4") * 8 + digits[:, 1::2]
    s = pair.copy()
    for shift in (1, 2, 3):
        s[:, shift:] |= pair[:, :-shift] << (6 * shift)
    return values(s).reshape(digits.shape) << gains.astype("i2")[:, None]


def decode(p):
    if (
        len(p) != SIZE
        or p[:32] != _header(p)
        or p[LUT:PARAM] != BOOK
        or p[PARAM : PARAM + 16] != PARAMS
    ):
        raise ValueError("bad L19S header, checksum or codebook")
    gains = (
        (np.frombuffer(p, "u1", 2160, GAINS)[:, None] >> np.arange(0, 8, 2, dtype="u1"))
        & 3
    ).ravel()
    off = np.frombuffer(p, "<u2", 929, PTR).astype(int)
    if gains.max() > 2 or off[0] != 0 or off[-1] != BUDGET or (np.diff(off) < 0).any():
        raise ValueError("invalid gain or row offset")
    jobs = _jobs(off)
    if (
        struct.unpack_from("<I", p, PARAM + 16)[0] != len(jobs)
        or p[JOB : JOB + jobs.nbytes] != jobs.tobytes()
        or any(
            p[PARAM + 20 : GAINS]
            + p[GAINS + 2160 : PTR]
            + p[PTR + 1858 : REC]
            + p[REC + 4 * BUDGET : JOB]
            + p[JOB + jobs.nbytes :]
        )
    ):
        raise ValueError("invalid job list or padding")
    code = np.frombuffer(p, "<i4", BUDGET, REC)
    row = np.repeat(np.arange(928) * 8, np.diff(off)) + ((code >> 13) & 7)
    col = _column(code & 8191)
    pos = np.where(row < 2304, row * 5120, 2 * N + (row - 2304) * 1152) + col
    if (col >= np.where(row < 2304, 5120, 1152)).any() or (np.diff(pos) <= 0).any():
        raise ValueError("invalid correction index")
    data = memoryview(p)[32:LUT]
    cut = len(data) * 2 // 3
    digits = np.concatenate([_unstripe(data[:cut], 5120), _unstripe(data[cut:], 1152)])
    x = reconstruct(digits, gains)
    fixed = x.ravel()[pos] + (code >> 16)
    if (np.abs(fixed) > 12288).any():
        raise ValueError("invalid correction magnitude")
    x.ravel()[pos] = fixed
    return x
