"""Generated full-size fixture from the original worker development test."""

import hashlib

import numpy as np

from .encode import encode
from .source import ROLES, SHAPES, half, projection

GOLD = "51a3adab3f39154e1dc6510e0a2cc29940b3db55d3784cd22929556f8361f599"


def tensors():
    for j, role in enumerate(ROLES):
        rng = np.random.default_rng(121400 + j)
        q = rng.integers(0, 16, 2048, dtype="u1")
        e = rng.integers(117, 122, 64, dtype="u1")
        e[0] = 117
        e[-1] = 127 if j == 2 else 122
        q[:4] = [8, 0, 1, 9]
        q[-2:] = [7, 15]
        repeats = 2880
        w = np.tile(q[::2] + 16 * q[1::2], repeats)
        s = np.tile(e, repeats)
        cols = SHAPES[role][1] // (2 if role == "w2" else 1)
        axis = int(role == "w2")
        yield (
            role,
            np.concatenate([w.reshape(-1, cols // 2)] * 2, axis),
            np.concatenate([s.reshape(-1, cols // 32)] * 2, axis),
        )


def selftest(solver):
    mats = {role: projection(w, s, role) for role, w, s in tensors()}
    data = encode(half(mats, 0), solver)
    if hashlib.sha256(data).hexdigest() != GOLD:
        raise ArithmeticError("development packet mismatch")
    return GOLD
