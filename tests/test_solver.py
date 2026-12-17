import numpy as np
import pytest

from l19.fixture import selftest
from l19.packet import BOOK, reconstruct
from l19.solver import Solver, best_cpu, cuda_groups


def reference(x, m):
    """Direct 64-bit recurrence with no normalisation or packed tie tags."""
    book = np.frombuffer(BOOK, "u1").reshape(-1, 2)
    v = (np.arange(524288, dtype="i8") * 0x9E3779B9) % 2**32
    table = book[(v >> 16) % 1024].astype("i8") * (8 << m)
    table[:, 0] *= 1 - 2 * ((v >> 15) % 2)
    table[:, 1] *= 1 - 2 * (v >> 31)
    cost = np.full(8192, 2**62, dtype="i8")
    cost[0] = 0
    path = []
    for a, b in x.reshape(-1, 2):
        edges = (
            cost.repeat(64) + (table[:, 0] - a) ** 2 + (table[:, 1] - b) ** 2
        ).reshape(64, 8192)
        path.append(edges.argmin(0))
        cost = edges.min(0)
    k = cost.argmin()
    out = []
    for step in reversed(path):
        state = step[k] * 8192 + k
        out.append((state // 8 % 8, state % 8))
        k = state // 64
    return np.asarray(out[::-1], "u1").ravel()


@pytest.mark.parametrize("backend", sorted({"portable", best_cpu()}))
def test_ties_and_extremes(backend):
    solver = Solver(backend, threads=2)
    even = np.array([[0] * 8, [12288, -12288, 0, 42, -768, 768, -12288, -12288]], "i2")
    for x in [
        even,
        np.vstack([even, [1, 12287, -1, -12287, 27, -555, 0, 77]]).astype("i2"),
    ]:
        for g in range(3):
            d, y = solver.fit(x, g)
            np.testing.assert_array_equal(d, np.stack([reference(row, g) for row in x]))
            np.testing.assert_array_equal(y, reconstruct(d, np.full(len(x), g)))
    with pytest.raises(ValueError):
        solver.fit(np.array([[12289, 0]]), 1)


def test_cuda_dispatch():
    x = np.array([[384, 4], [385, 4], [384, 1], [-384, -4]], dtype="i2")
    (ia, a), (ib, b) = cuda_groups(x, 1)
    assert ia.tolist() == [0, 3] and ib.tolist() == [1, 2]
    assert len(a) == 30 and np.all(a[2:] == a[1])
    np.testing.assert_array_equal(x[ia], a[:2])
    np.testing.assert_array_equal(x[ib], b)
    assert next(cuda_groups(x, 2))[1] is x


def test_packet():
    selftest(Solver())
