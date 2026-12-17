"""Three exact gain fits followed by the L19S correction allocation heuristic."""

import numpy as np

from .packet import BUDGET, PAGE, PAGES, decode, pack


def select(errors, weights, budget=BUDGET):
    """Price a correction, minimise capped loss and score five fixed assignments.

    Each row of errors holds squared residuals in descending order. The
    multiplicities let identical input pages share one trellis search.
    """
    gains, n, length = errors.shape
    total = errors.sum(axis=2, dtype="i8")
    cache = {}
    row = np.arange(gains * n)
    sorted_rows = errors.reshape(len(row), length)
    ceiling = int(errors[:, :, 0].max())

    def query(price):
        if price not in cache:
            # Find the number of entries strictly above the price in each
            # row. Only rows with corrections need a prefix sum.
            lo = np.zeros(len(row), dtype="i4")
            hi = lo + length
            while (lo < hi).any():
                mid = (lo + hi) // 2
                higher = sorted_rows[row, np.minimum(mid, length - 1)] > price
                lo = np.where((lo < hi) & higher, mid + 1, lo)
                hi = np.where(higher, hi, mid)
            count = lo.reshape(gains, n)
            capped = total.copy()
            for i in np.flatnonzero(lo):
                k = lo[i]
                capped.flat[i] -= sorted_rows[i, :k].sum(dtype="i8") - int(k) * price
            cache[price] = (capped * weights, count * weights)
        return cache[price]

    def threshold(fixed=None):
        lo, hi = 0, ceiling
        while lo < hi:
            mid = (lo + hi) // 2
            loss, count = query(mid)
            modes = loss.argmin(0) if fixed is None else fixed
            if count[modes, np.arange(n)].sum() > budget:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def score(modes):
        price = threshold(modes)
        loss, _ = query(price)
        return int(loss[modes, np.arange(n)].sum()) - price * budget, price

    boundary = threshold()
    choices = [np.zeros(n, int), total.argmin(0)]
    choices.extend(
        query(p)[0].argmin(0) for p in (max(0, boundary - 1), boundary, boundary + 1)
    )
    scores = list(map(score, choices))
    winner = min(range(len(choices)), key=lambda i: scores[i])
    return (choices[winner], *scores[winner])


def corrections(squared, cutoff, budget=BUDGET):
    """Take all larger residuals, breaking equal-cost ties in stream order."""
    v = squared.ravel()
    mask = v > cutoff
    need = budget - int(mask.sum())
    if need < 0:
        raise ValueError("invalid threshold")
    if need:
        # Bound temporary storage even for an entirely zero expert.
        for i in range(0, len(v), 65536):
            ids = np.flatnonzero(v[i : i + 65536] == cutoff)[:need]
            mask[i + ids] = True
            need -= len(ids)
            if not need:
                break
    if need:
        raise ValueError("not enough corrections at threshold")
    return np.flatnonzero(mask)


def encode(x, solver):
    if x.shape != (PAGES, PAGE) or x.dtype != np.dtype("<i2"):
        raise ValueError("expected one rank half in int16 units")
    seen = {}
    ids = np.array([seen.setdefault(row.tobytes(), len(seen)) for row in x])
    unique = np.frombuffer(b"".join(seen), "<i2").reshape(-1, PAGE)
    del seen
    errors = np.empty((3, *unique.shape), "i4")
    paths = []
    for g in range(3):
        d, y = solver.fit(unique, g)
        paths.append((d, y))
        np.square(unique.astype("i4") - y, out=errors[g])
        errors[g, :, ::-1].sort(axis=1)
    modes, score, cutoff = select(errors, np.bincount(ids))
    del errors
    digits = np.empty(unique.shape, "u1")
    base = np.empty_like(unique)
    for g, (d, y) in enumerate(paths):
        keep = modes == g
        digits[keep] = d[keep]
        base[keep] = y[keep]
    del paths
    result = base[ids]
    diff = x.astype("i4") - result
    squared = diff * diff
    pos = corrections(squared, cutoff)
    loss = int(squared.sum() - squared.ravel()[pos].sum())
    if score != loss:
        raise ArithmeticError("correction price disagrees with final loss")
    result.ravel()[pos] = x.ravel()[pos]
    packet = pack(digits[ids], modes[ids], pos, diff.ravel()[pos])
    if not np.array_equal(decode(packet), result):
        raise ArithmeticError("packet did not reconstruct the selected coefficients")
    return packet
