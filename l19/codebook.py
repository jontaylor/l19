"""Rebuild the fixed L19S magnitude table offline. See docs/format.md."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

# The 19 most frequent signed values (in units of 1/256) and their counts
# in the 128 rank halves sampled from DeepSeek-V4.1-Flash-1017.
HISTOGRAM = (
    (0, 265_183_161),
    (-2, 246_139_615),
    (2, 246_123_886),
    (-4, 225_164_428),
    (4, 225_145_837),
    (-6, 179_920_377),
    (6, 179_917_072),
    (-8, 163_579_872),
    (8, 163_524_150),
    (-12, 81_637_595),
    (12, 81_629_303),
    (-1, 42_994_087),
    (1, 42_990_334),
    (3, 37_997_384),
    (-3, 37_996_250),
    (16, 20_848_634),
    (-16, 20_842_408),
    (-24, 1_436_361),
    (24, 1_435_413),
)


def generate():
    # Reserve one slot per signed value. Allocate the rest proportionally,
    # using largest remainders and breaking ties in histogram order.
    levels, frequencies = np.array(HISTOGRAM, dtype="i8").T
    slots, remainder = np.divmod(frequencies * (2048 - len(levels)), frequencies.sum())
    slots += 1
    slots[np.argsort(-remainder, kind="stable")[: 2048 - slots.sum()]] += 1
    magnitudes, counts = np.unique(np.repeat(abs(levels), slots), return_counts=True)

    # Signs come from the trellis state. Give every ordered magnitude pair
    # one slot, then fill the largest deficit against the product distribution.
    target = np.outer(counts, counts).ravel() / 4096  # 2048**2 / 1024
    pairs = np.ones(len(target), dtype="i8")
    for _ in range(1024 - len(pairs)):
        pairs[np.argmax(target - pairs)] += 1

    rng = np.random.Generator(np.random.PCG64(17))
    ids = rng.permutation(np.repeat(np.arange(len(pairs)), pairs))
    row, col = np.divmod(ids, len(magnitudes))
    return np.column_stack((magnitudes[row], magnitudes[col])).astype("u1").tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="write a new file instead of checking the bundled one",
    )
    args = parser.parse_args()
    data = generate()
    if args.output is None:
        path = Path(__file__).parent / "native" / "lut.bin"
        if path.read_bytes() != data:
            raise SystemExit("Bundled lut.bin differs from the regenerated table")
    else:
        path = args.output
        with path.open("xb") as f:
            f.write(data)
    print(sha256(data).hexdigest(), path)


if __name__ == "__main__":
    main()
