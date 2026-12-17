"""Locate error within PixelML tiles, working in the encoder's rotated units."""

import argparse
import csv

import numpy as np

from l19.source import SHAPES, Source

from .compare import PANEL
from .pixel import MARKER, H, inner


def positions(source, pixel):
    for layer, expert in PANEL:
        for role, x in source.expert(layer, expert).items():
            n, k = SHAPES[role]
            key = f"layers.{layer}.ffn.experts.{expert}.{role}."
            if (
                int.from_bytes(pixel.tensor(key + "mul1", "I32", ()), "little")
                != MARKER
            ):
                raise ValueError("expected MUL1")
            su = np.frombuffer(pixel.tensor(key + "suh", "F16", (k,)), "<f2")
            sv = np.frombuffer(pixel.tensor(key + "svh", "F16", (n,)), "<f2")
            norm = x.T.astype("f8") / 2048 / su[:, None] / sv
            blocks = norm.reshape(k // 128, 128, n // 128, 128).transpose(0, 2, 1, 3)
            true = (H @ blocks @ H).transpose(0, 2, 1, 3).reshape(k, n)
            actual = inner(
                pixel.tensor(key + "trellis", "I16", (k // 16, n // 16, 48)), k, n
            )
            # Reverse the tile permutation to restore encoder order.
            d = (true - actual).reshape(k // 16, 2, 4, 2, n // 16, 2, 8)
            sq = np.square(d.transpose(0, 4, 6, 2, 5, 1, 3)).reshape(-1, 256)
            yield [layer, expert, role, sq[:, :5].sum(), sq[:, 5:].sum()]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("official")
    p.add_argument("pixel")
    p.add_argument("output")
    args = p.parse_args()
    data = list(positions(Source(args.official), Source(args.pixel)))
    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["layer", "expert", "role", "first_5_sse", "remaining_251_sse"])
        writer.writerows(data)
    a, b = np.array([row[3:] for row in data]).sum(0)
    print("Fraction in first five positions", a / (a + b))
