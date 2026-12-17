"""Compare the same routed experts in three checkpoints. No inference engine needed."""

import argparse
import csv
from pathlib import Path

import numpy as np

from l19.packet import SIZE, decode
from l19.source import ROLES, Source, join

from .pixel import matrix

PANEL = (
    (0, 122),
    (4, 274),
    (9, 195),
    (13, 54),
    (17, 299),
    (22, 320),
    (26, 363),
    (30, 64),
    (35, 198),
    (39, 258),
)


def expert(weights, inputs):
    gate = np.minimum(inputs @ weights["w1"].T, 10)
    up = np.clip(inputs @ weights["w3"].T, -10, 10)
    return ((gate / (1 + np.exp(-gate))) * up) @ weights["w2"].T


def score(x, y):
    x = x.astype("f8")
    d = x - y
    return float(np.sum(x * x)), float(np.sum(d * d))


def read_packet(root, rank, l, e):
    path = root / f"{rank}-{l}-{e}.l19"
    if path.exists():
        return path.read_bytes()
    with (root / f"rank-{rank}/layer-{l:02}.bin").open("rb") as f:
        f.seek(SIZE * e)
        return f.read(SIZE)


def rows(source, other_source, packets, model="pixel"):
    rng = np.random.default_rng(1214)
    inputs = rng.standard_normal((128, 5120))
    for l, e in PANEL:
        raw = [read_packet(packets, r, l, e) for r in range(2)]
        halves = [decode(p) for p in raw]
        original = {k: v / 2048 for k, v in source.expert(l, e).items()}
        ours = {k: v / 2048 for k, v in join(halves).items()}
        other = {}
        for role in ROLES:
            width = 40 if model == "mia" and 18 <= l <= 25 else 48
            other[role], size = matrix(other_source, l, e, role, width)
            x = original[role]
            energy, ours_sse = score(x, ours[role])
            _, other_sse = score(x, other[role])
            yield [l, e, role, x.size, energy, ours_sse, other_sse, SIZE * 2 // 3, size]
        reference = expert(original, inputs)
        energy, ours_sse = score(reference, expert(ours, inputs))
        _, other_sse = score(reference, expert(other, inputs))
        yield [l, e, "probe", reference.size, energy, ours_sse, other_sse, "", ""]


def run(source, other_source, packets, output, model="pixel"):
    label = {"pixel": "PixelML", "mia": "Mia"}[model]
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "layer",
                "expert",
                "role",
                "count",
                "source_sq",
                "l19_sse",
                f"{model}_sse",
                "l19_bytes",
                f"{model}_bytes",
            ]
        )
        data = list(rows(source, other_source, packets, model))
        writer.writerows(data)
    for group in ("weights", *ROLES, "probe"):
        sample = [
            r for r in data if (r[2] in ROLES if group == "weights" else r[2] == group)
        ]
        x, a, b = np.array([r[4:7] for r in sample]).sum(0)
        wins = sum(r[5] < r[6] for r in sample)
        print(
            group,
            f"L19 {np.sqrt(a / x):.6%}  {label} {np.sqrt(b / x):.6%}  L19 lower {wins}/{len(sample)}",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("official", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--model", choices=["pixel", "mia"], default="pixel")
    parser.add_argument("packets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(
        Source(args.official),
        Source(args.candidate),
        args.packets,
        args.output,
        args.model,
    )
