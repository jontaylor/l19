"""Assemble two offline DGPP vocabulary slices from the 128-token smoke run."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from .corpus import MODELS, VOCAB, canonical, sha
from .fidelity import CONTROL, digest, load_plan, measure


def read_slice(doc, rank, out, rows, last):
    lines = [s.strip() for s in out.read_text().splitlines()]
    ints = [
        list(map(int, s.split()))
        for s in lines
        if s and all(w.isdigit() for w in s.split())
    ]
    width = VOCAB // 2
    ids, positions = doc["ids"][:-1], doc["positions"]
    bounds = [s.split()[1:] for s in lines if s.startswith("slice ")]
    expected = [[str(rank * width), str(width), str(n * width)] for n in [len(ids), 1]]
    if ints[:2] != [ids, positions] or bounds[:2] != expected or "DONE" not in lines:
        raise ValueError("Unexpected input, vocabulary slice, or incomplete capture")

    def read(path, n):
        if path.stat().st_size != 4 * n * width:
            raise ValueError("Wrong vocabulary slice size")
        x = np.fromfile(path, dtype="<f4").reshape(n, width)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite native output")
        return x

    return read(rows, len(positions)), read(last, 1), ints[:2]


def assemble(directory, receipt, files):
    plan = load_plan(directory)
    if plan["suite"] != "smoke":
        raise ValueError("This adapter expects the 128-token smoke capture")
    arm = receipt["arm"]
    if receipt["checkpoint"] != MODELS[arm]:
        raise ValueError("Unexpected checkpoint")
    for field in ("run_id", "runtime", "settings"):
        if not isinstance(receipt[field], str) or not receipt[field].strip():
            raise ValueError("Missing run metadata")
    doc = plan["docs"][0]
    parts = [read_slice(doc, r, *paths) for r, paths in enumerate(files)]
    if len(parts) != 2 or doc["positions"][-1] != len(doc["ids"]) - 1:
        raise ValueError("Expected both ranks and a held-out final token")
    scores, final = [np.concatenate([x[i] for x in parts], axis=1) for i in range(2)]
    # Independently prefilled last row can have different rounding. Keep the
    # disagreement visible for diagnosis, without silently rescaling logits.
    delta = measure(scores[-1:], final, [doc["ids"][-1]])[0]
    control = {
        "max_abs": float(np.abs(scores[-1:] - final).max()),
        "kl_nats": float(delta[0]),
        "top1": bool(delta[1]),
        "top5_overlap": float(delta[2]),
    }
    if not control["top1"]:
        raise ValueError(f"Last-row control disagrees: {control}")
    dest = directory / arm
    if dest.exists():
        raise FileExistsError(dest)
    name = doc["name"]
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        root = Path(tmp)
        for suffix, values in zip(["ids", "positions"], parts[0][2]):
            (root / f"{name}.{suffix}").write_text(" ".join(map(str, values)) + "\n")
        binary = root / f"{name}.f32"
        scores.tofile(binary)
        meta = dict(
            receipt,
            **CONTROL,
            plan=sha(canonical(plan)),
            sha256={name: digest(binary)},
            rank_sha256=[list(map(digest, paths)) for paths in files],
            last_row_control=control,
        )
        (root / "run.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n"
        )
        root.rename(dest)
    return control


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument(
        "receipt",
        type=Path,
        help="JSON with arm, checkpoint, runtime, settings and run_id",
    )
    for r in [0, 1]:
        p.add_argument(
            f"--rank{r}",
            nargs=3,
            type=Path,
            required=True,
            metavar=("STDOUT", "ROWS", "LAST"),
        )
    a = p.parse_args()
    print(assemble(a.directory, json.loads(a.receipt.read_text()), [a.rank0, a.rank1]))
