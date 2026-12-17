"""Pair full-vocabulary measurements from the 256-document comparison."""

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .corpus import PINS, VOCAB
from .fidelity import band, digest, load_plan, paired, stats

ARMS = ("l19", "mia")


def validate(row, arm, doc, i, j, p):
    identity = (arm, doc["name"], i, j, p, doc["ids"][p])
    if (
        tuple(row[k] for k in ("arm", "doc", "index", "row", "position", "target"))
        != identity
    ):
        raise ValueError(f"{arm} document {i} position {p} differs from plan")
    ref, cand = row["ref_top5"], row["cand_top5"]
    for top in (ref, cand):
        if (
            len(top) != 5
            or len(set(top)) != 5
            or any(type(t) is not int or t < 0 or t >= VOCAB for t in top)
        ):
            raise ValueError("Invalid top-five IDs")
    hits = len(set(ref).intersection(cand))
    match = ref[0] == cand[0]
    if row["top1"] != match or row["top5"] != hits:
        raise ValueError("Invalid top-token statistics")
    kl, nll, ref_nll = row["kl"], row["nll"], row["ref_nll"]
    if not all(math.isfinite(v) and v >= -1e-10 for v in (kl, nll, ref_nll)):
        raise ValueError("Invalid distribution metric")
    return [max(0.0, kl), int(match), hits / 5, nll, nll - ref_nll]


def join_rows(docs, left, right):
    expected = (
        (doc, i, j, p)
        for i, doc in enumerate(docs)
        for j, p in enumerate(doc["positions"])
    )
    for (doc, i, j, p), a, b in zip(expected, left, right, strict=True):
        if a["ref_top5"] != b["ref_top5"] or not math.isclose(
            a["ref_nll"], b["ref_nll"], abs_tol=1e-10, rel_tol=1e-10
        ):
            raise ValueError(f"Different reference at {doc['name']} position {p}")
        yield [validate(row, arm, doc, i, j, p) for row, arm in zip((a, b), ARMS)]


def describe(rows):
    return dict(
        positions=len(rows),
        reference_nll_nats=float((rows[:, 0, 3] - rows[:, 0, 4]).mean()),
        **{name: stats(rows[:, k]) for k, name in enumerate(ARMS)},
    )


def summarise(docs, rows):
    domains = [d["domain"] for d in docs]
    names = [d["name"] for d in docs]
    means = rows.reshape(len(docs), -1, 2, 5).mean(axis=1)
    delta = means[:, 0, :] - means[:, 1, :]
    by_domain = {}
    for domain in sorted(set(domains)):
        subset = means[np.asarray(domains) == domain]
        by_domain[domain] = dict(
            documents=len(subset),
            l19_lower_kl=int((subset[:, 0, 0] < subset[:, 1, 0]).sum()),
            **{name: stats(subset[:, k]) for k, name in enumerate(ARMS)},
        )
    bands = np.array([band(p) for doc in docs for p in doc["positions"]])
    nll = rows[:, 0, 3] - rows[:, 0, 4]
    levels = np.searchsorted([0.1, 1.0, 3.0], nll, side="right")
    return {
        "documents": len(docs),
        "l19_lower_kl": int((delta[:, 0] < 0).sum()),
        "mia_lower_kl": int((delta[:, 0] > 0).sum()),
        "median_paired_kl_nats": float(np.median(delta[:, 0])),
        "overall": describe(rows),
        "paired": paired(delta, domains),
        "by_domain": by_domain,
        "by_prefix_tokens": {
            b: describe(rows[bands == b]) for b in dict.fromkeys(bands)
        },
        "by_reference_nll": {
            b: describe(rows[levels == i])
            for i, b in enumerate(["<0.1", "0.1-1", "1-3", ">=3"])
            if np.any(levels == i)
        },
        "by_document": {
            name: {arm: stats(values[k : k + 1]) for k, arm in enumerate(ARMS)}
            for name, values in zip(names, means, strict=True)
        },
    }


def score(plan_dir, capture_dir):
    plan = load_plan(plan_dir)
    if plan["suite"] != "full":
        raise ValueError("Expected full plan")
    files = {arm: capture_dir / arm / "rows.jsonl" for arm in ARMS}
    with ExitStack() as stack:
        records = [
            map(json.loads, stack.enter_context(file.open("rb")))
            for file in files.values()
        ]
        rows = np.asarray(list(join_rows(plan["docs"], *records)))
    return dict(
        plan=PINS["full"],
        models=plan["models"],
        sha256={arm: digest(f) for arm, f in files.items()},
        **summarise(plan["docs"], rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan_dir", type=Path)
    parser.add_argument("capture_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.plan_dir, args.capture_dir), allow_nan=False, indent=2))
