"""Compare paired, raw next-token distributions on a predeclared text panel."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .corpus import MODELS, PINS, VOCAB, canonical, sha

CONTROL = {
    "logits": "raw-f32-le",
    "vocab": VOCAB,
    "vocab_begin": 0,
    "teacher_forced": True,
}
METRICS = ("kl_nats", "top1", "top5_overlap", "nll_nats", "delta_nll_nats")


def load_plan(directory):
    raw = (directory / "plan.json").read_bytes()
    plan = json.loads(raw)
    if sha(raw) != PINS[plan["suite"]]:
        raise ValueError("Plan differs from the published input and position digest")
    return plan


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def observed(path):
    return list(map(int, path.read_text().split()))


def check(directory, plan, arm):
    """Check an offline reader's observed inputs, provenance and complete output."""
    root = directory / arm
    meta = json.loads((root / "run.json").read_text())
    expected = dict(CONTROL, arm=arm, checkpoint=MODELS[arm], plan=sha(canonical(plan)))
    for name, value in expected.items():
        if canonical(meta.get(name)) != canonical(value):
            raise ValueError(f"{arm}: wrong {name}")
    for name in ("runtime", "settings", "run_id"):
        if not isinstance(meta.get(name), str) or not meta[name].strip():
            raise ValueError(f"{arm}: missing {name}")
    wanted = {d["name"] for d in plan["docs"]}
    if set(meta["sha256"]) != wanted or {x.stem for x in root.glob("*.f32")} != wanted:
        raise ValueError(f"{arm}: missing or extra documents")
    for doc in plan["docs"]:
        name = doc["name"]
        if observed(root / f"{name}.ids") != doc["ids"][:-1]:
            raise ValueError(f"{arm}/{name}: runtime input mismatch")
        if observed(root / f"{name}.positions") != doc["positions"]:
            raise ValueError(f"{arm}/{name}: wrong row indices")
        path = root / f"{name}.f32"
        if (
            path.stat().st_size != 4 * VOCAB * len(doc["positions"])
            or digest(path) != meta["sha256"][name]
        ):
            raise ValueError(f"{arm}/{name}: truncated or changed logits")
    return meta


def distribution(x):
    if x.ndim != 2 or x.shape[1] < 5 or not np.isfinite(x).all():
        raise ValueError("Expected finite, full-vocabulary rows")
    shifted = x.astype(np.float64) - x.max(axis=1, keepdims=True)
    logs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    # argpartition alone does not specify which IDs survive a tie at rank 5.
    cutoff = np.partition(x, -5, axis=1)[:, -5]
    top = np.empty((len(x), 5), dtype=np.int64)
    for i, row in enumerate(x):
        above = np.flatnonzero(row > cutoff[i])
        tied = np.flatnonzero(row == cutoff[i])[: 5 - len(above)]
        top[i] = np.concatenate([above[np.argsort(-row[above], kind="stable")], tied])
    return logs, top


def measure(reference, trial, targets):
    targets = np.asarray(targets)
    if (
        reference.shape != trial.shape
        or targets.shape != (len(reference),)
        or targets.dtype.kind not in "iu"
        or (targets < 0).any()
        or (targets >= reference.shape[1]).any()
    ):
        raise ValueError("Wrong row, vocabulary or target")
    p, ranks = distribution(reference)
    q, other = distribution(trial)
    kl = (np.exp(p) * (p - q)).sum(axis=1)
    if (kl < -1e-11).any():
        raise ArithmeticError("Negative KL")
    hits = (ranks[:, :, None] == other[:, None, :]).any(axis=2).mean(axis=1)
    i = np.arange(len(p))
    return np.column_stack(
        (
            kl.clip(min=0),
            ranks[:, 0] == other[:, 0],
            hits,
            -q[i, targets],
            p[i, targets] - q[i, targets],
        )
    )


def rows(root, arm, doc):
    return np.memmap(
        root / arm / (doc["name"] + ".f32"),
        mode="r",
        dtype="<f4",
        shape=(len(doc["positions"]), VOCAB),
    )


def stats(matrix):
    m = matrix.mean(axis=0)
    return dict(zip(METRICS, m.tolist()), ppl_ratio=float(np.exp(m[-1])))


def band(p):
    low = 1
    for hi in (512, 2048, 4096, 16384, 65536, 262144):
        if p <= hi:
            return f"{low}-{hi}"
        low = hi + 1
    raise ValueError("Unexpected context length")


def paired(values, domains):
    # Fixed, balanced panel. Resample whole documents within each domain,
    # taking the two candidates together. No token-level confidence claims.
    groups = sorted(set(domains))
    diffs = [values[np.asarray(domains) == g] for g in groups]
    means = np.array([d.mean(axis=0) for d in diffs])
    out = {"l19_minus_mia": dict(zip(METRICS, means.mean(axis=0).tolist()))}
    if len(groups) < 2 or min(map(len, diffs)) < 4:
        return out
    rng = np.random.default_rng(1214)
    draws = np.mean(
        [d[rng.integers(len(d), size=(10000, len(d)))].mean(axis=1) for d in diffs],
        axis=0,
    )
    out["paired_95pct_conditional_on_domains"] = dict(
        zip(METRICS, np.quantile(draws, [0.025, 0.975], axis=0).T.tolist())
    )
    out["drop_domain_kl_nats"] = {
        g: float(np.delete(means, i, axis=0)[:, 0].mean()) for i, g in enumerate(groups)
    }
    return out


def score(directory, arms):
    plan = load_plan(directory)
    if not arms or len(set(arms)) != len(arms) or "original" in arms:
        raise ValueError("Specify distinct candidate arms")
    runs = {a: check(directory, plan, a) for a in ["original", *arms]}
    if len({r["run_id"] for r in runs.values()}) != len(runs):
        raise ValueError("Reused capture ID")
    if "repeat" in arms:
        for key in ("runtime", "settings"):
            if runs["original"][key] != runs["repeat"][key]:
                raise ValueError(f"Repeat changed {key}")
    if plan["suite"] == "panel" and "repeat" not in arms:
        raise ValueError("Include a fresh reference repeat to measure numerical drift")
    docs = plan["docs"]
    report = {
        "suite": plan["suite"],
        "plan": sha(canonical(plan)),
        "runs": runs,
        "documents": len(docs),
        "positions": sum(len(d["positions"]) for d in docs),
        "results": {},
    }
    means = {}
    for a in arms:
        by_doc = {}
        by_domain = {}
        by_position = {}
        per_row = {}
        for doc in docs:
            original = rows(directory, "original", doc)
            candidate = rows(directory, a, doc)
            pos = doc["positions"]
            targets = np.array(doc["ids"])[pos]
            values = np.vstack(
                [
                    measure(
                        original[i : i + 8], candidate[i : i + 8], targets[i : i + 8]
                    )
                    for i in range(0, len(pos), 8)
                ]
            )
            name = doc["name"]
            by_doc[name] = stats(values)
            by_domain.setdefault(doc["domain"], []).append(values.mean(axis=0))
            per_row[name] = values.tolist()
            for p, row in zip(pos, values):
                by_position.setdefault(band(p), []).append(row)
        means[a] = np.array([np.mean(v, axis=0) for v in per_row.values()])
        # Each document contributes equally. The long probes deliberately
        # sample more densely near the start, so report each band separately.
        report["results"][a] = {
            "document_mean": stats(means[a]),
            "reference_nll_nats": float((means[a][:, 3] - means[a][:, 4]).mean()),
            "by_domain": {
                g: dict(stats(np.array(m)), documents=len(m))
                for g, m in by_domain.items()
            },
            "by_prefix_tokens": {
                g: dict(stats(np.array(m)), positions=len(m))
                for g, m in by_position.items()
            },
            "by_document": by_doc,
            "columns": METRICS,
            "rows": per_row,
        }
    if "mia" in arms and "l19" in arms:
        report["paired"] = paired(
            means["l19"] - means["mia"], [d["domain"] for d in docs]
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("arms", nargs="+", choices=["repeat", "l19", "mia"])
    args = p.parse_args()
    print(json.dumps(score(args.directory, args.arms), allow_nan=False, indent=2))
