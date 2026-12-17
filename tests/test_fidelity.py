import json
import math
from pathlib import Path

import numpy as np
import pytest

from benchmarks import fidelity as f
from benchmarks.corpus import LENGTHS, inputs, positions


def scalar(x, y, target):
    def probabilities(values):
        weights = [math.exp(float(v) - max(values)) for v in values]
        return [v / math.fsum(weights) for v in weights]

    def top(values):
        return sorted(range(len(values)), key=lambda i: (-float(values[i]), i))[:5]

    a, b = top(x), top(y)
    p, q = probabilities(x), probabilities(y)
    return [
        math.fsum(i * math.log(i / j) for i, j in zip(p, q)),
        a[0] == b[0],
        len(set(a) & set(b)) / 5,
        -math.log(q[target]),
        math.log(p[target] / q[target]),
    ]


def test_scalar_with_ties_offsets_and_reversed_kl():
    rng = np.random.default_rng(1234)
    x = rng.integers(-4, 5, (41, 73)).astype("f8")
    y = rng.integers(-4, 5, x.shape).astype("f8")
    x[0] = 0
    y[0] = 0
    y[0, 70] = 2
    targets = rng.integers(0, x.shape[1], len(x))
    expected = [scalar(a, b, t) for a, b, t in zip(x, y, targets)]
    values = f.measure(x + 10000, y - 10000, targets)
    np.testing.assert_allclose(values, expected, atol=1e-13)
    assert values[0, 2] == 0.8
    assert values[0, 0] != pytest.approx(f.measure(y, x, targets)[0, 0])
    same = f.measure(x, x + 12, targets)
    np.testing.assert_array_equal(
        same[:, [0, 1, 2, 4]], np.tile([0, 1, 1, 0], (len(x), 1))
    )
    for invalid in (np.nan, np.inf, -np.inf):
        y[2, 15] = invalid
        with pytest.raises(ValueError, match="finite"):
            f.measure(x, y, targets)
    with pytest.raises(ValueError, match="target"):
        f.measure(x, x, [-1] * len(x))


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    # A deliberately different predecessor and successor at each sampled position.
    doc = {
        "name": "unit",
        "domain": "control",
        "ids": [0, 4, 7, 12, 23, 99],
        "positions": [1, 3, 5],
    }
    plan = {"suite": "unit", "docs": [doc]}
    data = f.canonical(plan)
    monkeypatch.setitem(f.PINS, "unit", f.sha(data))
    (tmp_path / "plan.json").write_bytes(data)
    for arm, rev in f.MODELS.items():
        root = tmp_path / arm
        root.mkdir()
        (root / "unit.ids").write_text("0 4 7 12 23")
        (root / "unit.positions").write_text("1 3 5")
        logits = np.zeros((3, f.VOCAB), dtype="<f4")
        if arm == "l19":
            logits[[0, 1, 2], [4, 12, 99]] = [1, 2, 3]
        if arm == "mia":
            logits[[0, 1, 2], [0, 7, 23]] = [1, 2, 3]
        path = root / "unit.f32"
        logits.tofile(path)
        receipt = dict(
            f.CONTROL,
            plan=f.sha(data),
            arm=arm,
            checkpoint=rev,
            runtime="synthetic",
            settings="unit",
            run_id=arm,
            sha256={"unit": f.digest(path)},
        )
        (root / "run.json").write_text(json.dumps(receipt))
    return tmp_path


def test_full_vocab_files_to_report(fixture):
    out = f.score(fixture, ["l19", "mia", "repeat"])
    assert out["positions"] == 3
    assert out["paired"]["l19_minus_mia"]["delta_nll_nats"] == pytest.approx(-2)
    assert "paired_95pct_conditional_on_domains" not in out["paired"]
    assert out["results"]["repeat"]["document_mean"]["kl_nats"] == 0
    for i, row in enumerate(out["results"]["l19"]["rows"]["unit"], start=1):
        normalizer = math.log1p(math.expm1(i) / f.VOCAB)
        assert row[0] == pytest.approx(normalizer - i / f.VOCAB, abs=1e-13)
        assert row[3] == pytest.approx(math.log(f.VOCAB) + normalizer - i)
    assert out["results"]["l19"]["by_prefix_tokens"]["1-512"]["positions"] == 3
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize(
    "error",
    [
        "ids",
        "positions",
        "plan",
        "truncated",
        "reorder",
        "missing",
        "checkpoint",
        "duplicate",
        "nonfinite",
        "wrong_arm",
        "topk",
    ],
)
def test_corruption(fixture, error):
    d = fixture / "l19"
    p = d / "unit.f32"
    m = json.loads((d / "run.json").read_text())
    if error == "ids":
        (d / "unit.ids").write_text("0 4 7 12 24")
    if error == "positions":
        (d / "unit.positions").write_text("0 2 4")
    if error == "plan":
        (fixture / "plan.json").write_bytes((fixture / "plan.json").read_bytes() + b" ")
    if error == "truncated":
        p.write_bytes(p.read_bytes()[:-4])
    if error == "reorder":
        np.fromfile(p, "<f4").reshape(3, -1)[::-1].tofile(p)
    if error == "missing":
        p.unlink()
    if error == "checkpoint":
        m["checkpoint"] = f.MODELS["mia"]
    if error == "duplicate":
        m["run_id"] = "original"
    if error == "wrong_arm":
        m["arm"] = "mia"
    if error == "topk":
        m["vocab"] = 20
    if error == "nonfinite":
        with p.open("r+b") as h:
            h.write(np.float32(np.nan).tobytes())
        m["sha256"]["unit"] = f.digest(p)
    (d / "run.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        f.score(fixture, ["l19"])


def test_paired_bootstrap():
    groups = ["a"] * 4 + ["b"] * 4
    x = np.repeat(np.array([[-1.0] * 5, [1.0] * 5]), 4, axis=0)
    out = f.paired(x, groups)
    assert out["drop_domain_kl_nats"] == {"a": 1, "b": -1}
    assert out["paired_95pct_conditional_on_domains"]["kl_nats"] == [0, 0]


def test_panel_report_from_saved_rows():
    report = json.loads(Path(f.__file__).with_name("panel-numerical.json").read_text())
    docs = list(inputs("panel"))
    names = [d["name"] for d in docs]
    domains = [d["domain"] for d in docs]
    runs = report["runs"]
    assert runs["repeat"]["sha256"] == runs["original"]["sha256"]
    for arm, checkpoint in f.MODELS.items():
        assert runs[arm]["checkpoint"] == checkpoint
        assert runs[arm]["plan"] == report["plan"] == f.PINS["panel"]
        assert set(runs[arm]["sha256"]) == set(names)

    means = {}
    for arm, result in report["results"].items():
        rows = np.array([result["rows"][name] for name in names])
        assert rows.shape == (24, 32, 5) and np.isfinite(rows).all()
        means[arm] = rows.mean(axis=1)
        assert f.stats(means[arm]) == pytest.approx(result["document_mean"])
        for domain in set(domains):
            subset = means[arm][np.asarray(domains) == domain]
            expected = dict(f.stats(subset), documents=len(subset))
            assert expected == pytest.approx(result["by_domain"][domain])
    paired = f.paired(means["l19"] - means["mia"], domains)
    for key, values in paired.items():
        for metric, value in values.items():
            np.testing.assert_allclose(value, report["paired"][key][metric])


def test_nested_and_disjoint():
    seen = set()
    for suite, count in zip(LENGTHS, [1, 24, 3, 3, 3]):
        docs = list(inputs(suite))
        assert len(docs) == count
        for doc in docs:
            if suite in ["smoke", "panel", "16k"]:
                assert doc["sha256"] not in seen
                seen.add(doc["sha256"])
            p = positions(doc["name"], suite)
            assert 1 <= min(p) and max(p) <= LENGTHS[suite] and sorted(set(p)) == p
            if suite in ["64k", "256k"]:
                assert p[:-32] == positions(
                    doc["name"], "16k" if suite == "64k" else "64k"
                )


def test_tp_join(tmp_path, monkeypatch):
    from benchmarks.import_tp import assemble

    doc = {"name": "test", "ids": [0, 4, 3], "positions": [1, 2], "domain": "unit"}
    raw = f.canonical({"suite": "smoke", "docs": [doc]})
    (tmp_path / "plan.json").write_bytes(raw)
    monkeypatch.setitem(f.PINS, "smoke", f.sha(raw))
    width = f.VOCAB // 2
    files = []
    for rank in [0, 1]:
        log, rows, last = [tmp_path / f"{rank}.{k}" for k in ("log", "rows", "last")]
        log.write_text(
            f"0 4\n1 2\nslice {rank * width} {width} {width * 2}\nslice {rank * width} {width} {width}\nDONE\n"
        )
        x = np.zeros((2, width), dtype="<f4")
        x[rank, 42] = 10
        x.tofile(rows)
        x[1].tofile(last)
        files.append([log, rows, last])
    receipt = {
        "runtime": "fixture",
        "settings": "unit",
        "run_id": "a",
        "arm": "l19",
        "checkpoint": f.MODELS["l19"],
    }
    with pytest.raises(ValueError, match="slice"):
        assemble(tmp_path, receipt, files[::-1])
    assert assemble(tmp_path, receipt, files)["kl_nats"] == 0
    logits = f.rows(tmp_path, "l19", doc)
    assert logits.argmax(axis=1).tolist() == [42, width + 42]
    files[1][2].write_bytes(bytes(4 * width))
    with pytest.raises(ValueError, match="Last-row control"):
        assemble(tmp_path, dict(receipt, arm="mia", checkpoint=f.MODELS["mia"]), files)
