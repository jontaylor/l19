import json
from collections import Counter

import numpy as np
import pytest

from benchmarks.corpus import MODELS, PINS, SOURCES, inputs, positions
from benchmarks.fidelity import METRICS, paired, stats
from benchmarks.full import join_rows, summarise


def test_full_plan_is_disjoint_and_balanced():
    documents = list(inputs("full"))
    assert len(documents) == 256
    assert set(Counter(d["domain"] for d in documents).values()) == {16}
    previous = json.loads(SOURCES.read_text())
    for key in ("url", "name", "sha256"):
        values = {d[key] for d in documents}
        assert len(values) == 256
        assert values.isdisjoint({d[key] for d in previous})
    for d in documents:
        assert [(p - 1) // 16 for p in positions(d["name"], "full")] == list(range(256))


def example():
    doc = {"name": "test", "domain": "one", "ids": [0, 4, 2], "positions": [2]}
    a = {
        "arm": "l19",
        "doc": "test",
        "index": 0,
        "row": 0,
        "position": 2,
        "target": 2,
        "ref_nll": 1.3,
        "nll": 1.4,
        "kl": 0.05,
        "top1": 1,
        "top5": 4,
        "ref_top5": [2, 3, 4, 5, 6],
        "cand_top5": [2, 3, 4, 6, 7],
    }
    b = dict(a, arm="mia", kl=0.2, top1=0, cand_top5=[3, 2, 4, 6, 7])
    return doc, a, b


def test_join_and_paired_direction():
    doc, a, b = example()
    r = np.asarray(list(join_rows([doc], [a], [b])))
    m = summarise([doc], r)
    assert m["l19_lower_kl"] == 1
    assert m["paired"]["l19_minus_mia"]["kl_nats"] == pytest.approx(-0.15)
    assert m["overall"]["reference_nll_nats"] == pytest.approx(1.3)
    assert m["overall"]["mia"]["top5_overlap"] == pytest.approx(0.8)
    assert m["overall"]["l19"]["delta_nll_nats"] == pytest.approx(0.1)
    assert m["by_reference_nll"]["1-3"]["positions"] == 1
    json.dumps(m, allow_nan=False)


@pytest.mark.parametrize(
    "bad",
    [
        {"target": 5},
        {"doc": "another"},
        {"arm": "l19"},
        {"position": 1},
        {"row": 1},
        {"index": 1},
        {"ref_nll": 1.4},
        {"ref_top5": [3, 2, 4, 5, 6]},
        {"cand_top5": [3, 2, 2, 6, 7]},
        {"top1": 1},
        {"top5": 3},
        {"kl": float("nan")},
        {"kl": -1e-3},
        {"nll": float("inf")},
    ],
)
def test_bad_pair(bad):
    doc, a, b = example()
    with pytest.raises(ValueError):
        list(join_rows([doc], [a], [dict(b, **bad)]))


def test_incomplete_pair():
    doc, a, b = example()
    for rows in ([], [b, b]):
        with pytest.raises(ValueError):
            list(join_rows([doc], [a], rows))


def test_full_report_from_document_means():
    report = json.loads(SOURCES.with_name("full-numerical.json").read_text())
    docs = list(inputs("full"))
    names = [doc["name"] for doc in docs]
    domains = [doc["domain"] for doc in docs]
    assert report["plan"] == PINS["full"] and report["models"] == MODELS
    assert report["documents"] == len(docs) == 256
    assert report["overall"]["positions"] == 65536
    assert set(report["by_document"]) == set(names)
    means = {}
    for arm in ("l19", "mia"):
        rows = [report["by_document"][name][arm] for name in names]
        means[arm] = np.array([[row[k] for k in METRICS] for row in rows])
        assert stats(means[arm]) == pytest.approx(report["overall"][arm])
        for domain in set(domains):
            subset = means[arm][np.asarray(domains) == domain]
            assert stats(subset) == pytest.approx(report["by_domain"][domain][arm])
        for key in ("by_prefix_tokens", "by_reference_nll"):
            parts = list(report[key].values())
            counts = [part["positions"] for part in parts]
            assert sum(counts) == 65536
            for m in METRICS:
                pooled = np.average([part[arm][m] for part in parts], weights=counts)
                assert pooled == pytest.approx(report["overall"][arm][m])

    diff = means["l19"] - means["mia"]
    assert (diff[:, 0] < 0).sum() == report["l19_lower_kl"]
    assert (diff[:, 0] > 0).sum() == report["mia_lower_kl"]
    assert np.median(diff[:, 0]) == pytest.approx(report["median_paired_kl_nats"])
    for key, values in paired(diff, domains).items():
        for metric, value in values.items():
            np.testing.assert_allclose(value, report["paired"][key][metric])
