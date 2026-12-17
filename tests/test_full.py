import json
from collections import Counter

import numpy as np
import pytest

from benchmarks.corpus import SOURCES, inputs, positions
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
