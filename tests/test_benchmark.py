import csv
from pathlib import Path

import numpy as np
import pytest

from benchmarks.compare import PANEL
from benchmarks.pixel import MARKER, H, inner
from benchmarks.sample import get


@pytest.mark.parametrize("width", [40, 48])
def test_cyclic_decoder(width):
    # Literal bit reader independent of the packed NumPy implementation.
    raw = np.random.default_rng(0).bytes(width * 2)
    bits = "".join(
        f"{int.from_bytes(raw[i : i + 4], 'little'):032b}"
        for i in range(0, len(raw), 4)
    )
    tile = inner(raw, 16, 16, width)
    assert np.max(abs(H @ H - np.eye(128))) < 1e-14
    last = 0
    for i in range(256):
        last += 3 if width == 48 or i % 2 else 2
        state = int((bits[-16:] + bits)[last : last + 16], 2)
        summed = sum(((state * MARKER) >> shift) & 255 for shift in (0, 8, 16, 24))
        a, b = np.array([0x1EEE, 0xC931], "<u2").view("<f2").astype("f8")
        value = np.float16(a * (1024 + summed) + b)
        row = (i // 8 % 4) * 2 + i % 2 + 8 * (i // 2 % 2)
        col = i // 32 + 8 * (i // 4 % 2)
        assert tile[row, col] == value


def test_no_full_download(monkeypatch):
    class Server:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("benchmarks.sample.urlopen", lambda *args, **kwargs: Server())
    with pytest.raises(ValueError, match="refused"):
        get("https://example.invalid/file", 0, 8)


def test_reported_totals():
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    with open(root / "panel.csv") as f:
        rows = list(csv.DictReader(f))
    for probe, expected in [
        (False, [0.10664715, 0.25329083]),
        (True, [0.17481050, 0.42858211]),
    ]:
        group = [x for x in rows if (x["role"] == "probe") == probe]
        assert {(int(r["layer"]), int(r["expert"])) for r in group} == set(PANEL)
        sse = np.array(
            [[r["source_sq"], r["l19_sse"], r["pixel_sse"]] for r in group], float
        )
        assert np.all(sse[:, 1] < sse[:, 2])
        assert sum(int(x["count"]) for x in group) == (6553600 if probe else 353894400)
        x, a, b = sse.sum(0)
        np.testing.assert_allclose(np.sqrt([a / x, b / x]), expected, atol=1e-8)


def test_same_experts_and_summaries():
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    with (root / "panel.csv").open() as f:
        baseline = list(csv.DictReader(f))
    with (root / "mia.csv").open() as f:
        rows = list(csv.DictReader(f))
    for a, b in zip(baseline, rows, strict=True):
        assert all(
            a[k] == b[k]
            for k in (
                "layer",
                "expert",
                "role",
                "count",
                "source_sq",
                "l19_sse",
                "l19_bytes",
            )
        )
        assert float(b["l19_sse"]) < float(b["mia_sse"])
    for width, expected in [
        (40, [0.10617943, 0.23428915]),
        (48, [0.10669925, 0.16568548]),
    ]:
        group = [
            r
            for r in rows
            if r["role"] != "probe" and (r["layer"] == "22") == (width == 40)
        ]
        assert len(group) == (3 if width == 40 else 27)
        assert all(
            int(r["mia_bytes"]) == int(r["count"]) * width // 128 + 14852 for r in group
        )
        x, a, b = np.sum(
            [[float(r[k]) for k in ("source_sq", "l19_sse", "mia_sse")] for r in group],
            axis=0,
        )
        np.testing.assert_allclose(np.sqrt([a / x, b / x]), expected, atol=1e-8)
