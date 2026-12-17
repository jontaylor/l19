"""One real packet pushed through the same pipes used by SSH workers."""

import json
import struct
import subprocess
import sys
from contextlib import closing
from hashlib import sha256

import pytest

from l19.encode import encode
from l19.fixture import GOLD, tensors
from l19.packet import SIZE
from l19.queue import Queue, initialise
from l19.remote import worker
from l19.solver import Solver


def snapshot(root):
    data = bytearray()
    header = {}
    for role, w, s in tensors():
        for kind, dtype, x in [("weight", "I8", w), ("scale", "F8_E8M0", s)]:
            key = f"layers.0.ffn.experts.0.{role}.{kind}"
            header[key] = {
                "dtype": dtype,
                "shape": x.shape,
                "data_offsets": [len(data), len(data) + x.nbytes],
            }
            data.extend(x.tobytes())
    name = "fixture.safetensors"
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    (root / name).write_bytes(struct.pack("<Q", len(h)) + h + data)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(header, name)})
    )


def client(root):
    return subprocess.Popen(
        [sys.executable, "-m", "l19", "dispatch", root],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )


def test_disconnect_pause_resume(tmp_path):
    snapshot(tmp_path)
    root = tmp_path / "build"
    initialise(root, tmp_path, [(0, 0, 0), (1, 0, 0)])
    with closing(Queue(root)) as q:
        with client(root) as proc:
            proc.stdin.write(b"L19S1")
            proc.stdin.flush()
            assert proc.stdout.read(1) == b"J"
            # The other process is holding rank 0. Rank 1 can still advance.
            with q.claim() as key:
                assert key == (1, 0, 0)
            proc.kill()
            proc.wait()
        q.pause(True)
        with q.claim() as key:
            assert key is None
        q.pause(False)
        assert q.status()["completed"] == 0
        # Simulate a torn uncredited write.
        shard = root / "rank-0/layer-00.bin"
        shard.write_bytes(b"prefix")
        solver = Solver()

        def fit(x):
            q.pause(True)
            return encode(x, solver), solver.name

        with client(root) as proc:
            worker(fit, proc.stdout, proc.stdin)
            assert proc.wait(timeout=15) == 0
        assert q.status()["completed"] == 1
        assert sha256(shard.read_bytes()).hexdigest() == GOLD
        before = shard.stat().st_mtime_ns
        with pytest.raises(ValueError, match="incomplete"):
            q.verify()
        q.pause(False)
        assert q.run(fit) == 1
        assert shard.stat().st_mtime_ns == before
        assert q.verify() == 2
        info = json.loads((root / "manifest.json").read_bytes())
        assert not info["full"] and len(info["records"]) == 2
        assert (root / "rank-1/layer-00.bin").stat().st_size == SIZE
        shard.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="bad packet"):
            q.verify()


def test_changed_snapshot(tmp_path):
    snapshot(tmp_path)
    with pytest.raises(ValueError, match="absent"):
        initialise(tmp_path / "out", tmp_path, [(0, 0, 1)])
    initialise(tmp_path / "out", tmp_path, [(0, 0, 0)])
    (tmp_path / "fixture.safetensors").write_bytes(b"changed")
    with (
        closing(Queue(tmp_path / "out")) as q,
        pytest.raises(ValueError, match="snapshot changed"),
    ):
        q.run(None)
