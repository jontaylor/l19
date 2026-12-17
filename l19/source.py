"""Read only the requested expert from an indexed local safetensors checkpoint."""

import json
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np

ROLES = ("w1", "w3", "w2")
SHAPES = {"w1": (2304, 5120), "w3": (2304, 5120), "w2": (5120, 2304)}
LAYERS, EXPERTS = 40, 384
REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"


def projection(weight, scale, role):
    """Return exact integer units of 2**-11. Reject inexact subunits."""
    rows, cols = SHAPES[role]
    w = np.frombuffer(weight, "u1").reshape(rows, cols // 2)
    e = np.frombuffer(scale, "u1").reshape(rows, cols // 32)
    if e.min() < 112 or e.max() > 127:
        raise ValueError("unsupported E8M0 exponent")
    digits = np.empty((rows, cols), "u1")
    digits[:, ::2] = w & 15
    digits[:, 1::2] = w >> 4
    levels = np.array(
        [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.int32
    )
    units = levels[digits].reshape(rows, -1, 32) << (e[:, :, None] - 112)
    if (units & 31).any():
        raise ValueError("MXFP4 values do not lie on the L19S source lattice")
    return (units >> 5).astype("<i2").reshape(rows, cols)


def half(matrices, rank):
    if rank not in (0, 1):
        raise ValueError("rank must be 0 or 1")
    return np.concatenate(
        [
            np.split(matrices[role], 2, axis=int(role == "w2"))[rank].reshape(-1, 2048)
            for role in ROLES
        ]
    )


def join(pages):
    """Reassemble two decoded ranks into the original HF matrix layout."""
    if len(pages) != 2:
        raise ValueError("need both ranks")
    return {
        role: np.concatenate(
            [
                np.split(p, 3)[i].reshape(
                    (5120, 1152) if role == "w2" else (1152, 5120)
                )
                for p in pages
            ],
            axis=int(role == "w2"),
        )
        for i, role in enumerate(ROLES)
    }


@lru_cache(maxsize=32)
def header(path):
    with path.open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        if size > 100_000_000:
            raise ValueError("invalid safetensors header length")
        return 8 + size, json.loads(f.read(size))


class Source:
    def __init__(self, root):
        self.root = Path(root)
        self.index = (self.root / "model.safetensors.index.json").read_bytes()
        self.entries = json.loads(self.index)["weight_map"]

    def tensor(self, name, dtype, shape):
        filename = self.entries[name]
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("expected a local shard basename")
        path = self.root / filename
        offset, h = header(path)
        spec = h[name]
        start, end = spec["data_offsets"]
        expected = (
            int(np.prod(shape))
            * {"F16": 2, "I16": 2, "I32": 4, "I8": 1, "F8_E8M0": 1}[dtype]
        )
        if (
            spec["dtype"] != dtype
            or spec["shape"] != list(shape)
            or start < 0
            or end - start != expected
        ):
            raise ValueError(f"unexpected type or layout for {name}")
        with path.open("rb") as f:
            f.seek(offset + start)
            data = f.read(expected)
        if len(data) != expected:
            raise ValueError(f"truncated tensor {name}")
        return data

    def expert(self, layer, expert):
        result = {}
        for role in ROLES:
            prefix = f"layers.{layer}.ffn.experts.{expert}.{role}"
            n, k = SHAPES[role]
            w = self.tensor(prefix + ".weight", "I8", (n, k // 2))
            s = self.tensor(prefix + ".scale", "F8_E8M0", (n, k // 32))
            result[role] = projection(w, s, role)
        return result
