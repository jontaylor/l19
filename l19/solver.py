"""Build one native solver on demand. No binary or CUDA dependency for reading."""

import ctypes as ct
import hashlib
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .packet import BOOK, PAGE, values

NATIVE = Path(__file__).parent / "native"
BACKENDS = ("auto", "portable", "vnni", "neon", "cuda")


def best_cpu():
    arch = platform.machine()
    try:
        fields = [
            set(line.split(":", 1)[1].split())
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.split(":")[0].strip() in ("flags", "Features")
        ]
    except OSError:
        return "portable"
    if fields:
        common = set.intersection(*fields)
        if arch == "x86_64" and {"avx512f", "avx512bw", "avx512_vnni"} <= common:
            return "vnni"
        if arch == "aarch64" and "asimd" in common:
            return "neon"
    return "portable"


def build(name):
    if name == "cuda":
        args = [
            "nvcc",
            "-O3",
            "-std=c++17",
            "-arch=native",
            "-shared",
            "-Xcompiler=-fPIC",
        ]
        sources = ["cuda.cu"]
    else:
        args = ["c++", "-O3", "-std=c++20", "-shared", "-fPIC", "-fopenmp"]
        sources = ["pairs.cpp", "offset.hpp"]
        if name == "neon":
            args.append("-DUSE_NEON")
        elif name == "vnni":
            sources[0] = "vnni.cpp"
            args += ["-mavx512vnni", "-mavx512bw", "-mavx512f", "-DDOT=1", "-DWIDTH=3"]
        elif name != "portable":
            raise ValueError("unknown backend")
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "l19"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = hashlib.sha256(repr((platform.machine(), args)).encode())
    key.update(subprocess.check_output([args[0], "--version"]))
    if name == "cuda":
        key.update(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
            )
        )
    for filename in sources:
        key.update((NATIVE / filename).read_bytes())
    lib = root / f"{name}-{key.hexdigest()}.so"
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / "solver.so"
            subprocess.run(
                [*args, str(NATIVE / sources[0]), "-o", str(path)], check=True
            )
            path.replace(lib)
    return ct.CDLL(str(lib))


def _tables(dot):
    base = values(np.arange(524288, dtype="u4")).astype("i4")
    for gain in range(3):
        tab = base << gain
        if dot:
            a, b = tab.reshape(64, 128, 64, 2).transpose(1, 0, 2, 3).reshape(-1, 2).T
            tiles = [
                np.ascontiguousarray(np.column_stack(pair), dtype="i2")
                for pair in [(a + b, a - b), (2 * a, 2 * b)]
            ]
        else:
            tiles = [
                np.ascontiguousarray(
                    (tab * 2).reshape(64, 128, 4, 16, 2).transpose(1, 2, 0, 4, 3),
                    dtype="i2",
                )
            ]
        yield tab, tiles


def cuda_groups(x, gain):
    """Gather compact rows and pad to a multiple of both supported CTA sizes."""
    if gain == 2:
        yield np.arange(len(x)), x
        return
    compact = (np.abs(x).max(axis=1) <= 384) & (
        (np.bitwise_or.reduce(x, axis=1) & 3) == 0
    )
    for mask, group in [(compact, 30), (~compact, 1)]:
        ids = np.flatnonzero(mask)
        if len(ids):
            pad = -len(ids) % group
            rows = (
                x
                if len(ids) == len(x) and not pad
                else x[np.pad(ids, (0, pad), mode="edge")]
            )
            yield ids, rows


class Solver:
    def __init__(self, backend="auto", threads=4):
        self.name = best_cpu() if backend == "auto" else backend
        if self.name not in ("portable", "cuda", best_cpu()):
            raise ValueError(f"unsupported CPU backend {self.name}")
        if not 1 <= threads <= 6:
            raise ValueError("use 1 to 6 CPU threads per process")
        self.threads = threads
        self.lib = build(self.name)
        if self.name == "cuda":
            self.op = self.lib.solve
            self.op.argtypes = [
                ct.c_void_p,
                ct.c_int,
                ct.c_int,
                ct.c_void_p,
                ct.c_void_p,
                ct.c_char_p,
            ]
        else:
            dot = self.name == "vnni"
            self.op = self.lib.cpu if dot else self.lib.pairs
            self.op.argtypes = [ct.c_int] * (5 if dot else 3) + [ct.c_void_p] * 6
            self.tables = list(_tables(dot))

    def fit(self, pages, gain):
        if (
            pages.ndim != 2
            or not len(pages)
            or pages.shape[1] not in range(2, PAGE + 1, 2)
            or pages.dtype.kind != "i"
            or pages.min() < -12288
            or pages.max() > 12288
            or gain not in (0, 1, 2)
        ):
            raise ValueError(
                "expected signed integer pages, peak <=12288, gain index 0..2"
            )
        digits = np.empty(pages.shape, "u1")
        decoded = np.empty(pages.shape, "i2")
        if self.name == "cuda":
            x = np.ascontiguousarray(pages, dtype="i2")
            if x.shape[1] != PAGE or len(x) > 8640:
                raise ValueError("CUDA needs up to 8640 full pages")
            for ids, rows in cuda_groups(x, gain):
                d = np.empty(rows.shape, "u1")
                y = np.empty_like(rows)
                rc = self.op(
                    rows.ctypes.data,
                    len(rows),
                    gain,
                    d.ctypes.data,
                    y.ctypes.data,
                    BOOK,
                )
                if rc:
                    raise RuntimeError(f"CUDA solver returned {rc}")
                digits[ids] = d[: len(ids)]
                decoded[ids] = y[: len(ids)]
        else:
            tab, tiles = self.tables[gain]
            dot = self.name == "vnni"
            for start in range(0, len(pages), 768):
                x = np.ascontiguousarray(pages[start : start + 768], dtype="i4")
                d = digits[start : start + len(x)]
                y = np.empty_like(x)
                sse = np.empty(len(x), "i8")
                odd = int(dot and np.any(x & 1))
                args = (
                    (odd, self.threads, *x.shape, len(tab))
                    if dot
                    else (self.threads, *x.shape)
                )
                rc = self.op(
                    *args, *(a.ctypes.data for a in (x, tab, tiles[odd], d, y, sse))
                )
                if rc or not np.array_equal(sse, ((x - y) ** 2).sum(1, dtype="i8")):
                    raise RuntimeError(
                        f"invalid {self.name} path or thread count, status {rc}"
                    )
                decoded[start : start + len(x)] = y
        return digits, decoded
