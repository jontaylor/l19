"""One binary stream over normal SSH. Both endpoints must run the same version."""

import shlex
import subprocess
import sys
from contextlib import closing
from hashlib import sha256

import numpy as np

from .packet import PAGE, PAGES, SIZE
from .queue import Queue


def _read(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise EOFError("short worker message")
    return data


def _send(stream, payload):
    stream.write(sha256(payload).digest())
    stream.write(payload)
    stream.flush()


def _receive(stream, n):
    digest = _read(stream, 32)
    data = _read(stream, n)
    if sha256(data).digest() != digest:
        raise ValueError("worker payload mismatch")
    return data


def dispatch(root, limit, reader, writer):
    def solve(x):
        writer.write(b"J")
        _send(writer, memoryview(x).cast("B"))
        name = _read(reader, 8).rstrip(b" ").decode("ascii")
        if name not in ("vnni", "neon", "portable", "cuda"):
            raise ValueError("bad worker name")
        return _receive(reader, SIZE), name

    if _read(reader, 5) != b"L19S1":
        raise ValueError("protocol mismatch")
    with closing(Queue(root)) as queue:
        queue.run(
            solve, limit, log=lambda line: print(line, file=sys.stderr, flush=True)
        )
    writer.write(b"E")
    writer.flush()


def worker(solve, reader, writer):
    writer.write(b"L19S1")
    writer.flush()
    while True:
        kind = _read(reader, 1)
        if kind == b"E":
            return
        if kind != b"J":
            raise ValueError("expected a job")
        x = np.frombuffer(_receive(reader, PAGES * PAGE * 2), "<i2").reshape(
            PAGES, PAGE
        )
        packet, backend = solve(x)
        writer.write(backend.encode("ascii").ljust(8))
        _send(writer, packet)


def connect(host, root, limit, solve):
    command = ["l19", "dispatch", str(root)]
    if limit is not None:
        command.extend(["--limit", str(limit)])
    with subprocess.Popen(
        ["ssh", "-T", "--", host, shlex.join(command)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        worker(solve, proc.stdout, proc.stdin)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("coordinator disconnected")
