"""Build and inspect L19S routed expert packs on a local coordinator."""

import argparse
import json
import sys
from contextlib import closing
from itertools import product
from pathlib import Path

import numpy as np

from . import remote
from .encode import encode
from .fixture import selftest
from .packet import SIZE, decode
from .queue import Queue, initialise
from .solver import BACKENDS, Solver
from .source import EXPERTS, LAYERS, ROLES


def _args():
    parser = argparse.ArgumentParser(prog="l19", description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    init = cmds.add_parser("init", help="create a new queue on local disk")
    init.add_argument("checkpoint", type=Path)
    init.add_argument("queue", type=Path)
    mode = init.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="all 30,720 halves")
    mode.add_argument(
        "--expert",
        type=int,
        nargs=2,
        metavar=("LAYER", "EXPERT"),
        action="append",
        help="repeat for multiple experts",
    )
    init.add_argument("--rank", choices=(0, 1), type=int, help="default is both")
    for action, help_ in [
        ("work", "pull jobs until drained or paused"),
        ("dispatch", "coordinator side of SSH transport"),
        ("selftest", "check a backend on a generated half"),
    ]:
        sub = cmds.add_parser(action, help=help_)
        if action != "selftest":
            sub.add_argument("queue", type=Path)
            sub.add_argument("--limit", type=int, help="return after this many packets")
        if action != "dispatch":
            sub.add_argument(
                "--backend",
                choices=BACKENDS,
                default="auto",
                help="auto selects a CPU backend",
            )
            sub.add_argument("--threads", type=int, choices=range(1, 7), default=4)
        if action == "work":
            sub.add_argument(
                "--coordinator", metavar="HOST", help="SSH destination running l19"
            )
    for action, help_ in [
        ("status", "show credited work"),
        ("pause", "stop issuing work"),
        ("resume", "allow fresh claims"),
        ("verify", "check all saved records and publish manifest.json"),
    ]:
        cmds.add_parser(action, help=help_).add_argument("queue", type=Path)
    read = cmds.add_parser(
        "decode", help="decode one rank from a layer shard to a new NPZ"
    )
    read.add_argument("shard", type=Path)
    read.add_argument("expert", type=int)
    read.add_argument("output", type=Path)
    args = parser.parse_args()
    if getattr(args, "limit", None) is not None and args.limit <= 0:
        parser.error("limit must be positive")
    return args


def main():
    a = _args()
    if a.action == "init":
        experts = product(range(LAYERS), range(EXPERTS)) if a.all else a.expert
        ranks = (0, 1) if a.rank is None else [a.rank]
        initialise(
            a.queue, a.checkpoint, ((r, l, e) for l, e in experts for r in ranks)
        )
    elif a.action == "decode":
        if a.expert not in range(EXPERTS):
            raise ValueError("expert out of range")
        with a.shard.open("rb") as f:
            f.seek(a.expert * SIZE)
            pages = decode(f.read(SIZE))
        arrays = {
            role: v.reshape((5120, 1152) if role == "w2" else (1152, 5120))
            / np.float32(2048)
            for role, v in zip(ROLES, np.split(pages, 3))
        }
        with a.output.open("xb") as f:
            np.savez(f, **arrays)
        return
    elif a.action == "dispatch":
        return remote.dispatch(a.queue, a.limit, sys.stdin.buffer, sys.stdout.buffer)
    elif a.action in ("work", "selftest"):
        solver = Solver(a.backend, a.threads)
        if a.action == "selftest":
            print(solver.name, selftest(solver))
            return

        def solve(x):
            return encode(x, solver), solver.name

        if a.coordinator:
            return remote.connect(a.coordinator, a.queue, a.limit, solve)
        with closing(Queue(a.queue)) as q:
            q.run(solve, a.limit, log=lambda line: print(line, flush=True))
    with closing(Queue(a.queue)) as q:
        if a.action in ("pause", "resume"):
            q.pause(a.action == "pause")
        elif a.action == "verify":
            q.verify()
        print(json.dumps(q.status()))
