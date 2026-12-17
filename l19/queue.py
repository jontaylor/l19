"""Single-host queue with one coordinator process per local or SSH worker.

Only the coordinator touches SQLite, the source snapshot and the output
directory. A POSIX byte-range lock is held for one whole fit. Process exit
releases it even after a failed connection or worker crash.
"""

import fcntl
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from .packet import SIZE, decode
from .source import EXPERTS, LAYERS, ROLES, Source, half


def shard(rank, layer):
    return f"rank-{rank}/layer-{layer:02}.bin"


def pin(source):
    names = set(source.entries.values())
    if any(Path(n).name != n for n in names):
        raise ValueError("expected shard basenames")
    # Fast snapshot identity on the coordinator. Record the actual bytes
    # used by each fit separately when it is credited.
    fingerprint = sha256(source.index)
    for name in sorted(names):
        s = (source.root / name).stat()
        fingerprint.update(
            str((name, s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)).encode()
        )
    return fingerprint.hexdigest()


def initialise(root, checkpoint, keys):
    root = Path(root)
    src = Source(Path(checkpoint).resolve())
    fingerprint = pin(src)
    keys = list(keys)
    if (
        not keys
        or len(set(keys)) != len(keys)
        or any(
            r not in (0, 1) or l not in range(LAYERS) or e not in range(EXPERTS)
            for r, l, e in keys
        )
    ):
        raise ValueError("invalid or duplicate job keys")
    for layer, expert in {(l, e) for _, l, e in keys}:
        for role in ROLES:
            for part in ("weight", "scale"):
                name = f"layers.{layer}.ffn.experts.{expert}.{role}.{part}"
                if name not in src.entries:
                    raise ValueError(
                        f"requested expert absent from checkpoint index, missing {name}"
                    )
    root.mkdir(mode=0o700, parents=True)
    for r in {r for r, l, e in keys}:
        (root / f"rank-{r}").mkdir()
    db = sqlite3.connect(root / "jobs.sqlite")
    try:
        with db:
            db.execute(
                "CREATE TABLE config (source TEXT, fingerprint TEXT, paused INTEGER)"
            )
            db.execute(
                "INSERT INTO config VALUES (?,?,0)", (str(src.root), fingerprint)
            )
            db.execute("""CREATE TABLE jobs (
                rank INTEGER, layer INTEGER, expert INTEGER, input_sha TEXT,
                packet_sha TEXT, coeff_sha TEXT, backend TEXT, seconds REAL,
                PRIMARY KEY(rank,layer,expert))""")
            db.executemany("INSERT INTO jobs (rank,layer,expert) VALUES (?,?,?)", keys)
            db.execute(
                "CREATE INDEX waiting ON jobs(packet_sha) WHERE packet_sha IS NULL"
            )
    finally:
        db.close()


def _sync_dir(p):
    fd = os.open(p, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Queue:
    def __init__(self, root):
        self.root = Path(root)
        self.db = sqlite3.connect(
            (self.root / "jobs.sqlite").absolute().as_uri() + "?mode=rw",
            uri=True,
            timeout=30,
        )
        self.db.execute("PRAGMA synchronous=FULL")
        self.path, self.fingerprint, _ = self.db.execute(
            "SELECT * FROM config"
        ).fetchone()

    def close(self):
        self.db.close()

    def paused(self):
        return bool(self.db.execute("SELECT paused FROM config").fetchone()[0])

    def pause(self, state):
        with self.db:
            self.db.execute("UPDATE config SET paused=?", (int(state),))

    def status(self):
        total, done = self.db.execute(
            "SELECT count(*),count(packet_sha) FROM jobs"
        ).fetchone()
        backends = dict(
            self.db.execute(
                "SELECT backend,count(*) FROM jobs WHERE packet_sha IS NOT NULL GROUP BY backend"
            )
        )
        return {
            "total": total,
            "completed": done,
            "paused": self.paused(),
            "by_backend": backends,
        }

    @contextmanager
    def claim(self):
        # Never keep a database transaction open during a solve.
        with (self.root / "locks").open("a+b") as locks:
            after = 0
            while not self.paused():
                keys = self.db.execute(
                    "SELECT rowid FROM jobs WHERE packet_sha IS NULL AND rowid>? ORDER BY rowid LIMIT 64",
                    (after,),
                ).fetchall()
                if not keys:
                    break
                for (key,) in keys:
                    after = key
                    try:
                        fcntl.lockf(locks, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, key)
                    except BlockingIOError:
                        continue
                    job = self.db.execute(
                        "SELECT rank,layer,expert FROM jobs WHERE rowid=? AND packet_sha IS NULL",
                        (key,),
                    ).fetchone()
                    if job is not None:
                        yield None if self.paused() else job
                        return
                    fcntl.lockf(locks, fcntl.LOCK_UN, 1, key)
            yield None

    def publish(self, job, x, packet, backend, elapsed):
        r, l, e = job
        y = decode(packet)
        digest = sha256(packet).hexdigest()
        path = self.root / shard(r, l)
        offset = e * SIZE
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if os.pwrite(fd, packet, offset) != SIZE:
                raise OSError("short packet write")
            os.fsync(fd)
        finally:
            os.close(fd)
        _sync_dir(path.parent)
        with self.db:
            updates = self.db.execute(
                """UPDATE jobs SET input_sha=?,packet_sha=?,coeff_sha=?,backend=?,seconds=?
                WHERE rank=? AND layer=? AND expert=? AND packet_sha IS NULL""",
                (
                    sha256(x).hexdigest(),
                    digest,
                    sha256(y).hexdigest(),
                    backend,
                    elapsed,
                    r,
                    l,
                    e,
                ),
            )
            if updates.rowcount != 1:
                raise RuntimeError("unexpected duplicate credit")

    def run(self, solve, limit=None, log=print):
        src = Source(self.path)
        if pin(src) != self.fingerprint:
            raise ValueError("source snapshot changed since initialisation")
        count = 0
        while limit is None or count < limit:
            with self.claim() as job:
                if job is None:
                    break
                r, l, e = job
                start = time.monotonic()
                x = half(src.expert(l, e), r)
                packet, backend = solve(x)
                elapsed = time.monotonic() - start
                self.publish(job, x, packet, backend, elapsed)
                count += 1
                log(f"rank={r} layer={l} expert={e} {backend} {elapsed:.2f}s")
        return count

    def verify(self):
        """Publish a portable record index only when every requested key is present."""
        status = self.status()
        if status["completed"] != status["total"]:
            raise ValueError("incomplete queue")
        records = []
        manifest = self.root / "manifest.json"
        for r, l, e, x, p, y in self.db.execute(
            "SELECT rank,layer,expert,input_sha,packet_sha,coeff_sha FROM jobs ORDER BY rank,layer,expert"
        ):
            with (self.root / shard(r, l)).open("rb") as f:
                f.seek(e * SIZE)
                packet = f.read(SIZE)
            if len(packet) != SIZE or sha256(packet).hexdigest() != p:
                manifest.unlink(missing_ok=True)
                raise ValueError(f"bad packet at rank {r}, layer {l}, expert {e}")
            records.append([r, l, e, x, p, y])
        doc = {
            "format": "l19s-routed-v1",
            "packet_bytes": SIZE,
            "full": len(records) == 2 * LAYERS * EXPERTS,
            "fields": [
                "rank",
                "layer",
                "expert",
                "input_i16_sha256",
                "packet_sha256",
                "coeff_i16_sha256",
            ],
            "records": records,
        }
        tmp = self.root / f".manifest-{os.getpid()}"
        with tmp.open("w") as f:
            json.dump(doc, f, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(manifest)
        _sync_dir(self.root)
        return len(records)
