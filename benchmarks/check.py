"""Check one or more regenerated pairs against the saved conversion."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from .compare import PANEL, read_packet
from .sample import PINS


def verify(root, panel):
    pins = json.loads(PINS.read_bytes())["packets"]
    for l, e in panel:
        for r in (0, 1):
            data = read_packet(root, r, l, e)
            expected = pins[f"{r}-{l}-{e}"]
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"packet mismatch, rank {r} layer {l} expert {e}")
    print(f"{2 * len(panel)} packets matched the original conversion")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--first", action="store_true", help="only check layer 0 expert 122")
    args = p.parse_args()
    verify(args.directory, PANEL[:1] if args.first else PANEL)
