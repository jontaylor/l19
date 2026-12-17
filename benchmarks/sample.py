"""Fetch only pinned public panel tensors into partial checkpoints."""

import argparse
import json
import struct
import time
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

from l19.source import REVISION, ROLES

from .compare import PANEL
from .corpus import MODELS as REVISIONS

MODELS = {
    "official": ("deepseek-ai/DeepSeek-V4.1-Flash-1214", REVISION, ["scale", "weight"]),
    "mia": (
        "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw",
        REVISIONS["mia"],
        ["mul1", "suh", "svh", "trellis"],
    ),
    "pixel": (
        "PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw",
        "dd1c6a72d023d46de9d6206ba5b9d176f50b3b42",
        ["mul1", "suh", "svh", "trellis"],
    ),
}
PINS = Path(__file__).with_name("digests.json")


def get(url, start, end):
    if not 0 <= start < end <= 32_000_000_000 or end - start > 24_000_000:
        raise ValueError("unexpected range")
    req = Request(
        f"{url}?slice={start}-{end}", headers={"Range": f"bytes={start}-{end - 1}"}
    )
    for attempt in range(3):
        try:
            with urlopen(req, timeout=60) as response:
                if response.status != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {start}-{end - 1}/"):
                    raise ValueError("server refused the requested range")
                data = response.read(end - start + 1)
                if len(data) != end - start:
                    raise OSError("short range")
                return data
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def subset(url, names, expected):
    offset = 8 + int.from_bytes(get(url, 0, 8), "little")
    header = json.loads(get(url, 8, offset))
    ranges = sorted((*header[name]["data_offsets"], name) for name in names)
    records = {}
    body = bytearray()
    while ranges:
        lo, hi, _ = ranges[0]
        j = 1
        while j < len(ranges) and ranges[j][0] - hi < 100000:
            hi = ranges[j][1]
            j += 1
        block = get(url, offset + lo, offset + hi)
        for start, end, name in ranges[:j]:
            data = block[start - lo : end - lo]
            if sha256(data).hexdigest() != expected[name]:
                raise ValueError(f"wrong bytes for {name}")
            records[name] = dict(
                header[name], data_offsets=[len(body), len(body) + len(data)]
            )
            body.extend(data)
        ranges = ranges[j:]
    h = json.dumps(records, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    return struct.pack("<Q", len(h)) + h + body


def fetch(root, models=("official", "pixel")):
    pins = json.loads(PINS.read_bytes())
    for model in models:
        repo, revision, suffixes = MODELS[model]
        dest = root / model
        dest.mkdir(parents=True)
        index = {}
        for layer, expert in PANEL:
            filename = f"model-{layer + 3:05}-of-00048.safetensors"
            if model == "mia":
                filename = f"model-{layer + 1:05}-of-00041.safetensors"
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
            names = [
                f"layers.{layer}.ffn.experts.{expert}.{role}.{suffix}"
                for role in ROLES
                for suffix in suffixes
            ]
            (dest / filename).write_bytes(subset(url, names, pins[model]))
            index.update(dict.fromkeys(names, filename))
            print(model, layer, expert, flush=True)
        (dest / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": index})
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--models", nargs="+", choices=sorted(MODELS), default=["official", "pixel"]
    )
    args = p.parse_args()
    fetch(args.output, args.models)
