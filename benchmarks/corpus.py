"""Freeze public documents and the exact teacher-forced prediction positions."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

TOKENIZER = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
VOCAB = 129280
BASE = "1589ebaad349c28fa53ee02584ff0b48c1728522"
MODELS = {
    "original": BASE,
    "repeat": BASE,
    "l19": "2fa3b882aa8a8e09b73b4b134d1cf183ba026dfac85cc0777d877497033848ad",
    "mia": "deadcf390b3057d7d4b359ba26dc42fb9a071635",
}
SOURCES = Path(__file__).with_name("sources.json")
PINS = json.loads(SOURCES.with_name("plans.json").read_text())
LENGTHS = {"smoke": 128, "panel": 4096, "16k": 16384, "64k": 65536, "256k": 262144}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def inputs(suite):
    if suite == "full":
        yield from json.loads(SOURCES.with_name("full-sources.json").read_text())
        return
    for doc in json.loads(SOURCES.read_text()):
        category = {"development": "smoke", "long": "long"}.get(doc["domain"], "panel")
        if category == (suite if suite in ("smoke", "panel") else "long"):
            yield doc


def positions(name, suite):
    if suite == "smoke":
        return [1, 2, 4, 8, 16, 32, 64, 128]
    if suite == "full":
        return [
            16 * i + 1 + int(sha(f"l19-1214-full-1/{name}/{i}".encode()), 16) % 16
            for i in range(256)
        ]
    # Nested positions. Each successive long run rechecks the shared prefix.
    result = []
    start = 0
    for end in [4096, 16384, 65536, 262144]:
        step = (end - start) // 32
        for i in range(start, end, step):
            salt = f"l19-text-v1/{name}/{i}".encode()
            result.append(i + 1 + int(sha(salt), 16) % step)
        if end == LENGTHS[suite]:
            break
        start = end
    return result


def prepare(root, tok, suite):
    from tokenizers import Tokenizer

    if sha(tok.read_bytes()) != TOKENIZER:
        raise ValueError("Unexpected 1214 tokenizer")
    tokenizer = Tokenizer.from_file(str(tok))
    if (
        tokenizer.get_vocab_size() != VOCAB
        or tokenizer.token_to_id("<｜begin▁of▁sentence｜>") != 0
    ):
        raise ValueError("Tokenizer vocabulary or BOS changed")
    text_dir = root / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    out = root / suite
    out.mkdir(exist_ok=True)
    docs = []
    length = 4096 if suite == "full" else LENGTHS[suite]
    for spec in inputs(suite):
        name = spec["name"]
        src = text_dir / name
        if not src.exists():
            with urlopen(spec["url"], timeout=45) as response:
                data = response.read()
            if sha(data) != spec["sha256"]:
                raise ValueError(f"Upstream content changed for {name}")
            src.write_bytes(data)
        data = src.read_bytes()
        if sha(data) != spec["sha256"]:
            raise ValueError(f"Wrong source for {name}")
        text = data.decode("utf-8-sig").replace("\r\n", "\n")
        if spec["kind"] == "book":
            header = re.search(
                r"(?m)^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG .*?\*\*\*", text
            )
            if not header:
                raise ValueError(f"Book boundary absent in {name}")
            text = text[header.end() :]
        # Encode once, then cut at token boundaries. Skip front matter on books.
        skip = 4096 if spec["kind"] == "book" else 0
        text = text.lstrip()
        if suite == "full":
            if spec["kind"] == "book":
                text = text.split("*** END OF")[0]
            skip = {"book": 4096, "rfc": 1024}.get(spec["kind"], 256)
            text = text[:100000]
        body = tokenizer.encode(text, add_special_tokens=False).ids
        ids = [0] + body[skip : skip + length]
        if len(ids) != length + 1:
            raise ValueError(f"{name} has only {len(body) - skip} usable tokens")
        doc = {**spec, "ids": ids, "positions": positions(name, suite)}
        docs.append(doc)
    plan = {
        "version": 1,
        "suite": suite,
        "vocab": VOCAB,
        "tokenizer": TOKENIZER,
        "models": MODELS,
        "docs": docs,
    }
    encoded = canonical(plan)
    dest = out / "plan.json"
    if dest.exists() and dest.read_bytes() != encoded:
        raise ValueError("Use a clean directory for a different plan")
    if sha(encoded) != PINS[suite]:
        raise ValueError("Unrecognised token plan")
    for doc in docs:
        name, ids = doc["name"], doc["ids"]
        (out / f"{name}.ids").write_text(" ".join(map(str, ids[:-1])) + "\n")
        (out / f"{name}.positions").write_text(
            " ".join(map(str, doc["positions"])) + "\n"
        )
    dest.write_bytes(encoded)
    print(
        suite,
        len(docs),
        sum(len(d["positions"]) for d in docs),
        sha(encoded),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument(
        "suite",
        choices=[*LENGTHS, "all", "full"],
        help="full is a separate, opt-in comparison",
    )
    args = p.parse_args()
    for s in LENGTHS if args.suite == "all" else [args.suite]:
        prepare(args.root, args.tokenizer, s)
