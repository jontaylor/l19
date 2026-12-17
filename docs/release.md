# Private release plan

## Converter

The repository contains format code, native kernels, a fixed 2 KiB
codebook, a generated fixture, numerical measurements and digests.
The checkpoint and machine-specific services stay outside the repository.
Before a public release, choose distribution terms, document codebook
provenance and review the notices for the code and data that will ship.

For each newly built backend, run the development packet and regenerate
the first pair in the [comparison](comparison.md). Record the compiler,
hardware, peak memory, exact hashes and wall time. A development check
belongs with the build. Reconnecting the same worker needs no test job.
The packaged NEON and CUDA paths still need native checks. Exercise the
SSH command between two machines before advertising network throughput.

## Hugging Face

Start with an independently usable expert pack and a documented compatible
reader. The [draft model card](model-card.md) describes this scope.
Stage the two rank directories, a portable manifest, card, licence and
required notices in a fresh directory. Keep source paths, ledgers, locks,
service configuration and operational logs out. Recompute the staged file
digests and test loading from the staged directory on a clean machine.
The existing server backup contains additional data and private deployment
metadata. Copying it wholesale would mix the formats.

A complete model release would additionally need the matching tokenizer,
configuration, shared weights, embeddings, Engram data, attention and
draft paths. Identify what comes from the base checkpoint and which
components a user must acquire separately. Document the exact model and
reader revisions, startup command, host memory and SSD footprint.

## Model-level comparison

Follow the [frozen numerical protocol](fidelity.md). Compare the
original checkpoint, L19S and Mia on identical prefix IDs. Report the
original repeat, per-document results and incomplete arms. Establish
reader support for the actual half-integer tiles before reporting Mia.
Keep weight reconstruction, output distribution drift and runtime costs
separate. A controlled experiment replacing just the routed experts is a
different question from comparing whole checkpoint packages.

## DGPP

Keep the converter independent of the runtime. For upstream work, compare
the current upstream code with the private serving changes first. Separate
format-independent changes from support for L19S. Candidate changes include
preserving tool identity through streaming and replay, scheduling a short
request during long prefill, and loading one L19S packet through an opt-in
reader. Retain only differences still present upstream. Give each proposed
change its own small reproduction, relevant correctness checks and matched
before/after measurements. Keep model files and private configuration out
of patches.
