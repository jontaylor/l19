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

Use one unchanged base checkpoint and replace only the routed experts
for each arm. The reference arm uses original MXFP4, and the other arms
use decoded L19S and PixelML tensors. This controls for non-expert tensors
and differences in published model packaging.

1. Freeze a fresh set of short text, code, tool turns and long continuations.
   Save exact input token IDs, scoring spans and template revision. Exclude
   development prompts from the confirmation set.
2. With shared routing and hidden states, measure error in selected experts
   on real inputs. Then let each arm route normally and measure per-token
   changes in reference log likelihood, top-token agreement and divergence.
   Keep prompts paired and report the distribution across prompts.
3. Run matched end-to-end tasks with independent success checks, fixed
   budgets, shared sampling settings and paired seeds. Report failures,
   elapsed time and cost per successful task, including tool calls and
   retries. Use both single-user and concurrent traffic.
4. Measure serving speed separately with native readers. Record warm and
   cold prefill, committed generation rate, memory, SSD reads and queueing.
   Reader or hardware differences can change the outcome independently
   of weight error.

None of these model-level claims follows from the current numerical panel.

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
