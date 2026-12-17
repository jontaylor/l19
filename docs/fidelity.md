# How much does quantisation change the next token?

See the [256-document follow-up](full-panel.md) for the main result.
The 24 documents below informed its design and are excluded from its
estimates.

Measure the distance from the released DeepSeek V4.1 Flash 1214 checkpoint
on identical public text. Each model reads the same token IDs, with its own
routing and hidden states. Compare the complete distributions before
sampling. There is no chat template, generated continuation, tool use, judge,
agent trace or answer grading. The text and outputs serve measurement only.

## Results on 24 documents, 17 December 2026

L19S was closer to the original on 21 of 24 documents by mean
full-vocabulary KL divergence. The mean was **60.9% lower** than Mia
EXL3 v3 across this panel. The Python subset went the other way, with
two of its four files favouring each quant.

| Compared with original | Mean KL, nats | Same top token | Top-five overlap | Change in sampled NLL, nats |
| --- | ---: | ---: | ---: | ---: |
| Independent original repeat | 0 | 768/768 | 3,840/3,840 | 0 |
| L19S | 0.012986 | 759/768 | 3,443/3,840 | +0.000724 |
| Mia EXL3 v3 | 0.033202 | 750/768 | 3,299/3,840 | +0.019267 |

Each document contributed 32 positions from a 4,096-token input.
The mean paired KL difference (L19S minus Mia) was −0.020216 nats.
The 95% bootstrap interval conditional on these six domains was
[−0.028375, −0.012255]. Omitting any one domain left the mean
difference negative, ranging from −0.024465 to −0.013939 nats.

| Domain | L19S KL | Mia KL | Documents with lower L19S KL |
| --- | ---: | ---: | ---: |
| Fiction | 0.012033 | 0.027264 | 3/4 |
| Science | 0.011832 | 0.063433 | 4/4 |
| Multilingual prose | 0.037118 | 0.076569 | 4/4 |
| Python | 0.009448 | 0.008419 | 2/4 |
| Lean mathematics | 0.006380 | 0.013769 | 4/4 |
| Structured JSON | 0.001107 | 0.009758 | 4/4 |

The original assigned high probability to many observed next tokens.
Its sampled NLL averaged 0.271 nats and only 0.025 on Python.
The corpus may include familiar material. Top-token agreement has little
room to distinguish the models here. This result describes distribution
drift on these texts. It cannot establish superiority on unfamiliar
problems, isolate the effect of calibration or predict agent performance.
Mia also changes non-expert weights. The longer suites remain unmeasured.

The two-rank offline reader closed each sequence before the next.
It repeated the short input below before and after the first panel
document. Each rank reproduced the earlier reference slice for its
model exactly. Mia used local packed Engram tables and kept each of
the 40 layers resident after one load per rank. The original repeat
in fresh processes matched every saved float byte for byte. A separate
scalar calculation for one position per document per comparison agreed
with the scorer within 1.4 × 10⁻¹⁵. See the [per-position measurements,
paired intervals and digests](../benchmarks/panel-numerical.json).

## First check on the two Sparks, 17 December 2026

One 128-token excerpt of RFC 8259, including BOS, with eight sampled
prefixes. See [measurements and digests](../benchmarks/smoke.json).

| Compared with original | Mean KL, nats | Same top token | Top-five overlap | Change in sampled NLL, nats |
| --- | ---: | ---: | ---: | ---: |
| Fresh process, original | 0 | 8/8 | 40/40 | 0 |
| L19S | 0.00115121 | 8/8 | 36/40 | +0.00018694 |
| Mia EXL3 v3, first forward only | 0.00231945 | 8/8 | 33/40 | +0.01360234 |

Both original runs produced identical bytes. For those runs and L19S,
a separate session prefill reproduced every logit of the final row
exactly. L19S used its own reader in all 40 layers.

Mia's native DGPP reader handled both 40-word and 48-word expert tiles.
We stopped after both ranks wrote all eight rows to avoid another full
read of the weights. The separately saved final row came from that same
forward. Mia's independent session check and repeat remain unmeasured.
Reassembling the two vocabulary slices produced identical bytes to the
first assembly. A scalar calculation with full sorting reproduced all
five per-position measurements within 5e-16.

The smoke test checks the capture path. The two-token prefix alone
accounts for 85.4% of the sum of the eight signed KL differences.
These positions include BOS and predictable header text. They give no
reliable estimate of average model quality. The comparison includes
differences in runtime arithmetic between the original MXFP4 and L19S
paths. A whole-package Mia comparison also changes non-expert matrices.

## Fixed inputs

The [source list](../benchmarks/sources.json) records each URL and byte
digest. This panel is independent of the unavailable conversations from
Mia's evaluation. Prior pretraining or calibration exposure is unknown.
Publicly available sources retain their original terms.

| Suite | Documents | Input tokens each | Positions per document |
| --- | ---: | ---: | ---: |
| smoke | 1 RFC | 128 | 8 |
| panel | 24 | 4,096 | 32 |
| 16k | 3 books | 16,384 | 64 |
| 64k | Same 3 | 65,536 | 96 |
| 256k | Same 3 | 262,144 | 128 |

The panel contains four documents each of fiction, science, multilingual
prose, Python, Lean mathematics and structured JSON. Python and Lean
modules share upstream projects. The three long books and the RFC
are disjoint from the panel. Count each book once across lengths.

Install the optional tokenizer from the repository root. Supply the
original tokenizer from the [pinned checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522).
Only source preparation can fetch public text. A local cache works offline.

```sh
python -m pip install -e '.[fidelity,test]'
python -m benchmarks.corpus .cache/fidelity /path/to/tokenizer.json all
python -m pytest -q tests/test_fidelity.py
```

[Preparation](../benchmarks/corpus.py) checks the source, tokenizer and
[plan hashes](../benchmarks/plans.json). It strips Gutenberg headers,
normalises CRLF and trims leading whitespace, encodes each document once,
skips 4,096 front-matter tokens on books and prepends BOS 0 exactly once.
A change upstream stops the reproduction. Recover the pinned bytes or
explicitly version a new panel before inspecting results.

For each prefix length `p`, row `p - 1` predicts `ids[p]`. The input
file contains `ids[:-1]`. The plan retains one extra token to score the
final position. Each 128-token interval in the panel contributes one
deterministically selected position. Longer suites retain earlier
positions and add 32 samples per successive interval of 4K–16K, 16K–64K,
and 64K–256K. Treat each position band separately. The aggregate over
these samples overweights early context.

## Offline capture

Use an isolated causal forward. Supply the space-separated `.ids` without
retokenising and the `.positions` in the same directory. Reset model state
between documents. Disable drafting, generation and logit transformations.
Save selected rows as raw little-endian float32, with all 129,280 columns
in token ID order. An HTTP top-k response discards probability mass.
Use a fresh original process to measure repeat variability.

For a complete smoke run, the DGPP test executable calls `model.forward(ids,false)`,
closes the sequence, then uses `session_prefill` on the same IDs.
Rank 0 supplies columns 0 through 64,639 and rank 1 supplies the remainder.
Each rank writes its selected rows, a separate final row and stdout with
the actual IDs, positions, two `slice BEGIN WIDTH FLOAT_COUNT` lines and
`DONE`. Pass the two rank outputs and a receipt containing the actual
`arm`, `checkpoint`, `runtime`, `settings` and unique `run_id` to the importer.
The external DGPP executable and weights are separate from this repository.
The importer requires both passes. For the partial Mia record we used
the two completed first-pass slices directly. The receipt records the
missing checks. Never substitute a copy of the first pass for the second.

```sh
python -m benchmarks.import_tp .cache/fidelity/smoke receipt.json \
  --rank0 0.output 0.rows 0.last --rank1 1.output 1.rows 1.last
# Repeat the import with each capture's own receipt and files.
python -m benchmarks.fidelity .cache/fidelity/smoke l19 repeat > .cache/smoke.json
```

For larger panels, a reader can write the same normalised format directly.
Under the suite directory use `original/`, `repeat/`, `l19/` and `mia/`.
Each directory contains the observed `NAME.ids`, `NAME.positions`,
`NAME.f32` and one `run.json`. Use [the pinned identities](../benchmarks/corpus.py)
and record runtime and settings digests from the actual execution. Include
`plan` (SHA-256 of plan.json), `logits` set to `raw-f32-le`, `vocab` 129280,
`vocab_begin` 0, `teacher_forced` true and a `sha256` map from document
name to the digest of its logits. Receipts detect mismatches after
capture. They cannot prove a reader used the claimed weights. Check the
selected backend and rank coverage at the writer.

```sh
python -m benchmarks.fidelity .cache/fidelity/panel repeat l19 mia > .cache/panel.json
```

## Reading the result

The primary contrast is the equal-document mean of
`KL(original || L19S) − KL(original || Mia)` in nats. Negative favours
L19S. KL uses log-softmax in float64 over every token ID. Top-five overlap
is intersection size divided by five. Ties favour lower token IDs.
Secondary measures include agreement on the top token and negative log
likelihood of the actual next token. Exponentiating mean NLL drift gives
the **sampled** perplexity ratio to the original. Closeness to the
original and prediction of the observed text can disagree.

The scorer retains per-position values. For the balanced panel it resamples
whole paired documents within each domain 10,000 times with seed 1214.
The percentile intervals describe variation conditional on these domains
and documents. They can be optimistic with shared sources. Check each
domain and each leave-one-domain-out KL difference. Report inconclusive
or domain-dependent results if the interval spans zero, the sign depends
on one domain, or reference drift is comparable to the difference.
Report missing arms and unsupported lengths explicitly. Keep the smoke
check and nested length probes out of the panel estimate.
