# 256-document numerical comparison

**L19S preserved the original model's next-token distribution more
closely on 244 of 256 documents.** Its mean KL divergence was 49.6%
lower than Mia's. L19S also had the lower mean in all 16 categories.
These are numerical fidelity results for the two complete packages on
fixed public text. They do not establish which produces better answers.

We evaluated 1,048,576 input tokens per model on 17 December 2026.
At 65,536 matched positions we compared all 129,280 possible next tokens.
See the [document scores and paired analysis](../benchmarks/full-numerical.json).

| Measure against the original | L19S | Mia EXL3 v3 2.9 bpw |
| --- | ---: | ---: |
| Mean KL, nats ↓ | 0.016021 | 0.031816 |
| Same top token ↑ | 96.03% | 94.51% |
| Top-five overlap ↑ | 90.19% | 87.31% |
| Change in observed-token NLL, nats | +0.002938 | +0.012063 |
| Documents with lower mean KL | 244 | 12 |

The paired mean difference (L19S minus Mia) was **−0.015795 nats**.
The conditional 95% interval was **−0.016875 to −0.014791** and the
median document difference was −0.015432. Omitting any one category
gave means between −0.016668 and −0.014623. The original's observed-token
NLL was 0.997971 nats. Top-token agreement counts matches to the
original's first choice, regardless of which token the author wrote.

### Where the difference varies

The [pilot](fidelity.md) favoured Mia on the mean of four Python files.
On 16 different CPython files, L19S had the lower mean and was closer
on 12. Mia's 12 individual wins were split across CPython, technical
documentation, OpenCV, Go and numerical Python.

| Category | L19S mean KL | Mia mean KL | L19S wins out of 16 |
| --- | ---: | ---: | ---: |
| CPython | 0.004831 | 0.007529 | 12 |
| Numerical Python | 0.005086 | 0.009244 | 15 |
| Go | 0.005219 | 0.008070 | 15 |
| OpenCV C++ | 0.009676 | 0.019396 | 14 |
| Lean | 0.008155 | 0.018420 | 16 |
| Technical documentation | 0.006545 | 0.013277 | 12 |
| JSON | 0.008279 | 0.015440 | 16 |
| Internet standards | 0.019793 | 0.041964 | 16 |
| English literature | 0.023487 | 0.043996 | 16 |
| History | 0.026028 | 0.047160 | 16 |
| Science | 0.022785 | 0.043194 | 16 |
| Social sciences | 0.022661 | 0.044975 | 16 |
| Arts | 0.021607 | 0.042169 | 16 |
| French | 0.022861 | 0.047369 | 16 |
| German | 0.021831 | 0.045988 | 16 |
| Spanish | 0.027492 | 0.060860 | 16 |

The direction also held across prefix lengths and across the original
model's surprise at the observed token. Each breakdown below partitions
the same 65,536 positions. In particular, 39,931 targets had probability
above 90.48% under the original. The difference persisted when the
observed token was much less predictable.

| Position group | Positions | L19S mean KL | Mia mean KL |
| --- | ---: | ---: | ---: |
| Prefix 1–512 tokens | 8,192 | 0.021571 | 0.040249 |
| Prefix 513–2,048 | 24,576 | 0.015997 | 0.031756 |
| Prefix 2,049–4,096 | 32,768 | 0.014651 | 0.029752 |
| Original NLL below 0.1 nats | 39,931 | 0.001754 | 0.004351 |
| 0.1 to below 1 | 9,405 | 0.033327 | 0.066492 |
| 1 to below 3 | 8,094 | 0.042695 | 0.081492 |
| 3 or more | 8,106 | 0.039590 | 0.077276 |

## Question and scope

Which checkpoint better preserves the original next-token distribution
on fixed public text? The reference is DeepSeek V4.1 Flash 1214 as
released. The candidates are L19S and Mia EXL3 v3 2.9 bpw.
[Checkpoint IDs](../benchmarks/corpus.py) and the [token plan
digest](../benchmarks/plans.json) identify the inputs. The earlier
[24-document comparison](fidelity.md) informed the design. Those
documents are excluded from the estimates here.

The primary measure is the mean paired difference in full-vocabulary
KL divergence in nats, L19S minus Mia. Each KL is directed from the
original to the candidate. Negative differences favour L19S.
The [analysis plan](https://github.com/jontaylor/l19/blob/89b476c8482e2fe88df24a74cb7f5b7c7b4b4966/docs/full-panel.md)
specified 10,000 bootstrap draws of whole paired documents within
each stratum with seed 1214. The interval conditions on these strata
and gives them equal weight. An interval including zero or a sign
change on removing a stratum would have been inconclusive.

Top-token agreement, top-five overlap and change in observed-token
negative log likelihood (NLL) are secondary. We grouped positions by
prefix length and by the original model's NLL for the observed
token. The latter distinguishes very predictable text from positions
where the observed token was less expected.

## Inputs and selection

The [manifest](../benchmarks/full-sources.json) gives the actual 256
public URLs and SHA-256 digests in evaluation order. There are 16 files
in each of 16 strata.

* Project Gutenberg supplies English literature, history, science,
  social sciences and arts plus French, German and Spanish books.
  We used catalogue entries issued from 2019 onwards, ordered by a
  hash of the book number, with distinct first author strings.
  Catalogue issue dates can be much later than original publication.
* The other eight strata cover CPython, numerical Python libraries, Go,
  OpenCV C++, Lean, technical documentation, JSON and Internet standards.
  We used the first eligible files from curated candidate lists.

We excluded unavailable, short, overlapping or highly repetitive inputs
before measuring the models. Files from a shared project can be correlated.
The texts may be familiar to the models. Other authors' training and
calibration corpora are unknown. Differences include the non-expert
weights, bit allocation, arithmetic and runtime implementations.
These observations cannot predict agent success, isolate calibration
effects or reproduce a benchmark on private conversations.

## How the run was executed

The offline DGPP reader split each model across two GB10s. Both machines
read the weights from their own SSDs. Each document had its own state.
Batching let the reader share expert reads across documents. Four CPU
threads per machine reduced scores in the background while the next
batch ran. We kept the original's 64,640 logits per rank per position
on each SSD (15.78 GiB per machine). Both candidates used those same
reference files. The `repeat` key in the shared model registry refers
to the earlier pilot. The full run evaluated the original once.

For each available batch size, we compared the logit hashes on exposed
control documents against the earlier serial run on both ranks.
Among matching widths we used the lowest observed time per document
on the slower rank. These short trials ran in increasing order, so
cache warming can affect them. They establish agreement on the
controls only.

The original used a 70 GiB expert cache per machine and passed at
widths 1, 2, 4 and 8. L19S passed at width 1. Its offline reader
rejected the 8,192 rows needed for width 2 before any new documents
were scored. We restarted that reader at width 1, retaining all
original scores. Mia passed at widths 1 and 2.

| Offline reader | Concurrent documents | Initialisation | Scoring time | Input tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Original | 8 | 9.4 s | 27m 56s | 625.5 |
| L19S | 1 | 17.9 s | 20m 40s | 845.5 |
| Mia | 2 | 167.8 s | 19m 24s | 900.9 |

Scoring runs from the first fresh batch through the final write on the
slower rank. It excludes initialisation, width selection and recovery.
These rates describe the offline readers at different batch sizes.
They cannot be used to rank interactive generation speeds.

We checked each candidate against the same reference shard digests.
For each candidate we also saved six complete pairs of distributions
from the first and last documents. A separate scalar calculation
reproduced their top-five IDs and agreed on KL and NLL to within
2 × 10⁻¹⁰ nats. The [report test](../tests/test_full.py) recomputes
the paired results from the 256 document means.

## Reproduction

Supply the pinned original tokenizer. Source text stays with its
publisher under the applicable terms. A matching cached copy in
`ROOT/text/<name>` avoids a download. Changed source bytes fail the
digest check.

```sh
python -m pip install -e '.[fidelity,test]'
python -m benchmarks.corpus ROOT /path/to/tokenizer.json full
python -m pytest -q tests/test_full.py
```

The full comparison is opt-in. The previous `all` option continues to
prepare the original five suites. We normalise newlines, remove
Gutenberg wrappers, encode up to the first 100,000 characters without
automatic special tokens, and skip 4,096 book tokens, 1,024 RFC tokens or
256 other tokens. We prepend BOS once. Each document has 4,096 model
inputs plus one extra target. The position generator selects one
prefix length in each successive 16-token interval. This yields
1,048,576 input tokens and 65,536 scored positions per checkpoint.

Each independent sequence starts at position zero. Feed `ids[:-1]`.
At prefix length `p`, compare all 129,280 logits of row `p-1` before
sampling. Score the observed token `ids[p]`. No chat rendering, tool
calls, sampled continuations or temperature adjustments are involved.

A two-rank capture can retain one local float32 reference shard per
rank. Compute log normalisers over both halves of the vocabulary,
combining shifted sums using their respective maxima. Compute
`KL(P||Q) = E_P[logit_P - logit_Q] + log Z_Q - log Z_P`. Order token
IDs by descending logit and then ascending ID for ties. Keep the
ordered global top five from each distribution. An independently
computed KL within each rank would lose changes in relative mass.

For each candidate, supply `CAPTURE/<arm>/rows.jsonl` in plan order.
Each line contains `arm` (l19 or mia), `doc` (name), `index` and `row`
(zero-based document and position ordinals), `position` (prefix length),
`target`, `kl`, `ref_nll`, `nll`, `ref_top5`, `cand_top5`, `top1`
(agreement flag) and `top5` (intersection count from zero to five).
The [scorer](../benchmarks/full.py) checks the pairing and agreement
statistics. Independent capture and provenance checks belong to the
runner. The DGPP executable and weights are external to this repository.

```sh
python -m benchmarks.full ROOT/full CAPTURE > full-result.json
```
