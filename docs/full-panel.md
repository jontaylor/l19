# 256-document numerical comparison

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
original to the candidate. Negative differences favour L19S. Report
the document median and count of wins, each stratum separately, and
the range of estimates after dropping one stratum at a time. Resample
whole paired documents within stratum 10,000 times with seed 1214 for
a conditional 95% interval. Treat an interval including zero or a sign
change on removing a stratum as inconclusive across strata.

Top-token agreement, top-five overlap and change in observed-token
negative log likelihood (NLL) are secondary. Group positions by prefix
length and, descriptively, by the original model's NLL for the observed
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
