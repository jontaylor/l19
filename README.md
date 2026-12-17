# L19

L19 compresses the routed experts in **DeepSeek-V4.1-Flash-1214** directly
from the released MXFP4 checkpoint. It needs no calibration corpus,
activation capture or model inference. Different CPU and GPU workers can
share a conversion and return the same fixed-size records.

The format is **L19S**, a three-bit trellis with a 19-bit state, per-page
gain and sparse corrections. The routed expert payload costs **3.01684 bits
per weight**, including record overhead. It requires an L19S reader.
Standard EXL3 loaders cannot read these records. This repository builds the
expert portion of a checkpoint. The remaining tensors, tokenizer, Engram
tables and model runtime are separate.

## Numerical fidelity

In the [256-document comparison](docs/full-panel.md), L19S preserved the
original model's next-token distribution more closely than Mia EXL3 v3
2.9 bpw on **244 of 256 documents**. At 65,536 matched positions the
mean full-vocabulary KL divergence from the original was **0.016021 nats**
for L19S and **0.031816** for Mia. The direction held in all 16 category
averages. This comparison includes differences in bit allocation,
non-expert weights and runtimes. It measures numerical fidelity to the
released checkpoint. It does not establish a difference in task success.

The [earlier 24-document pilot](docs/fidelity.md) used separate inputs.
Its four Python files favoured Mia on average. The larger comparison
favoured L19S on 12 of 16 new CPython files and on their mean.

## Expert reconstruction

On a fixed sample of 30 complete matrices, L19 had lower weight reconstruction
error than the published PixelML 3 bpw checkpoint in all 30. Both were measured
against the same released weights.

| Pooled relative error | L19S | PixelML EXL3 |
| --- | ---: | ---: |
| 353,894,400 weights | 10.66% | 25.33% |
| 10 isolated experts on synthetic inputs | 17.48% | 42.86% |

L19 used 0.225% more bytes on this panel. These are numerical measurements.
Language quality, coding success and inference speed require separate tests.
See [inputs, raw results and reproduction](docs/comparison.md).

The [Mia comparison](docs/comparison.md#mia-29-bpw) uses the same ten experts.

## Try it

Use Linux, Python 3.10 or newer, and a C++20 compiler with OpenMP for CPU
workers. CUDA workers need a compatible NVIDIA driver, nvcc and nvidia-smi.
The native solver builds on first use and is cached under
`$XDG_CACHE_HOME/l19` or `~/.cache/l19`. Reading packets needs only NumPy.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
l19 selftest
```

The optional development test generates three distinct pages, repeats them
to make a full rank half and checks the exact packet against a frozen digest.
Workers start productive work immediately when they join.

To try one real expert without a full checkpoint, run these from the checkout.
The download reads about 330 MB of public data and writes two partial snapshots.
Use an empty destination. The snapshots are only for this comparison.

```sh
python -m benchmarks.sample .cache/sample
l19 init .cache/sample/official .cache/one --expert 0 122
l19 work .cache/one --threads 5
l19 verify .cache/one
python -m benchmarks.check .cache/one --first
l19 decode .cache/one/rank-0/layer-00.bin 122 .cache/one-rank.npz
```

The last command writes the three reconstructed matrices for one rank in
float32. The comparison checks both 6,672,768-byte records against the
original conversion. A five-thread Ryzen 5 7640HS worker took about 105
seconds per half in one local run. The generated self-test is much faster.

## Run a conversion

Keep the source snapshot immutable. The coordinator needs local storage
with POSIX locking and SQLite support. A complete conversion writes
204,987,432,960 bytes of packets plus a small ledger and manifest. Put the
queue on a local SSD. Remote workers need neither a shared mount nor a copy
of the checkpoint.

```sh
l19 init /data/official /data/run --all
l19 work /data/run --backend auto --threads 6
```

Run additional processes as needed. From another trusted machine with this
package installed, the following command uses your existing SSH setup. The
coordinator's non-interactive shell needs `l19` on its PATH.

```sh
l19 work /data/run --coordinator builder --backend cuda
```

Each worker pulls one rank half, fits it and returns a packet. One coordinator
process per connection owns the claim. Inputs are about 35.4 MB per job and
results about 6.7 MB. Only use machines trusted with the original weights
and the conversion. The stream checks transferred bytes and the coordinator
decodes packets before credit. Worker correctness relies on the chosen build.

| Worker flag | Path | Evidence for this package |
| --- | --- | --- |
| `auto` | Best supported CPU path | VNNI selected on the test host |
| `portable` | C++ and OpenMP | x86 differential tests against a 64-bit reference |
| `vnni` | AVX-512 VNNI | Both real rank packets for layer 0 expert 122 matched |
| `neon` | AArch64 ASIMD | Cross-compiled, native package test pending |
| `cuda` | Exact CUDA with grouped DP4A for eligible pages | Compiled for SM75, SM86 and SM121, native package test pending |

Use one process per worker. Each CPU process takes one to six threads.
Select the GPU with `CUDA_VISIBLE_DEVICES`. On systems with unified memory,
measure total throughput before adding CPU workers alongside a GPU.
The original campaign also used specialised device scheduling and pruning.
Its throughput does not predict this package's throughput.

## Pause, resume and finish

```sh
l19 status /data/run
l19 pause /data/run
l19 resume /data/run
l19 work /data/run --limit 2
```

Pause stops new claims. Workers finish their active half and exit. Resume
reopens the queue. Start workers again using the same work command, omitting
`--limit` to drain it. Workers can leave at any time. When the coordinator
process exits its lock is released. A replacement overwrites any uncredited
partial packet at the same offset. An interrupted connection can hold its
claim until SSH detects the disconnect. An individual worker can finish
while other workers still hold the last jobs.

When all requested jobs have finished, run `l19 verify /data/run`. This
reads each requested packet once, checks it against the recorded digest and
writes `manifest.json`. Partial runs use sparse layer files. Only records in
the manifest belong to the run. Keep the local ledger private. It includes
the checkpoint path. See the [record and manifest specification](docs/format.md).

## Development

```sh
python -m pip install '.[test]'
python -m pytest -q
```

The suite runs offline. It includes an independent recurrence, corruption
checks, a worker interruption and a framed transport test using local pipes.
Live SSH, full model inference and GPU execution are outside this test suite.
This is a private development release. Distribution terms and the
[checkpoint release plan](docs/release.md) are pending.
