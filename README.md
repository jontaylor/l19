# L19

L19 is a new **3-bit quantisation method** for the routed experts in
**DeepSeek-V4.1-Flash-1214**. Build your own quant directly from
[DeepSeek's official MXFP4 weights](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522).

If you can't reproduce a community quant, it's hard to distinguish ordinary
quantisation error from deliberate changes to the weights. That's a potential
supply-chain attack vector. With L19 you can [inspect the encoder](l19/encode.py)
and [compare hashes across builds](docs/release.md#compare-two-builds).

> **Running the model requires a separate L19S-compatible runtime.** This
> repository includes the converter and a NumPy decoder for inspecting
> experts. The DGPP build used in our benchmarks is currently private.

## Advantages

### No calibration corpus required

L19 works from the weights alone. You can [quantise a single expert](#try-it)
without loading the full model, running inference or capturing activations.

In activation-based calibration, the sample text influences which errors
the quantiser prioritises. English prose can activate a different mix of
experts from Python code, so low error on prose can be misleading for a
coding workload. The exact calibration samples often go unpublished,
making that mismatch hard to spot.

### Numerical fidelity

Our **L19S** quant matched DeepSeek's original next-token probabilities
more closely than
[Mia EXL3 v3 2.9 bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635)
on **244 of 256 documents** and on average in **all 16 categories**.

Across [65,536 matched positions](docs/full-panel.md), mean KL divergence
from the official model over the full vocabulary was **49.6% lower** for
L19S (0.016021 nats) than for Mia (0.031816 nats).

![Mean KL divergence from the official model by category. L19S had lower divergence than Mia in all 16 categories.](docs/fidelity-by-category.svg)

[Category scores](docs/full-panel.md#where-the-difference-varies) ·
[Per-document results](benchmarks/full-numerical.json)

We compared complete model packages with different bit allocations,
non-expert weights and runtimes. The results can't isolate the effect
of calibration or tell us which model gives better answers.

Mia had lower mean divergence on the four Python files in our
[24-document pilot](docs/fidelity.md). In the larger run, L19S had the
lower mean on 16 new CPython files and was closer on 12 of them.

### Expert reconstruction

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

## What L19 builds

The [L19S format](docs/format.md) uses a three-bit trellis with a 19-bit
state, per-page gain and sparse corrections. The routed experts take
**3.01684 bits per weight**, including record overhead. CPU and GPU workers
can share a conversion, each producing fixed-size records.

A complete [expert pack](docs/model-card.md) contains the routed experts
only. You still need the remaining tensors, tokenizer and Engram tables.
Standard EXL3 loaders cannot read L19S records.

## Try it

Use Linux, Python 3.10 or newer, and a C++20 compiler with OpenMP for CPU
workers. CUDA workers need a compatible NVIDIA driver, nvcc and nvidia-smi.
The native solver builds on first use and is cached under
`$XDG_CACHE_HOME/l19` or `~/.cache/l19`. Reading packets needs only NumPy.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m l19.codebook
l19 selftest
```

Both checks run offline. The first regenerates the [2 KiB codebook](docs/format.md#codebook)
from published weight counts and compares every byte with the bundled copy.
The self-test encodes a synthetic expert half and checks the packet against
a known digest.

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

Start with a [verified copy of the official weights](docs/release.md#check-the-inputs)
and keep it immutable. The coordinator needs local storage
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
the checkpoint path. See [verifying and sharing an expert pack](docs/release.md).

## Development

```sh
python -m pip install '.[test]'
python -m pytest -q
```

The suite runs offline. It includes an independent recurrence, corruption
checks, a worker interruption and a framed transport test using local pipes.
Live SSH, full model inference and GPU execution are outside this test suite.

## Credits and licence

L19 builds on the hybrid trellis lookup in [QTIP](https://arxiv.org/abs/2406.11235v4)
by Albert Tseng, Qingyao Sun, David Hou and Christopher De Sa. The
[format specification](docs/format.md#codebook) explains how L19 chooses
its magnitude pairs from DeepSeek weights.

The converter is available under the [MIT licence](LICENSE). See the
[third-party notices](THIRD_PARTY_NOTICES.md) for DeepSeek and ExLlamaV3.
