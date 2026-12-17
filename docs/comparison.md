# L19S and PixelML on matched 1214 experts

## What the numbers mean

The reference is the released DeepSeek MXFP4 checkpoint. No pre-quantisation
training weights were available. We compare each reconstruction against
the **same** MXFP4 values, unpacked exactly. For a set of matrices the
relative error is `sqrt(sum((reconstruction - reference)^2) / sum(reference^2))`.
Lower is better. Pool the squared sums before taking a square root.

| Sample | L19S | PixelML 3 bpw | Lower L19S error |
| --- | ---: | ---: | ---: |
| Gate, w1 | 10.677% | 25.326% | 10/10 |
| Up, w3 | 10.679% | 25.334% | 10/10 |
| Down, w2 | 10.639% | 25.327% | 10/10 |
| All 353,894,400 weights | **10.665%** | **25.329%** | **30/30** |
| Expert outputs, synthetic inputs | **17.481%** | **42.858%** | **10/10** |

See [per-matrix sums and sizes](../benchmarks/panel.csv). The 30 matrices
are clustered within ten experts. They are not 30 independent model tests.

The recorded payload per expert is 13,345,536 bytes for the two L19S rank
packets, including the codebook, gains, corrections, indices and padding.
The PixelML payload is 13,315,596 bytes for the three sets of trellis,
input and output scale vectors and MUL1 markers. This gives 3.01684 and
3.01007 bits per weight respectively. L19S costs 0.225% more. The CSV
divides L19S record overhead equally across projections for accounting.
These sizes exclude outer containers, runtime caches and all other tensors.

## Mia 2.9 bpw

We reused the same exposed ten experts for
[Mia EXL3 v3](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw/tree/deadcf390b3057d7d4b359ba26dc42fb9a071635).
The reference energies and L19S sums match the PixelML run exactly.
See the [per-matrix data](../benchmarks/mia.csv).

| Sample | L19S | Mia | Lower L19S error |
| --- | ---: | ---: | ---: |
| Nine experts with 3-bit Mia trellises | 10.670% | 16.569% | 27/27 matrices |
| Layer 22, expert 320 with 2.5-bit Mia trellises | 10.618% | 23.429% | 3/3 matrices |
| All sampled weights | 10.665% | 17.380% | 30/30 matrices |
| Expert outputs, synthetic inputs | 17.481% | 27.997% | 10/10 experts |

Only one of the ten experts comes from the eight middle layers that
use 2.5 bits. The pooled number underweights those layers. The smaller
Mia expert takes 11,103,756 bytes versus 13,315,596 for its 3-bit
counterparts and 13,345,536 for L19S. Comparing these errors alone
cannot establish the better whole-model trade-off.

A 40-word tile advances by two bits, then three, repeating 128 times.
The 16-bit window at zero-based position i ends just before bit
`floor(5*(i+1)/2)` in the 640-bit ring. See the
[EXL3 format reference](https://github.com/turboderp-org/exllamav3/blob/01194eba7a506a160ec9e05c8e172f2361a0b519/tests/testlib/trellis.py).
Direct unpacking matched 491,520 sampled codebook values across all
30 matrices. This host check covers weight reconstruction. DGPP needs
its own implementation to run the [model comparison](fidelity.md).

To reproduce with the same original weights and L19S build used below,

```sh
python -m benchmarks.sample .cache/panel --models mia
OPENBLAS_NUM_THREADS=3 python -m benchmarks.compare --model mia \
  .cache/panel/official .cache/panel/mia .cache/build .cache/mia.csv
```

## Inputs

The panel predates this PixelML comparison. It reuses a sample from a
comparison with GGML codecs. Layers span 0 through 39. The expert in each
layer was selected by taking the first eight bytes of the SHA-256 of
`1214-l19-vs-ggml:{layer}` as a big-endian integer modulo 384.
[The ten keys](../benchmarks/compare.py) and [tensor and packet hashes](../benchmarks/digests.json)
are checked in. This panel is exposed and useful for regression tests.
Reserve fresh experts and prompts for future confirmation.

* [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
  supplies the reference tensors. E2M1 codes are unpacked low nibble first
  with one E8M0 scale per 32 values.
* [PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw](https://huggingface.co/PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw/tree/dd1c6a72d023d46de9d6206ba5b9d176f50b3b42)
  supplies actual published 3-bit MUL1 tiles. The benchmark reads the
  tensors present in the shard headers. A stale index entry for a different
  codebook does not add bytes to the payload.
* L19S measurements use the 20 packets from the original full conversion.
  Their packet and decoded integer hashes matched the saved rank manifests.
  The source sums and L19S squared errors matched the earlier GGML panel
  exactly for all 30 matrices. The standalone x86 package also regenerated
  both rank packets of layer 0 expert 122 byte for byte.

## Decoder and probes

The [NumPy MUL1 reader](../benchmarks/pixel.py) extracts circular 16-bit
states, applies a single half-precision rounding for the codebook, restores
the tensor-core tile permutation, applies 128-point normalised Hadamard
rotations on both axes and multiplies by the stored half-precision scales.
The linear algebra uses float64. It measures the stored representation
independently of rounding in a particular GPU implementation.

The decoder was checked against the full MUL1 table and DGPP's
`tools/dsv41_reference_dump.py` at `b423d5dbd249b2498b8c050d36aad0cf16ba1db4`.
For the six complete matrices from the two endpoint layers, the maximum
absolute difference was below 1.2e-16. The offline suite separately checks
a tile against a bit-by-bit circular reader. Related format references are
[ExLlamaV3](https://github.com/turboderp-org/exllamav3/blob/5be886578ec80324c2c715269387be2058724b6e/exllamav3/modules/quant/exl3_lib/quantize.py)
and the [published encoder](https://github.com/sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark/blob/3de914682d0880c8e478712a60ada930339c22e4/tools/quantize_experts_exl3.py).

Each expert receives the same 128 standard normal vectors of dimension
5,120 from NumPy's default generator seeded with 1214. The gate is capped
above at 10, up is clipped to ±10, and the down projection consumes
`SiLU(gate) * up`. We pool the 6,553,600 output coordinates across the
ten experts. This tests the interaction of the three reconstructed
matrices. It omits routing, shared experts, real hidden states and the rest
of the network. It cannot rank the models for language or coding quality.

### A diagnostic about tile boundaries

The first five of 256 positions account for **37.01%** of the PixelML
squared error after undoing the scale factors and rotating the source into
the encoder's coordinates. See [sums](../benchmarks/boundary.csv). This is
a separate error metric. Five positions are exactly where a 16-bit sliding
state advanced by three bits still uses bits from the preceding end of
the tile. The published beam encoder seeds a pass with the previous pass's
end state. The stored stream decodes using its own final state. A mismatch
could concentrate error here. Testing an encoder that enforces a consistent
wrap while holding the rest fixed would distinguish this explanation.
The observed pattern alone does not establish the cause.

## Reproduce

From the repository root after installation, use local checkpoints or
fetch only these tensors. The optional downloader refuses full-shard
responses, checks tensor digests and never executes model code. It writes
partial snapshots without any tokenizer or inference configuration.

```sh
python -m benchmarks.sample .cache/panel
l19 init .cache/panel/official .cache/build \
  --expert 0 122 --expert 4 274 --expert 9 195 --expert 13 54 \
  --expert 17 299 --expert 22 320 --expert 26 363 --expert 30 64 \
  --expert 35 198 --expert 39 258
l19 work .cache/build
l19 verify .cache/build
python -m benchmarks.check .cache/build
OPENBLAS_NUM_THREADS=3 python -m benchmarks.compare \
  .cache/panel/official .cache/panel/pixel .cache/build .cache/panel.csv
python -m benchmarks.boundary .cache/panel/official .cache/panel/pixel .cache/boundary.csv
```

The comparison also accepts a complete build containing both rank
directories. The recorded run used Python 3.13 and NumPy 2.5.5. BLAS
implementations can differ in the last digits of the floating-point sums.
Packet comparisons are exact.
