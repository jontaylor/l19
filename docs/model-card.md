# DeepSeek-V4.1-Flash-1214 L19S routed experts

**Draft for an expert-only release.** This pack replaces the routed expert
matrices in [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522).
It requires the matching base model components and an L19S-aware reader.
Standard Transformers and EXL3 loaders cannot directly serve it.

## Contents

The complete expert pack covers all 40 layers and 384 routed experts per
layer. Each expert has two rank records containing gate, up and down
projections. The payload is 204,987,432,960 bytes across 80 layer files.
The effective 3.01684 bits per weight applies to these projections only.

The conversion reads the original MXFP4 tensors directly. Each page gets
three exhaustive fixed-gain trellis searches. The encoder then selects
gains and assigns a fixed budget of sparse corrections. No calibration
examples or captured activations enter the conversion.

## Evaluation and limitations

On ten sampled experts spanning the network, pooled relative weight error
was 10.66% against the released MXFP4 values. The corresponding published
PixelML 3 bpw EXL3 weights measured 25.33%. On identical synthetic inputs,
relative expert output error was 17.48% and 42.86% respectively.
[Methods and measurements](comparison.md) give the sample, sizes,
reproduction commands and caveats.

These measurements describe the sampled projections. End-to-end language
quality, reliability on tool tasks and performance with concurrent clients
remain to be measured in a matched comparison. The underlying model's
intended use and limitations also apply.

## Reading one rank

With the L19 package installed and the pack available locally, this command
decodes the three rank-local matrices of the first sampled expert.

```sh
l19 decode rank-0/layer-00.bin 122 expert-122-rank-0.npz
```

Concatenate both ranks in order along rows for w1 and w3 and along columns
for w2. See the [format specification](format.md) for exact integer units
and byte offsets.
