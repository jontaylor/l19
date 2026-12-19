# DeepSeek-V4.1-Flash-1214 L19S routed experts

An L19S expert pack replaces the routed expert matrices in
[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522).
Use the [converter](../README.md#run-a-conversion) to build one from the
official weights. This repository ships no model weights or inference runtime.

Inference requires a runtime that understands L19S and the matching base
model components, including attention, shared experts, embeddings, Engram
tables and tokenizer. Standard Transformers and EXL3 loaders cannot
directly serve the pack.

## Contents

The complete expert pack covers all 40 layers and 384 routed experts per
layer. Each expert has two rank records containing gate, up and down
projections. The payload is 204,987,432,960 bytes across 80 layer files.
The effective 3.01684 bits per weight applies to these projections only.
The [manifest](release.md#compare-two-builds) records hashes for both
ranks of every expert.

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

In the [256-document comparison](full-panel.md), the model using L19S
had lower mean KL divergence from the original than Mia EXL3 v3 2.9 bpw
on 244 documents. That comparison includes differences in bit allocation,
non-expert weights and runtimes. Neither experiment measures task success
or interactive serving speed. The base model's intended use and limitations
also apply.

## Reading one rank

With the L19 package installed and the pack available locally, this command
decodes the three rank-local matrices of the first sampled expert.

```sh
l19 decode rank-0/layer-00.bin 122 expert-122-rank-0.npz
```

Concatenate both ranks in order along rows for w1 and w3 and along columns
for w2. See the [format specification](format.md) for exact integer units
and byte offsets.
