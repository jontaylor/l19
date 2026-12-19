# L19S record layout

One job is a zero-based (rank, layer, expert) tuple. There are 2 ranks,
40 layers and 384 routed experts per layer. Split w1 and w3 by rows and w2
by columns. Concatenate rank-local row-major w1 (1152 × 5120), w3
(1152 × 5120) and w2 (5120 × 1152). The 17,694,720 coefficients form
8,640 pages of 2,048. Each integer unit represents 1/2048. Source values
outside the exact lattice or ±12,288 range are rejected.

## Search

A page starts at state zero. Read consecutive pairs of three-bit digits.
For digits a and b the state is `s = ((s << 6) | (a << 3) | b) & 0x7ffff`.
Multiply by 0x9e3779b9 modulo 2³². Bits 16–25 select one of 1,024 magnitude
pairs. Bits 15 and 31 negate the first and second coordinates respectively.
Multiply by 8, 16 or 32 according to the page gain.

For each gain, exhaustive Viterbi search maintains 8,192 suffix costs.
All 64 predecessor tags are considered for each suffix, with ties going
to the smallest tag, then the smallest final suffix. Unreachable prefixes
cannot win. Width zero means no beam truncation. The CPU implementations
subtract common costs to keep intermediate scores bounded. CUDA can group
pages with coefficients divisible by four in ±384 at gains 8 and 16.
All other pages remain eligible for the general search.

Page gain selection and sparse correction allocation use a bounded
heuristic. Price a correction at a candidate squared error, cap each
residual cost at that price, then choose the lowest-cost gain per page.
Find the transition around 7,642 corrections by binary search. Compare
the assignments at the price and its two neighbours with the all-zero
gain-index assignment and the uncapped minimum per page. Each candidate
is scored with the actual top 7,642 squared errors removed. Ties at the
cutoff favour earlier coefficients. Exhaustive fixed-gain fitting does
not guarantee the joint optimum over paths, gains and corrections.

## Codebook

Every L19S record contains the same [2,048-byte table](../l19/native/lut.bin).
The [generator](../l19/codebook.py) needs only NumPy and the 19 counts in
its source. Run the first command to check the bundled table byte for byte.
The second writes a separate copy to a new file.

```sh
python -m l19.codebook
python -m l19.codebook --output regenerated.bin
```

The expected SHA-256 is
`d6d1121274cc6cb9806ad07a51b4b18d3d07cc1c571e564803dcecbecc8d7fef`.

### Where the counts came from

We fixed the codebook during development on
[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518).
The 1214 converter reuses it unchanged. Building a quant requires only the
1214 weights. No text or activations enter either step.

We counted the decoded MXFP4 values in 128 rank-zero expert halves,
pooling 2,264,924,160 gate, up and down weights. Use the first 1,152 rows
of w1 and w3 and the first 1,152 columns of w2. Count both signs of zero
together. Layer and expert indices start at zero and the ranges include
both endpoints.

| Layer | Experts |
| ---: | ---: |
| 0 | 0–31 |
| 4 | 260–291 |
| 24 | 205–236 |
| 39 | 352–383 |

### From counts to bytes

1. Keep the 19 most frequent signed values, expressed in units of 1/256.
   Give each one slot in a 2,048-slot table. Divide the remaining slots
   in proportion to their counts, rounding down and assigning any leftover
   slots to the largest fractional remainders.
2. Combine opposite signs to get ten magnitude counts. For each ordered
   pair with counts `a` and `b`, the target number of entries is
   `1024 × (a / 2048) × (b / 2048)`. Start with one entry per pair.
   Assign each remaining entry to the pair furthest below target, breaking
   ties by the smaller first magnitude, then the smaller second.
3. List the 1,024 pairs in that same magnitude order. Shuffle their indices
   with NumPy's `Generator(PCG64(17)).permutation`. Write two unsigned bytes
   per pair, first magnitude then second.

The idea of computing a lookup index from the trellis state follows
[QTIP, section 3.1.2, algorithm 3](https://arxiv.org/html/2406.11235v4#S3.SS1.SSS2).
L19S uses a multiplicative hash, the discrete magnitudes above and two
sign bits from the hash. The [search](#search) specifies the bit positions.

## Binary record

Integers are little-endian. Padding is zero. One record occupies 6,672,768
bytes. The [reader and writer](../l19/packet.py) define the exact layout.

| Start | Length | Field |
| ---: | ---: | --- |
| 0 | 32 | Magic L19S, record size, code bytes, parameter span, gain span, pointer span, correction count and CRC32 of bytes 32 onward |
| 32 | 6,635,520 | Three-bit digits in stripes of 8 rows × 128 columns |
| 6,635,552 | 2,048 | Fixed unsigned magnitude pairs |
| 6,637,600 | 32 | Parameters and extra correction job count |
| 6,637,632 | 2,176 | Four two-bit gain indices per byte, lowest first |
| 6,639,808 | 1,888 | 929 unsigned 16-bit offsets for groups of eight rows |
| 6,641,696 | 30,592 | 7,642 correction words |
| 6,672,288 | 480 | Extra jobs for groups with more than 64 corrections |

Each stripe contains 32 lanes in row order, four lanes per row. Each
lane stores 32 codes MSB-first across three 32-bit words. Store all
lanes of word 0, then word 1, then word 2. Corrections store the signed
delta in the high 16 bits. Bits 13–15 select a row within the group.
The low 13 bits hold the column after exchanging bit pairs 3–4 and 5–6.
The job list pairs the group identifier with the first correction index
of each additional chunk of at most 64.

## Files and provenance

A packet starts at `expert * 6672768` in
`rank-{rank}/layer-{layer:02}.bin`. There are 80 files in a complete
build. Positions of absent experts in a partial build are unspecified.
After verification, `manifest.json` gives the requested keys and SHA-256
digests of the input integer stream, record bytes and decoded integer
stream. The input and output integer hashes use signed little-endian int16
and collapse signed zero to zero. The packets preserve sign bits from
the trellis. The manifest uses the `l19s-routed-v1` schema. See
[how to compare two builds](release.md#compare-two-builds).

Work is coordinated locally using SQLite and POSIX byte-range locks,
one coordinator process per worker. A packet is written to its final
offset and synced before its receipt is committed. Cancellation before
commit leaves that key available for a fresh solve. The source index and
shard file identities are checked when a worker connects. Keep these
files immutable while workers are active.
