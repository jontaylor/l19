# Verifying and sharing an L19S expert pack

## Check the inputs

Start with [DeepSeek's official 1214 release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522).
For a complete local snapshot, the optional
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)
can check the files against that exact revision. This reads the full
snapshot and contacts the Hub for file metadata.

```sh
hf cache verify deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --local-dir /data/official --fail-on-missing-files
```

The [single-expert example](../README.md#try-it) downloads a partial
snapshot instead. Its downloader checks the selected tensors against
[recorded hashes](../benchmarks/digests.json).

Keep the input snapshot immutable during conversion. L19 checks for
changes to the index and shard metadata when workers connect. It relies
on you to establish the source's authenticity and to use trusted workers.

## Compare two builds

Run [the conversion](../README.md#run-a-conversion) independently in
two directories with the same source revision and selection of experts
and ranks. Once both have finished, run the following on the coordinators
and compare the two manifests.

```sh
l19 verify /data/build-a
l19 verify /data/build-b
cmp /data/build-a/manifest.json /data/build-b/manifest.json
```

Each `verify` checks the saved packets against that build's ledger and
writes a manifest in rank, layer and expert order. A successful `cmp`
prints nothing. The manifest omits paths, timings and worker identities.

If the manifests differ, first check that both cover the same records.
Then compare these SHA-256 fields for the affected rank, layer and expert.

| Field | What it covers |
| --- | --- |
| `input_i16_sha256` | Original expert half in L19's integer units |
| `packet_sha256` | Exact bytes of the saved L19S record |
| `coeff_i16_sha256` | Reconstructed coefficients in the same integer units |

The [record specification](format.md#files-and-provenance) defines the
integer encoding. A manifest supplied alongside a download is a claim
about its contents. To check a downloaded full pack against your own
verified build, compare the actual files too.

```sh
diff -qr /data/build-a/rank-0 /data/download/rank-0
diff -qr /data/build-a/rank-1 /data/download/rank-1
```

## Share a full pack

Check that `manifest.json` has `"full": true` and lists 30,720 records.
Partial builds use sparse files whose unrequested regions are unspecified.

Copy just `rank-0/`, `rank-1/` and `manifest.json` into a clean directory.
Keep the SQLite ledger, locks and logs local. The ledger includes the
source path. Include the [DeepSeek licence notice](../THIRD_PARTY_NOTICES.md#deepseek),
the source revision, L19 commit and conversion command. Describe the
[pack contents and runtime requirements](model-card.md) so readers know
which other components they need.
