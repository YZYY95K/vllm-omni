# MAGI-2 post on Ascend 910C after the MX test merge

[PR #13339](https://github.com/vllm-project/vllm-omni/pull/13339) brings the A3 test and the adjacent [MX tests](https://github.com/vllm-project/vllm-omni/pull/13429) together. This run checks the A3 path on the resulting revision. It also exercises the two broadcast shapes discussed in review, with 8,193 rows on each chip.

| Arm | Revision | Git blob for `modeling.py` |
| --- | --- | --- |
| A, untiled | [988fd0d9](https://github.com/vllm-project/vllm-omni/commit/988fd0d986a03cef800f85d28f768824c781265b) | `28a40f57935b723b943929edfcf0e34cc7d03fae` |
| B, default dispatch | [abcf483f](https://github.com/YZYY95K/vllm-omni/commit/abcf483fc84e87ab4db29ca1a8167c593397d569) | `43e58d7dfa762059fd6e5a37b2efe1fd14361b87` |

**Scope** — Synthetic BF16 inputs on a single chip for timing, then two chips for correctness with HCCL. These checks exercise eager post. No service, trained weights, CUDA experts, A5 device, eight-chip run, throughput or video-quality measurements. The [earlier experiment](../sequence-checks/README.md) derives the 132,781-row size from a multi-reference layout. Here it is one synthetic input of that size.

## Single chip

[Driver](merged_a3.py) · [Raw record](single.json) · [All timed and warm-up calls](calls.csv)

| Local rows | Extra allocation (GB) | Device P50 (ms) | Device P95 (ms) | Synchronized wall P50 (ms) | Quartets with lower device median on B |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,191 | 2.416 → 2.416 | 10.825 → 10.822 | 10.829 → 10.827 | 12.397 → 12.377 | 5/8 |
| 8,192 | 2.416 → 0.459 | 10.850 → 8.700 | 10.864 → 8.710 | 12.658 → 10.489 | 8/8 |
| 8,193 | 2.417 → 0.459 | 10.862 → 8.714 | 11.094 → 9.619 | 14.592 → 12.320 | 8/8 |
| 28,420 | 8.383 → 1.454 | 37.340 → 29.863 | 37.361 → 29.908 | 39.832 → 32.342 | 8/8 |
| 132,781 | 39.167 → 6.583 | 175.003 → 139.650 | 175.457 → 140.442 | 177.652 → 141.483 | 8/8 |

Each cell gives A → B. For allocation, synchronize, empty the cache, read live bytes, reset peak stats and call post once on each arm, in order A then B. Subtract live bytes from peak allocated bytes while retaining the return. At 132,781 rows both arms started with 8,163,377,152 live bytes and allocated an extra 39,167,209,984 and 6,583,081,472 bytes respectively. The return accounts for 6,526,451,712 bytes in each arm.

For timing, hold the same reference output in memory. Alternate ABBA and BAAB, discard the first two quartets and measure eight more, giving 16 calls per arm at each length. Report the pooled median and linearly interpolated P95. The final column compares the mean of the two device intervals per arm within each quartet. Device events surround post. Wall time includes event recording and synchronization. Input preparation, hashes and comparisons are outside the timed interval. The reserved peak during this loop was the same on both arms at each length. Do not use the loop's memory counters as isolated peaks.

All first-call digests matched. Every timed and warm-up result matched the untiled reference bit for bit. At 8,191 rows neither path tiles. The small timing difference there is within the observed variation, and the [earlier study](../revision8/README.md) saw a small increase. The four longer inputs showed lower device and wall medians in every measured quartet on this device.

The same process ran the unmodified `test_base_a3_mhc_post_chunking` with the A3 selector, `--noconftest` and plugin autoload disabled. One test passed, with 11 checks using the real device name and three using simulated names. The 24 other tests in the module were deselected. With production thresholds restored, the four boundary checks recorded 0, 32, 33 and 112 tile writes at 8,191, 8,192, 8,193 and 28,420 rows. All 1,302,429,696 BF16 values were finite and matched the original expression exactly.

## Two chips

[Driver](dual.py) · [Coordinator](sp2-owner.json) · [Rank 0](sp2-rank-0.json) · [Rank 1](sp2-rank-1.json)

The two ranks use the actual MAGI-2 sequence split and gather and synchronized random pre weights. The branch input comes from pre. Attention and experts do not run. Each rank compares both post paths on the same operands. A second comparison gathers those operands and applies untiled post once to the full sequence. This keeps any shape-dependent rounding in pre out of the post comparison. The four global results at 16,382, 16,384, 16,386 and 28,420 rows matched byte for byte (1,906,409,472 BF16 values, counted once across ranks). The run used equal shards and measured no communication speedup.

All 12 fallback cases per rank preserved the original two contraction shapes and output bytes. A branch of shape `[1, 6144]` broadcasts along the row dimension. The slice `res[:, :1]` produces a strided `[8193, 1, 4]` residual matrix. The mix has one destination stream and the spread has four. The out-of-place sum can expand the result in this case.

## Reproduce

The original environment was an idle CANNLab 910C allocation with two chips on one package, `Ascend910_9362`, CANN 9.0.0, npu-smi 25.5.5, Python 3.11.4, PyTorch 2.7.1+cpu with torch_npu 2.7.1.post4, Triton 3.2.0 and pytest 8.3.2. The drivers use the actual NPU runtime and isolate imports for unused vLLM modules. The records list each adapter. No checkpoint or vLLM server is required. Keep the assigned device mapping. The drivers check it and the idle state.

Start in this directory with a checkout containing both commits. Git 2.48.1.windows.1 with POSIX `TZ=UTC-8` reproduced both archive digests. Git versions, time zones or compression libraries can change ZIP bytes. The recorded drivers require exact digests. Use an empty work directory to keep your results separate.

```sh
set -eu
omni=/path/to/vllm-omni
work=$(mktemp -d)
base=988fd0d986a03cef800f85d28f768824c781265b
head=abcf483fc84e87ab4db29ca1a8167c593397d569
m=vllm_omni/diffusion/models/magi2
TZ=UTC-8 git -C "$omni" -c core.autocrlf=false -c core.eol=lf archive \
  --format=zip -o "$work/omni-abcf483f-lf.zip" "$head" -- LICENSE pyproject.toml \
  tests/__init__.py tests/diffusion/models/magi2/test_magi2_npu.py \
  tests/helpers/__init__.py tests/helpers/mark.py "$m" vllm_omni/platforms/npu/__init__.py
TZ=UTC-8 git -C "$omni" -c core.autocrlf=false -c core.eol=lf archive \
  --format=zip -o "$work/base-988fd0d9-lf.zip" "$base" -- \
  LICENSE "$m/LICENSE" "$m/NOTICE" "$m/modeling.py"
cp merged_a3.py dual.py payload.json "$work/"
cd "$work"
export OMP_NUM_THREADS=4 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
python3 -B merged_a3.py
python3 -B dual.py
```

The original launcher ran these drivers as separate processes, with a five-second gap after the first process exited. The single-chip process prints its output directory. Its `result.json` is included here as `single.json`. The dual driver writes the three `sp2-*.json` records. [Input digests](payload.json) pin the two source archives and both drivers. [Checksums](SHA256SUMS) cover the files here. OpenAI Codex helped prepare the drivers, run the comparisons, verify the records and write this report.
