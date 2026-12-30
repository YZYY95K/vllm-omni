# Ascend 910C checks for MAGI-2 mHC post

[Review request](https://github.com/vllm-project/vllm-omni/pull/13339#pullrequestreview-6560598119) · [Original 12 InferRSI pairs](infer-rsi.csv) · [Device selection and threshold checks](https://github.com/YZYY95K/vllm-omni/tree/50dcd9dac7d8d74d4edf144a5dddb2820cc1b92c/device-checks)

These two experiments compare the eager post operation at [03fc5b51](https://github.com/vllm-project/vllm-omni/commit/03fc5b510e571e8d39646fd071e219aad431ffb5) and [d82d17eb](https://github.com/vllm-project/vllm-omni/pull/13339/commits/d82d17ebdf86aa71375aefdb8079eb07d59964ab). They use real A3 dispatch, synthetic inputs, random weights and the output of pre as the branch output. They isolate unused vLLM imports and skip attention and expert execution. No trained checkpoint, service, full-model throughput or video-quality measurements.

## Two chips with HCCL

The [two-process driver](sp30_dual.py) splits the same global stream on two chips, runs pre and both post methods on each shard and gathers the outputs. It also gathers the actual post operands and runs the original post on the full sequence. This last check keeps the operands identical even if pre would round differently at a different batch size.

| Rows per chip | Global rows | Tiled calls per contraction per chip | Last tile |
| ---: | ---: | ---: | ---: |
| 8,191 | 16,382 | 0 | Whole input |
| 8,192 | 16,384 | 32 | 256 |
| 8,193 | 16,386 | 33 | 1 |
| 14,210 | 28,420 | 56 | 130 |

All four gathered results were bit-identical to the full-sequence reference. The count of 1,906,409,472 BF16 elements includes each global result once. Eleven fallback controls on each chip at 8,193 rows kept the original operation shapes and output bytes. These include broadcastable gate, residual and branch inputs, single-input FP32 substitutions and all-FP16 or all-FP32 inputs. The experiment covers equal shards. It provides no timing comparison.

[Process group](sp2-owner.json) · [Rank 0](sp2-rank-0.json) · [Rank 1](sp2-rank-1.json) · [Fallbacks](guards.csv)

## A 30-second layout, replayed one shard at a time on one chip

The [driver](a3_relays.py) builds a 720p, 25 fps MAGI-2 Base sequence with 10 images, two 30-second reference clips and their two soundtracks, starting at the latent boundary. It runs Magi2Sequence, prepare_metadata, shard_sequence, the pre-adapter and mHC pre. It follows the eight-way layout serially on one 910C chip. **There is no eight-chip communication in this experiment.**

Each shard has 132,781 rows. Each of the two contractions takes 518 full tiles of 256 rows and one 173-row tail. The comparison covers all 1,062,244 valid rows and four padding rows. All 26,105,806,848 BF16 values matched bit for bit. The input hashes stayed unchanged and both outputs were finite on every shard. The CPU cross-check covers the layout only. Coordinates and modality IDs match across platforms. The packed inputs, text, time features and target-region hashes differ. All A/B comparisons use the same NPU operands.

For each arm, measure `max_memory_allocated() - memory_allocated_before_call` after synchronization with the return tensor still live. One untraced measurement per arm per shard, alternating AB and BA across shards. Every shard measured **39,167,209,984 → 6,583,081,472 bytes** (−83.19%), including the 6,526,451,712-byte BF16 output. The two arms reached the same peak reserved memory within each measured timing loop. No claim about whole-device or pipeline peak memory follows.

| Shard | Device median (ms) | Synchronized wall median (ms) |
| --- | ---: | ---: |
| 0, vision | 174.909 → 138.330 | 177.094 → 139.667 |
| 5, vision/audio/text | 175.265 → 138.066 | 177.803 → 139.359 |
| 7, includes padding | 175.270 → 138.111 | 177.585 → 139.630 |

Separate warm timing loop, two warmup quartets followed by eight measured ABBA/BAAB quartets per shard. Each arm has 16 measured calls per shard. Output checks run after the timer. All 24 measured quartets favored the tiled operation on both clocks. First warmup calls could exceed two seconds. Short-input controls are in the [original results](https://github.com/YZYY95K/vllm-omni/blob/0fd75c11767a39a2caeb993666b2ab35f2a084c9/revision8/metrics.csv).

[Raw replay](sp8.json) · [Shard checks](shards.csv) · [All timed calls](timing.csv) · [CPU layout](cpu.json)

The driver also checks a possible interaction with [#13295](https://github.com/vllm-project/vllm-omni/pull/13295/commits/961e25f0ab4d8b7f377c4bcca4a90fa6d1fa32b8). It loads only that revision's modeling file and a temporary combination, keeping the other imports fixed. Those checks exercise the A3 fallback only. The A/B measurements above exclude both additional versions.

## Inspect the saved records

Use the original file bytes and a recent Node.js. The two checks verify the JSON digests before computing results. They need no model, NPU or network.

```sh
node verify-sp2.mjs .
node verify-sp8.mjs sp8.json cpu.json
```

## Reproduce on hardware

Use Linux, Python 3.11.4, CANN 9, PyTorch 2.7.1+cpu with torch_npu 2.7.1.post4, NumPy and pytest. Start with a dedicated idle two-chip Ascend910_9362 package. Both drivers check the mapping, health and idle state using npu-smi and use `expandable_segments:True`. One logical chip needs at least 8 × the output size plus 5 GiB free before the long replay's pre-adapter call. The single-chip driver limits itself to logical chip 0.

Prepare the three exact Git archives from a checkout containing the pinned commits. Run from this evidence directory. The drivers check ZIP digests as well as source identities. Git 2.48.1.windows.1 with POSIX `TZ=UTC-8` reproduced all three ZIP digests. Different Git or compression versions can change ZIP bytes. Keep the recorded archives and new outputs separate.

```sh
set -eu
omni=/path/to/vllm-omni
work=$(mktemp -d)
head=d82d17ebdf86aa71375aefdb8079eb07d59964ab
base=03fc5b510e571e8d39646fd071e219aad431ffb5
peer=961e25f0ab4d8b7f377c4bcca4a90fa6d1fa32b8
src=vllm_omni/diffusion/models/magi2/modeling.py
casefile=tests/diffusion/models/magi2/test_magi2_npu.py
archive=magi2-d82d17eb-a3-raw.zip
TZ=UTC-8 git -C "$omni" -c core.autocrlf=false -c core.eol=lf archive \
  --format=zip -o "$work/$archive" "$head" -- "$casefile" tests/helpers/mark.py \
  pyproject.toml vllm_omni/diffusion/models/magi2 vllm_omni/platforms/npu/__init__.py \
  LICENSE tests/__init__.py tests/helpers/__init__.py
TZ=UTC-8 git -C "$omni" -c core.autocrlf=false -c core.eol=lf archive \
  --format=zip -o "$work/magi2-model-03fc5b51-only.zip" "$base" -- "$src"
TZ=UTC-8 git -C "$omni" -c core.autocrlf=false -c core.eol=lf archive \
  --format=zip -o "$work/magi2-model-961e25f0-only.zip" "$peer" -- "$src"
cp a3_relays.py sp30_dual.py "$work/"
(cd "$work" && python3 -B sp30_dual.py)
(cd "$work" && python3 -B a3_relays.py)
```

The two-process run writes three sp2 JSON files. For the long replay use the result.json in the directory printed by its final REPORT line. The saved-record checks above pin the original run and will reject a rerun with different timestamps. OpenAI Codex helped prepare the drivers, perform the checks and write this report.
