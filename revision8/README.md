# MAGI-2 Base on Ascend 910C

The patch bounds the two FP32 intermediates in `Magi2HyperConnection.post`. On 28,420 rows, peak allocated bytes above the live set fell **82.66%**. Median wall time fell **19.42%**. These measurements answer the post-operation question in [#13246](https://github.com/vllm-project/vllm-omni/issues/13246). Other stages can determine the actual peak.

[Commands](RUN.md) · [Plan fixed before measurement](PLAN8.md) · [All 28 comparisons](metrics.csv) · [Checks](proof/verify-core.log) · [Sequence with exit codes](proof/sequence.log)

## What ran

| Arm | Revision |
| --- | --- |
| A, merge base | [`03fc5b510e571e8d39646fd071e219aad431ffb5`](https://github.com/vllm-project/vllm-omni/commit/03fc5b510e571e8d39646fd071e219aad431ffb5) |
| B, candidate | [`be787c7feb76b5a502dd6f97bb8d8e5548d9ad37`](https://github.com/YZYY95K/vllm-omni/commit/be787c7feb76b5a502dd6f97bb8d8e5548d9ad37) |
| B tree | `baad07b25239ad4b940f5c01d9dcde66256eaed2` |
| InferRSI | [`e0cd489babc3dd2e8762049890d53c66e4b3c119`](https://github.com/InferMatrixLab/InferRSI/tree/e0cd489babc3dd2e8762049890d53c66e4b3c119) |

One idle 910C package, two 64 GiB chips. Single-chip post runs used logical 0. The distributed block used both chips. [Versions](proof/fixed.json) and [device report](proof/scan.json) include Python 3.11.4, PyTorch 2.7.1+cpu, torch_npu 2.7.1.post4, driver 25.5.5 and CANN 9.0.0 on Linux aarch64. The NPU environment lacked vLLM and vllm-ascend. The [import adapters](proof/direct/result.json) covered dependencies outside the operation. Hardware traces and timings come from the Ascend runtime.

The original eager calculation materializes FP32 spread and stream mixing over all local rows. Neither reduction crosses row boundaries. B uses 256-row tiles and accumulates into a fresh FP32 mix before writing a BF16 result. One full FP32 tensor of shape [28420, 4, 6144] occupies 2,793,799,680 bytes. A tile of that type occupies 25,165,824 bytes. The returned BF16 tensor still needs 1,396,899,840 bytes.

The branch is restricted to contiguous BF16 streams with matching shapes and dtypes, four streams, width 6144, at least 8,192 **local** rows, A3 names recognized by the guard, and the eager no-gradient path outside autocast and deterministic modes. Fused kernels retain priority. `MAGI2_MHC_FUSION=0` disables fusion and still allows tiling. The row count is after partitioning and any padding. Request duration alone does not determine it. See [example grids](../first-study.md#how-the-row-counts-map-to-requests).

## Primary measurement

[InferRSI record](proof/ir/20261229T142400Z-95d4864323) · [Worker](trial_v7.py) · [Invocation](rsi7.sh) · [Six additional seeds](proof/ir/20261229T142400Z-95d4864323/validation/result.json)

| 28,420 local rows | A median | B median | B vs A |
| --- | ---: | ---: | ---: |
| Peak allocated above live, return included | 8,383,300,608 B | 1,453,529,600 B | −82.66% |
| Total peak allocated by the process allocator | 10,130,564,096 B | 3,200,793,088 B | −68.40% |
| NPU event interval | 37.326 ms | 29.926 ms | −19.82% |
| Synchronized wall time | 37.851 ms | 30.499 ms | −19.42% |

The worker extracts the exact method and selectors from each checkout using the Python AST. Both arms disable fusion. Two warmups precede each timed call in its own process. Twelve seed pairs from 97301 through 97312 alternate AB and BA. Both intervals and the incremental peak fell for 12/12 pairs. The outputs matched by SHA-256 on all pairs. InferRSI recorded 25 source checks. Outputs are checked outside both timing intervals. Event time can include device waits for host submission. The three memory quantities in [metrics.csv](metrics.csv) distinguish the incremental peak, total allocated high-water mark and allocator reservation. GB denotes 10⁹ bytes.

## Size sweep and controls

[No-grad sweep](proof/matrix/result.json) with two warmups and 12 alternating pairs at each size. The fusion flag is off. Results are medians, one chip.

| Rows | Extra peak GB, A → B | Event ms, A → B | Wall ms, A → B | Wall change |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 1.208 → 1.208 | 5.478 → 5.483 | 5.569 → 5.585 | +0.28% |
| 8191 | 2.416 → 2.416 | 10.849 → 10.853 | 10.928 → 10.942 | +0.12% |
| 8192 | 2.416 → 0.459 | 10.874 → 8.793 | 10.954 → 8.884 | -18.90% |
| 8193 | 2.417 → 0.459 | 10.871 → 9.347 | 10.951 → 9.450 | -13.71% |
| 11738 | 3.462 → 0.634 | 15.542 → 12.488 | 15.638 → 12.580 | -19.55% |
| 28420 | 8.383 → 1.454 | 37.483 → 30.034 | 37.579 → 30.155 | -19.76% |
| 76423 | 22.543 → 3.813 | 100.717 → 80.311 | 100.821 → 80.433 | -20.22% |
| 84778 | 25.008 → 4.224 | 111.487 → 89.280 | 111.598 → 89.391 | -19.90% |
| 132781 | 39.167 → 6.583 | 174.722 → 139.628 | 174.819 → 139.744 | -20.06% |

The [32,068-row default dispatch](proof/default/rows-32068.json) took 42.550 → 34.094 ms wall time. The [16 dispatch checks](proof/default/audit.json) include fallback behavior. The [short-input series](proof/control/result.json) used four warmup quartets followed by 32 alternating ABBA and BAAB quartets per size. The untiled 257, 4095, 4096, 4097 and 8191 row wall medians rose by +0.597%, +0.030%, +0.020%, +0.089%, +0.037% respectively. Both `matrix` and `control` exited 1 because their strict checks include those controls. The logs preserve both warnings. There is no claim of zero overhead for short requests.

### Default dispatch under inference mode

[Both modeling modules](tails8.py) · [Calls and checks](proof/tails/result.json) · [Recomputed distributions](audit8-out/tails.json)

This separate run used expandable segments, one input per size, four warmup quartets and 64 alternating ABBA/BAAB quartets. Each arm had 128 measurements per size. Medians average the two middle observations. P95 and P99 use nearest ranks. At each tiled size both wall and device P50, P95, P99 and maximum were lower in B. The tail estimates describe these samples only. P99 is the 127th of 128 sorted calls.

| Local rows | Wall P50 ms, A → B | Wall P99 ms, A → B | P99 change | Quartets with lower mean wall time |
| ---: | ---: | ---: | ---: | ---: |
| 8191 | 11.17498 → 11.18212 | 11.23688 → 11.25970 | +0.203% | 23/64 |
| 8192 | 11.18809 → 9.12491 | 11.25588 → 9.20460 | -18.224% | 64/64 |
| 8193 | 11.19936 → 9.17555 | 11.28216 → 9.27860 | -17.759% | 64/64 |
| 9318 | 12.65935 → 10.35833 | 12.71664 → 10.43683 | -17.928% | 64/64 |
| 28420 | 37.72686 → 30.36001 | 37.79963 → 30.48911 | -19.340% | 64/64 |
| 37272 | 49.41013 → 39.59429 | 49.48362 → 39.74607 | -19.678% | 64/64 |
| 84778 | 111.86523 → 89.52694 | 112.09095 → 89.74087 | -19.939% | 64/64 |

At 8191 rows B had a ~7.14 µs higher wall median and 41/64 slower quartets. A separate AA control at that size differed by ~0.37 µs. AA runs use the baseline twice. No observations are subtracted as noise.

The 17 eligible post populations across the five protocols above cover ten lengths. All pass the planned three median checks and byte checks. Each row in the CSV retains its own protocol, length and metric. Changes are 100 × (B median / A median − 1). Group comparisons use individual pairs or the two arm means in a quartet. The group delta is the median of B minus A. Absolute peaks, timings and percentiles are never pooled. The [earlier study](../first-study.md) on identical production code includes one slower 8192-row host observation and an untiled 8191-row series with a 5.42% increase.

### Inspect the outputs

The main timings use nonperiodic inputs and retain checks or digests. An extra **timed** pair at 28,420 rows, excluded from all timing populations, repeats 16 distinct columns to permit compression. [A](proof/tails/A.npz) and [B](proof/tails/B.npz) store the complete BF16 bit patterns as little-endian uint16, 1,396,899,840 decoded bytes each. Both have decoded SHA-256 `bba673d0983c3135aa08dc8bfa99d9f43984d18bd0dd2da1c39376e7b0c87643`. A [second 8193-row pair](proof/raw-post) is untimed. These examples demonstrate serialization and equality on their own inputs.

## Propagation beyond the operator

**Single expert block.** [Both rank traces and outputs](proof/moesp-74543-32768) · [Verifier](audit8-out/sp-moe.log). The untrained layer 2 ran on two chips with HCCL, SP2, EP2, TP1 and the same MoE chunk limit of 32,768 in each arm. A 74,543-row request pads to 74,544, or 37,272 rows per rank. The expert schedule split the valid work into three equal chunks of 24,848 padded rows. After checks and ABBA warmup, the 12 alternating pairs retained matching outputs. For each metric, take the maximum across ranks for each call, then the per-arm median. Wall time fell 1561.682 → 1542.737 ms and event time fell 1561.514 → 1542.578 ms. The peak above live held at **14,264,241,152 bytes**. Raw velocities are kept for pair zero, with digests for the remaining pairs. The `patch` field in this driver identifies the first revision of the model change. Its `candidate` and `git` fields identify the tested revision. Comparing across different expert chunk limits would confound the result.

**Three-layer sampler.** [Inputs and latents](proof/step) · [Recorded passes](proof/step/result.json) · [Verifier](audit8-out/step-and-decoder.log). The reference and candidate share randomly initialized adapters and layers 0–2 of 40, with 15,885,838,416 parameters. Only the post implementation is switched. Synthetic conditioning represents 128 text features, a 1024² still and a silent 2 s 896×512 reference. The target is two seconds. The 29,399-row input uses the pinned preparation method and 16 Euler steps in `sampler.denoise`. Each of A, B, B2 and A2 ran 96 post calls and 48 native attention calls. The candidate traces show 114 full tiles and 215 remaining rows per post. Conditioning tensors, initial noise and final audio and video latents match byte for byte. Ten raw array pairs cover the first A and B. Step velocities and reverse-order runs have digests. These traced passes all recorded the same 46,621,560,832-byte allocation peak. They do not measure serving speed.

**Reduced CPU decode.** The same small, randomly initialized TurboVAE and EAR_VAE decode both arms. [FP32](proof/decode) calls the video decoder and host conversion directly. [BF16](audit8-out/bf16) uses the pipeline video decode wrapper. Both use the audio decode wrapper with synthetic statistics. Within each precision, the 25 RGB frames at 896×512, 89,088 stereo FP32 sample frames at 44.1 kHz and separately converted PCM16 match exactly. Cross-precision RGB equality is not expected. Negating input latents changed the outputs. Those controls retain counts. No trained encoder or weights were loaded.

**Mute before playback.** The [A clip](audit8-out/archive/A-diagnostic.mkv) and [B clip](audit8-out/archive/B-diagnostic.mkv) contain diagnostic patterns and noise. The FP32 decode was muxed as FFV1 and float PCM. [Round-trip checks](audit8-out/archive/alignment.json) recover all RGB and audio bytes. Both tracks start at zero. Video lasts 2 s at 12.5 fps. Audio spans 87 hops or 2.020136 s, preserving 888 samples beyond the video duration. Maximum audio packet timestamp error was under 0.481 ms.

The issue's full trained-checkpoint comparison remains open. This study does not establish image or audio quality, process-wide savings during serving, the effect on eight devices, DLO, RainFusion, A2 or A5.
