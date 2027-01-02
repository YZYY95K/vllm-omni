# MAGI-2 mHC post fallback on Ascend 910B2C

[PR #13339](https://github.com/vllm-project/vllm-omni/pull/13339) keeps the untiled operation on A2. This checks that behavior on an actual 910B2C. The [Ascend 910C measurements](../post-merge/README.md) cover the tiled path separately.

**Result.** All ten dispatch pairs took the untiled path with bitwise-equal outputs. The extra allocated bytes matched at five lengths. Synchronized single-call device medians rose by 33–43 µs at and above 8,192 rows. Wall time was more variable. These results do not establish zero overhead on A2.

- A uses [988fd0d9](https://github.com/vllm-project/vllm-omni/commit/988fd0d986a03cef800f85d28f768824c781265b). B uses [abcf483f](https://github.com/YZYY95K/vllm-omni/commit/abcf483fc84e87ab4db29ca1a8167c593397d569). Each driver checks the two source archives, modeling blobs and post methods.
- The workload uses synthetic BF16 operands, four streams, width 6,144, one device, eager inference and default dispatch. No service, trained weights, A3 override, video-quality claim or eight-device test. Unused imports are isolated. Each record lists the adapters.
- The host had other work. The correctness run allowed sharing. For timing, the drivers required an idle NPU at the start and sampled the process count and free memory between groups. Samples cannot exclude transient contention or identify CPU interference. Three timing attempts that stopped at a resource check are excluded. The first correctness launcher stopped while parsing device status, before any comparison.

## Selection and broadcasting

[Driver](shared_check_2.py) · [Ten input and output records](a2-checks.json)

The head's NPU selection test passed. The A3 case was selected by the module's A2 marks and skipped on the real device name. The targeted pytest run used `--noconftest` and deselected 23 other cases.

The head reached lines 1389–1390 in all ten pairs. Regular inputs covered 17, 8,191, 8,192 and 8,193 rows. At 17 and 8,193 rows we also tested a single branch row, a strided residual matrix with one destination stream, and a branch that shares storage with the first stream. Across all pairs, each arm produced 1,209,704,448 BF16 values. All were finite, with zero differing bits and unchanged input digests.

## Single calls

[Driver](timed_a2.py) · [Raw samples](a2timed.json) · [All series in microseconds](paired-window.csv)

A separate invocation for each arm measured peak allocated bytes above the live inputs with the return included. Each length used one shared input. Two warm-up and eight measured quartets alternated ABBA and BAAB, giving 16 measured calls per arm. Each call had a device event pair and a synchronized wall interval. Comparisons and input generation were outside the interval. All 200 warm-up and measured outputs matched the reference bitwise. P95 uses linear interpolation. Changes in this table are B relative to A.

| Rows | Extra GB, both | Device P50 (ms) | Device P95 (ms) | Device P50 change | Wall P50 change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,191 | 2.4164 | 9.3606 → 9.3572 | 9.4321 → 9.4329 | -0.036% | 0.067% |
| 8,192 | 2.4164 | 9.3303 → 9.3737 | 9.3915 → 9.4454 | 0.465% | 1.037% |
| 8,193 | 2.4167 | 9.3363 → 9.3696 | 9.4026 → 9.4032 | 0.356% | 0.309% |
| 12,132 | 3.5806 | 13.8435 → 13.8800 | 13.8634 → 13.9647 | 0.264% | 0.409% |
| 28,420 | 8.3833 | 32.2195 → 32.2596 | 32.2536 → 32.3134 | 0.125% | 0.006% |

## Controls and repeated calls

[Control driver](control_a2.py) · [Raw controls](a2control.json) · [Chain driver](burst_a2.py) · [First window](a2burst.json) · [Second window](a2burst2.json)

C calls exactly the same function as A. The separate diagnostic D runs B's bytecode with its direct device-name getter cached at the actual device name. D gave no consistent reduction and is excluded from the comparisons below. Each length used four warm-up quartets and eight measured blocks of four quartets. Each arm occupied each position once per block. All 576 control outputs matched, including warm-ups.

The table uses the median of the pooled A and C samples as the reference. At 8,193 rows B's mean wall time exceeded the pooled control mean in all eight control blocks. The size of the wall difference varied in the other experiments. No single cause is established.

| 8,193 rows | Reference device µs | B device µs | Device change | Reference wall µs | B wall µs | Wall change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four arms | 9,306.37 | 9,335.78 | 0.316% | 9,509.52 | 10,000.50 | 5.163% |
| Eight calls, window 1 | 9,197.00 | 9,203.34 | 0.069% | 12,121.78 | 12,485.66 | 3.002% |
| Eight calls, window 2 | 9,236.15 | 9,241.00 | 0.053% | 9,246.98 | 9,251.81 | 0.052% |

Each chain feeds the previous result back as the next stream input, without an intermediate synchronization. Each block uses all six orders of A, B and C. Each window used one warm-up and four measured blocks at each of 8,191, 8,193 and 12,132 rows. Per-call intervals divide the chain interval by eight. Only the final result of each chain was compared. Both windows matched for all 270 chains each, with the same inputs reused.

## Reproduce

Linux, one visible Ascend910B2C (64 GiB), CANN 9.2.1, npu-smi 25.3.rc1, Python 3.12.16, torch 2.10.0+cpu, torch-npu 2.10.0.post7, Triton 3.6.0 and pytest 8.4.2. The drivers use torch-npu to execute on the NPU.

Start in this directory. Use the two Git archive commands under [Reproduce](../post-merge/README.md#reproduce) through the creation of `base-988fd0d9-lf.zip`. Keep the resulting `work` directory and both ZIP files. Check them against [the original digests](../post-merge/payload.json). Run the commands below on a matching device with those two archives in the work directory. Each process writes a new directory containing `result.json`. Use a separate time window for the final repeat.

```sh
sha256sum -c SHA256SUMS
cp shared_check_2.py timed_a2.py control_a2.py burst_a2.py "$work/"
cd "$work"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
python -B -u shared_check_2.py
python -B -u timed_a2.py
python -B -u control_a2.py
python -B -u burst_a2.py
# Later, on the same setup
python -B -u burst_a2.py
```

The CSV excludes warm-ups from medians. Positive block counts refer to B's mean exceeding the pooled control mean within the same block in the four-arm run. The JSON records retain the raw samples. Only temporary directory prefixes in two pytest skip messages were removed. OpenAI Codex helped with the drivers, validation and report.
