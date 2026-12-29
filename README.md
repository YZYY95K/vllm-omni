# MAGI-2 on Ascend A3 · row-bounded mHC post

On an Ascend 910C, 28,420 local rows took **8.383 → 1.454 GB** of extra allocated memory for one BF16 post call. The returned tensor alone uses 1.397 GB. The two equations still run in FP32. The important difference is how long large temporaries live.

The claim covers the eager MAGI-2 mHC post operation. The results below also show when this matters to one transformer layer. They do not estimate end-to-end production savings.

[Predeclared checks](tests/magi2_a3/FROZEN-v7.md) · [55 measurement records and raw paths](metrics.csv) · [InferRSI records](proof/ir/20261229T101904Z-30304398ba) · [Full-module replays](proof/inference/result.json) · [Two-chip checks](proof/verify-layers7.log) · [Reproduction](#reproduction)

## What changed

A is [vLLM-Omni 03fc5b51](https://github.com/vllm-project/vllm-omni/commit/03fc5b510e571e8d39646fd071e219aad431ffb5). B is the single [candidate d7772b0b](https://github.com/YZYY95K/vllm-omni/commit/d7772b0b182ecf1b31dea7aac290d1748bb3d6fa), tree `342a96c1f1553300ff9d91a3cc995ff514d731b4`. The [upstream tracking issue](https://github.com/vllm-project/vllm-omni/issues/13246) covers other optimizations too.

- For contiguous BF16 streams of shape `[T,4,6144]`, a matching BF16 branch, gate and residual matrix, B writes at most 256 rows at a time into one BF16 output. Neither contraction reduces across rows. It adds the spread in place to the new FP32 mixed tensor, then converts on copy. Inputs are read-only.
- T counts **local rows after padding**. The threshold is 8,192 on devices whose lowercased names start with `ascend910_93` or `ascend910c`. Existing fused paths keep priority. Gradient-enabled calls, autocast, compilation, the deterministic switches and nonmatching shapes stay on existing paths.
- There is no switch for this change. `MAGI2_MHC_FUSION=0` disables the fused kernel, not the new tiling. The primary isolated workload sets this flag to 0 in both arms. Independent checks import the complete modeling modules with both MAGI-2 flags unset. The A5 fused kernel was ineligible on this A3.

## Post measurements

The table gives per-arm medians from 12 measured pairs. A GB is 10⁹ bytes. Peak is the maximum allocated device memory during a call minus live bytes immediately before it, **including the returned tensor**. Device events and synchronized host wall time measure the same call. “Faster” counts pairs with lower B wall time.

| Protocol | Local rows | Extra GB | Device ms | Wall ms | Faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| InferRSI | 28420 | 8.383 → 1.454 | 37.305 → 29.763 | 41.650 → 34.138 | 12/12 |
| matrix | 11738 | 3.462 → 0.634 | 15.486 → 12.574 | 18.264 → 13.279 | 12/12 |
| matrix | 76423 | 22.543 → 3.813 | 100.488 → 80.113 | 103.798 → 81.819 | 12/12 |
| matrix | 132781 | 39.167 → 6.583 | 174.722 → 139.542 | 177.567 → 141.959 | 12/12 |
| inference_mode | 8191 | 2.416 → 2.416 | 10.826 → 10.826 | 11.398 → 11.399 | 9/12 |
| inference_mode | 8192 | 2.416 → 0.459 | 10.824 → 9.353 | 11.396 → 9.921 | 11/12 |
| inference_mode | 9318 | 2.750 → 0.515 | 12.277 → 10.427 | 12.848 → 11.001 | 12/12 |
| inference_mode | 28420 | 8.383 → 1.454 | 37.360 → 30.690 | 37.832 → 31.181 | 12/12 |
| inference_mode | 37272 | 10.994 → 1.889 | 49.021 → 40.014 | 49.460 → 40.438 | 12/12 |
| inference_mode | 84778 | 25.008 → 4.224 | 112.355 → 89.986 | 112.543 → 90.179 | 12/12 |

- **InferRSI** at [e0cd489b](https://github.com/InferMatrixLab/InferRSI/tree/e0cd489babc3dd2e8762049890d53c66e4b3c119) ran an isolated workload based on the pinned method and selectors. Each of 24 child processes used two warmups. Seeds 97301–97312 alternate AB and BA. The 12 measured pairs had matching input hashes, finite outputs and identical output bytes by digest. Six additional pairs checked the implementation directly. The harness recorded 25 source checks. The [original worker](tests/magi2_a3/trial_v7.py) shows the AST extraction and import substitutions.
- At 28,420 rows the primary peak fell **82.66%** (8,383,300,608 → 1,453,529,600 B). Total allocated peak went from 10,130,564,096 to 3,200,793,088 B, reserved from 12,582,912,000 to 4,196,401,152 B. Wall ranges were 41.590–41.670 and 34.044–34.217 ms. The measured peak and both median times met the predeclared criteria.
- **matrix** keeps one input per size and alternates execution order in one process. The first return is held for comparison. **inference_mode** uses both unabridged modules, runtime adapters for unrelated dependencies, default flags, two warmup pairs, 12 alternating pairs and constant live bytes. It releases each result before the next call. Each arm is compared against a held reference. These are separate experiments. Their timings are not pooled.
- Across 20 measured comparisons of the tiled operation at ten distinct sizes, the *median incremental peak minus the BF16 result* was 56,629,760 B (54.01 MiB) on B. Compute this as `peak_bytes - 49152*T`. This includes workspace and allocator rounding. It is an observation on this allocator and stack, not a device-independent bound. On A at 132,781 rows the corresponding excess was 32.641 GB.
- **Variability matters.** The 8,192-row inference run included a slower B call, 11.414842 → 12.312837 ms. The largest A wall time was 11.425192 ms. Both medians fell at every measured tiled size. Below threshold, the 8,191-row matrix wall median rose 5.42%. A separate fixed-live, 64-call-per-arm comparison using imported modules gave −0.0094% at that size. Other short controls also show small positive deltas. See [raw controls](proof/control/result.json) and [AA and AB controls](proof/real-default/summary.json). No guarantee about every call, tail latency or untested sizes follows from these medians.
- The 64-call controls use four warmup quartets and 32 alternating ABBA/BAAB quartets per shape. AA substitutes the original method in both positions. It is shown separately as a repeatability check. The earlier 4,096-row cutover had an adverse wall-time result. That candidate is excluded from these statistics.

## Where the layer peak moves

These are untrained, single-layer experiments with generated BF16 parameters, synthetic latents and prompt features at a single clock. They use the model's input/output adapters, real 910C operations, native score_v2 attention and two-rank HCCL. The harness reuses pinned model code with explicit import and process-group adapters. Each comparison holds weights, input, topology and MoE settings constant. For each of 12 pairs take the larger of the two rank values for each metric, then the median. Each arm gets two warmups.

| Layer and MoE row limit | Global rows | Local padded rows | Extra GB | Wall ms |
| --- | ---: | ---: | ---: | ---: |
| TP2 / SP1 dense | 57903 | 57903 | 20.655 → 14.248 | 1235.750 → 1204.194 |
| TP2 / SP1 dense | 63536 | 63536 | 22.665 → 15.634 | 1415.210 → 1377.495 |
| TP1 / SP2 dense | 57903 | 28952 | 12.825 → 12.825 | 925.624 → 909.975 |
| TP1 / SP2 dense | 63536 | 31768 | 14.072 → 14.072 | 1068.696 → 1050.402 |
| TP1 / SP2 MoE, 16384 | 74543 | 37272 | 13.307 → 10.225 | 1591.253 → 1571.305 |
| TP1 / SP2 MoE, 250000 | 74543 | 37272 | 33.864 → 33.864 | 1545.026 → 1523.688 |

At 63,536 rows TP2 keeps the rows on both ranks. Reducing the post allocation reduced the layer's incremental peak by **31.02%**. SP2 halves the rows. Another part of the dense layer then sets the maximum. The one-chip dense test at 28,420 rows also stayed at 12.581 GB despite lower post allocation ([record](proof/verify-extra.log)).

The 74,543-row cases use layer 2, 4,096 experts, top 8 and a sharded expert bank. At the unchanged default MoE limit of 250,000, each post saved about 9.1 GB per rank yet the layer peak stayed flat. With the existing 16,384 limit on **both** arms, the incremental layer peak fell 23.16% and the peak including weights fell 11.20% (27.524 → 24.442 GB). Median reserved memory did not fall in these MoE comparisons. Changing the MoE limit independently can change video velocity bits. This patch leaves the limit untouched. Compare only A and B within a row.

The 15 dense and MoE cases in [check_layers7.py](tests/magi2_a3/check_layers7.py) reported exact outputs in all 180 measured pairs. The first pair of each case has four raw arrays, A/B video and audio velocities. Other pairs have recorded checks and digests. [Additional one-chip runs](proof/verify-extra.log) include a shorter mHC chain, native and reference attention and replays linked to timed output hashes. None of these arrays is a decoded movie or audio track.

### How the row counts map to requests

- For a 1280×720 request at 25 fps with 128 text rows, no references and eight sequence ranks, 4, 10 and 30 seconds give 11,738, 28,420 and 84,778 local rows. For 10 seconds use `ceil((63*45*80 + 431 + 128) / 8)`. Adding 384,024 reference rows to the 10 or 30 second case yields 76,423 or 132,781. One possible budget has 40,962 image rows, two video grids of 95×56×32 and two audio blocks of 1,291. The 32,068 case is a compact equivalent count. These are operator sizes. Eight-way sharding was not run.
- The two-rank request-shaped grids use 896×512 output, 128 text rows and synthetic features. 57,903 is a 10 s, 12.5 fps case. 63,536 uses 4 s at 25 fps plus a 1024² image and a silent 2 s, 12.5 fps reference at 896×512. 74,543 uses 10 s at 12.5 fps with those same references. SP2 pads the last case to 74,544. SP8 would have 9,318 rows per rank. The 9,318-row operator replay is a separate one-chip experiment.
- No checkpoint, RainFusion, eight-chip serving recipe, DLO, encoding, VAE, sampling trajectory, video quality, throughput, service latency or production OOM boundary was tested. A smaller operation peak need not reduce the maximum of a pipeline.

## Compatibility checks outside the accelerator study

[Check summaries](checks.json) cover two Linux architectures. The same 25 changed-file checks passed on each, with individual hook commands rather than an assertion that every hook in the repository ran. The four mypy jobs used the test scope and skipped imported modules. The x86-64 CPU environment used vLLM 0.36.0+cpu and torch 2.14.0+cpu. The same five MAGI-2 test modules passed before and after (208 per arm, matching test identifiers, including Gloo). The NPU-only file was skipped in that environment. A separate variable-length CPU probe reached PyTorch's recompilation limit with `fullgraph=True` on both A and B. This probe is outside the eager A3 measurements and outside the 208 tests.

A Tesla T4 exercised 40 distinct CUDA compatibility cases using the pinned selector and method bodies, the original Triton kernel and an isolated import adapter. All 40 produced identical bytes A vs B within each mode. The first run skipped two 28,420-row cases at a conservative free-memory guard. A sequential host-readback run covered them at the same seeds and reproduced two 8,192-row anchors. Six of the 40 use fixed-size full-graph capture through an eager FX backend. This says nothing about Inductor code generation or CUDA performance. The T4 lacks native BF16 hardware.

## Reproduction

### Inspect without an NPU

From the root of this evidence tree, use Python 3.11 and NumPy 1.26.4. The second checker decompresses paired BF16 tensors. Allow several GB of free host RAM. The three logs in `proof/verify-*.log` show the original checks.

```bash
sha256sum -c SHA256SUMS
python -B tests/magi2_a3/verify_evidence.py proof
python -B tests/magi2_a3/verify_extra7.py proof
python -B tests/magi2_a3/check_layers7.py proof --add moesp-74543-16384 moesp-74543-default
```

These cover the primary experiment, size sweep, guards, short controls, one-chip chains, dense and MoE layer records. PASS in the last checker means the recorded data are consistent. It makes no claim that every layer peak fell. The primary checker warns about the untiled controls as expected.

Two supplementary collections have separate checks.

1. [Inference mode](proof/inference/result.json) includes the two checkout identities, source digests, input seeds and hashes, per-call comparisons and timings. In each of the six entries, exclude the first two warmup pairs and compare each arm's 12 remaining `check.passed` results to the reference. The medians in `metrics` are computed independently by arm. [A.npz](proof/inference/A.npz) and [B.npz](proof/inference/B.npz) are a separate, untimed, periodic example at 28,420 rows. `cmp proof/inference/{A,B}.npz` in bash compares the complete archives. The uncompressed `bf16_bits` array in each has shape (28420, 4, 6144), little-endian unsigned 16-bit storage and 1,396,899,840 bytes. The sample uses 16 distinct input columns repeated to fill the width. The 8,193-row [raw pair](proof/raw-post) uses 32. The measured inputs themselves are not periodic.
2. [Default settings](proof/real-default/summary.json) indexes 10 AB and six AA cases. Match each `data_sha` with the SHA-256 of `proof/real-default/{pattern}-{t}.json`. Check `checks.exact`, `input_integrity`, `dispatch`, `live_before_constant` and `peak_covers_output`. Use `groups[].calls[]` for the 128 measurements per case. `warmups` is separate. `flags` retains adverse observations.

### Small hardware replay

The capture used Linux aarch64, an idle Ascend 910C (`Ascend910_9362`), driver 25.5.5, CANN 9.0.0, Python 3.11.4, PyTorch 2.7.1+cpu with torch_npu 2.7.1.post4, pytest 8.3.2 and Triton-Ascend. See [library inventory](proof/fixed.json), [allocation](proof/scan.json) and [import adapters](proof/direct/result.json). Hardware operations ran on the NPU. vLLM and vllm-ascend were not installed in that environment. Import adapters cover dependencies outside the operation. They are not an installed inference service.

Use a fresh directory with one idle logical 910C visible. Start from the evidence root in a runtime with the dependencies above. The commands below fetch the two exact revisions. Substitute local repositories containing those commits if desired.

```bash
work=$(mktemp -d)
cp -R tests/magi2_a3/. "$work/"
cd "$work"
git clone --no-checkout https://github.com/YZYY95K/vllm-omni.git head
git -C head checkout --detach d7772b0b182ecf1b31dea7aac290d1748bb3d6fa
git -C head worktree add --detach ../base 03fc5b510e571e8d39646fd071e219aad431ffb5
unset MAGI2_DETERMINISTIC MAGI2_MHC_FUSION
export ASCEND_RT_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
python -B replay_post.py --rows 8192 28420 --out proof/quick --sample
```

The 28,420-row guard requires about 16.83 GiB free. The original six-size invocation below needs over 46 GiB. The scripts create outputs relative to the copied scripts directory. Keep the evidence checkout read-only and give each replay a fresh output path.

```bash
python -B replay_post.py --rows 8191 8192 9318 28420 37272 84778 --out proof/inference --sample
python -B direct_magi7.py
```

`direct_magi7.py` runs the candidate test with actual NPU operations, the hardware selection expression and isolated imports. It uses `--noconftest`. The optional link to the InferRSI validation hashes is checked when those results are present. The separate [baseline](proof/pytest-baseline.log) and [candidate](proof/pytest-candidate.log) runs exercise the same committed regression via `test7.py` with isolated selectors. The baseline should fail its chunk trace. The latter runs are not the Buildkite job.

### Original collection commands

These are an audit trail for the recorded allocation. Some collectors require the exact original cloud mapping of logical 0/1 to physical 8/9, package 4, and check for other jobs. Use only the hardware actually assigned to you. On a different allocation use the small replay above, or port the hardware identity checks to the actual mapping in a separate copy and record the change. Never force those identifiers into an allocation. The single-chip steps and two-chip steps were run serially.

In a separate fresh copy with the two Git checkouts already in place, add the third clean checkout before invoking preparation. `prep7.py` expects all three trees. The older staging fallback references a private workspace and a Git bundle that is unnecessary with these checkouts. The starter shell scripts are retained to document the original sequence. Do not run them against an existing output directory.

```bash
git clone --no-checkout https://github.com/InferMatrixLab/InferRSI.git rsi
git -C rsi checkout --detach e0cd489babc3dd2e8762049890d53c66e4b3c119
export ASCEND_RT_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
unset MAGI2_DETERMINISTIC MAGI2_MHC_FUSION
python -B prep7.py
python -B scan7.py
bash rsi7.sh plan
bash bundle7.sh tests
bash rsi7.sh run
bash bundle7.sh more
python -B direct_magi7.py
python -B full_default7.py
```

The primary workload uses mode `code`, scenario `magi2.mhc_post_bf16`, 12 repetitions, metric `metrics.peak_bytes`, minimum 70% improvement and a required `qualified` check. See [commands and pins](tests/magi2_a3/rsi7.sh). [bundle7.sh](tests/magi2_a3/bundle7.sh) lists the one-process matrix, dispatch controls, short controls, chains and output capture. The following are the additional layer invocations, grouped by device count. Use the output paths below in preference to abbreviated script examples.

```bash
for n in 11738 28420 32068
do
  MAGI2_NATIVE_T=$n python -B native_long7.py --device npu --cases native --pairs 12 --out-dir "proof/long-$n"
done
MAGI2_NATIVE_T=32068 python -B save_long7.py --case native --runs proof/long-32068 --out proof/velocity-32068
python -B moe_single7.py --rows 11738 --out proof/moe-small
python -B moe_single7.py --rows 28420 --chunks 250000 16384 --out proof/moe-long

export ASCEND_RT_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2
run_pair() {
  python -B -m torch.distributed.run --standalone --nproc-per-node=2 --max-restarts=0 "$@"
}
run_pair tp2_layer.py --driver native_long7.py --driver-sha256 0a6d2479da86c76a8401e6544e85008e30512e3b42156d0a0b54bb273f0d71e0 --rows 11738 28420 32068 --out proof/tp2
run_pair sp1_shapes7.py --rows 57903 63536 --out proof/tp2-shapes7
run_pair ulysses2_7.py --rows 16382 16383 16384 57903 63536 --out proof/sp2
run_pair sp_moe7.py --rows 74543 --chunks 16384 --out proof/moesp-74543-16384
run_pair sp_moe7.py --rows 74543 --out proof/moesp-74543-default
```

### Provenance

[SHA256SUMS](SHA256SUMS) covers the published files other than itself. `proof/fixed.json` records the initial collection manifest including two transport files omitted here. `tests/magi2_a3/manifest7.json` covers the 24 retained files from that stage and seven later scripts. The individual script bytes are preserved. Process IDs and process-group IDs were removed from 25 InferRSI execution records and bus addresses were removed from the device inventory. The measurement values and comparison results are unchanged. Private environment dumps, source bundles and exploratory smoke outputs are excluded.

The scripts include attributed excerpts of vLLM-Omni and SandAI sources. See [LICENSE](LICENSE), [MAGI-LICENSE](MAGI-LICENSE) and [NOTICE](NOTICE). No model weights or user media are included. OpenAI Codex helped prepare the patch, experiments, verification scripts and report.
