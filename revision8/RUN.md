# Reproduce the A3 mHC measurements

## Inspect saved pairs

Use the evidence checkout or the extracted Git archive. Start at its root on a little-endian Linux host with Python 3.11 and NumPy 1.26.4. No model or NPU is needed. Allow several GB of free RAM for decompressing the BF16 arrays.

```bash
sha256sum -c SHA256SUMS
cd revision8
python -B verify_evidence.py proof
python -B verify_tails8.py proof/tails --sources .
python -B verify_step_decode8.py . --step proof/step \
  --decode proof/decode --decode audit8-out/bf16 \
  --step-script step8.py --decode-script decode_pair.py
python -B verify_moesp8.py proof --checker ../tests/magi2_a3/check_layers7.py
cmp audit8-out/archive/A-diagnostic.mkv audit8-out/archive/B-diagnostic.mkv
```

The first checker verifies the InferRSI records, sweep, guard checks and short series. It reports warnings for untiled controls. The second recomputes distributions and compares the two complete serialized tensors. The third checks sampler arrays and both CPU decodes. The fourth checks the HCCL block using the pinned layer checker. The FFV1 files include stereo diagnostic noise. Keep playback muted. The [original round trip](audit8-out/archive/alignment.json) checks decoded RGB, audio and timing. The [audit results](audit8-out/status.json) record the six separate cloud commands. Input and velocity digests in the logs are evidence for the recorded calls. They cannot reconstruct arrays that were never saved.

## Re-run on A3

Use a fresh, idle Linux aarch64 allocation with one 910C package exposing two 64 GiB chips. Keep the platform's original `ASCEND_VISIBLE_DEVICES` assignment. The scan requires the process table and both device mappings from `npu-smi`. Driver 25.5.5, CANN 9.0.0, Python 3.11.4, PyTorch 2.7.1+cpu and torch_npu 2.7.1.post4 were used. The [inventory](proof/fixed.json) includes NumPy, pytest, SciPy and Triton packages. The imported Triton version is recorded in [the direct report](proof/direct/result.json). Use einops 0.8.1 for CPU decode. FFmpeg 7.0.2-static was used for lossless packaging. No server, trained weights or media downloads are needed.

Start a new shell at the root of the evidence checkout. The remote in this example needs the candidate and both ancestors. A local clone containing those objects is also suitable. These checkouts replace the private bundle transfer. The worker scripts are already bound to the exact revisions. Keep the workspace path free of spaces for the InferRSI worker command.

```bash
set -eu
work=$(mktemp -d)
cp revision8/*.py revision8/*.sh revision8/PLAN8.md revision8/manifest*.json "$work/"
cp tests/magi2_a3/check_layers7.py "$work/"
cd "$work"
export GIT_TERMINAL_PROMPT=0 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export ASCEND_RT_VISIBLE_DEVICES=0
unset MAGI2_MHC_FUSION MAGI2_DETERMINISTIC MAGI2_NORM_ROPE PYTORCH_NPU_ALLOC_CONF
git init -q head
git -C head fetch --no-tags --depth=4 https://github.com/YZYY95K/vllm-omni.git be787c7feb76b5a502dd6f97bb8d8e5548d9ad37
git -C head checkout --detach be787c7feb76b5a502dd6f97bb8d8e5548d9ad37
git -C head worktree add --detach ../base 03fc5b510e571e8d39646fd071e219aad431ffb5
git init -q rsi
git -C rsi fetch --no-tags --depth=1 https://github.com/InferMatrixLab/InferRSI.git e0cd489babc3dd2e8762049890d53c66e4b3c119
git -C rsi checkout --detach e0cd489babc3dd2e8762049890d53c66e4b3c119
python -B prep7.py
python -B scan8.py
```

The [preparation script](prep7.py) checks the three clean trees, changed paths, parent count, blobs and [29 input hashes](manifest7.json). [scan8.py](scan8.py) verifies the mapping of logical zero and writes the physical ID for InferRSI. Leave other jobs off the allocation. The sampler requires at least 49 GiB free initially and more than 24 GiB after weight allocation.

### Regression test

Run these commands in that workspace. The first two pytest runs are negative controls. Inspect both failures at the same assertion for nine rows. The intentionally broken implementation tiles the mix and hoists the spread out of the loop. A separate CPU trace in [checks.json](checks.json) shows the exact row lists.

```bash
test_opts=(-q -s -p no:cacheprovider --noconftest --tb=short)
if TRIAL_ARM=baseline python -B -m pytest "${test_opts[@]}" test7.py; then exit 1; else test "$?" -eq 1; fi
if TRIAL_ARM=candidate python -B -m pytest "${test_opts[@]}" test_hoist8.py; then exit 1; else test "$?" -eq 1; fi
TRIAL_ARM=candidate python -B -m pytest "${test_opts[@]}" test7.py
```

[Baseline](proof/pytest-baseline.log) and [hoisted spread](proof/pytest-hoist.log) each fail one of two tests. The [candidate](proof/pytest-candidate.log) passes both. The script extracts the committed test body for use on each implementation. The test reduces the threshold and tile size to 9 and 8, with real sizes checked separately. The direct runner below imports the selected repository test with `--noconftest` and the A3 expression. It selected and passed exactly one test. The module already carries A2 and A5 marks. The added test provides the A3 mark and supplies test device names to check selection.

### Post measurements

```bash
python -B scan8.py
bash rsi7.sh plan
bash rsi7.sh run
python -B direct_magi7.py
matrix_rc=0
bash bundle7.sh matrix || matrix_rc=$?
bash bundle7.sh guard
control_rc=0
bash bundle7.sh control || control_rc=$?
printf 'matrix %s, control %s\n' "$matrix_rc" "$control_rc"
python -B verify_evidence.py proof
python -B outputs7.py

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
python -B tails8.py
python -B verify_tails8.py proof/tails --sources .
```

Review any nonzero codes with [the distribution table](metrics.csv) and the verifier output. In the captured run both codes were 1 because untiled controls had increases. The three planned median criteria apply to each eligible tiled size. Report any adverse results, including controls and tail observations. The final probe uses the complete modeling modules under import adapters, the default environment and inference mode. Keep its results separate from the fusion-disabled populations.

### Partial model and decoder checks

```bash
python -B step8.py
mkdir -p audit8-out
OMP_NUM_THREADS=12 python -B decode_pair.py --pairs proof/step --out proof/decode --video-dtype fp32 --sensitivity
OMP_NUM_THREADS=12 python -B decode_pair.py --pairs proof/step --out audit8-out/bf16 --video-dtype bf16 --sensitivity
python -B verify_step_decode8.py . --step proof/step \
  --decode proof/decode --decode audit8-out/bf16 \
  --step-script step8.py --decode-script decode_pair.py
python -B archive_pair8.py proof/decode audit8-out/archive --ffmpeg ffmpeg
```

The timing, precision and scope of these checks are described in [the report](README.md#propagation-beyond-the-operator). The two ranks below use randomized expert weights and HCCL. Hold the chunk limit fixed across arms.

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 python -B -m torch.distributed.run \
  --standalone --nproc-per-node=2 --max-restarts=0 sp_moe7.py \
  --rows 74543 --chunks 32768 --out proof/moesp-74543-32768
python -B verify_moesp8.py proof --checker ./check_layers7.py
```

## Other checks and limitations

- [ARM](proof/arm-quality/result.json) and [x86](checks.json) each report 25 changed-file checks before and after the patch. They cover project scripts, generic hooks, style, typos and mypy targets 3.10–3.13. These used isolated tooling, including an offline wheel cache on ARM. The public evidence includes results and checksums, without private caches or environments.
- [Linux CPU](checks.json) exercised the patch integrated with upstream `5cf4759ef1c5e43ff29b6c1edbf2faf8c1368624`, Python 3.12.3, vLLM 0.36.0+cpu, torch 2.14.0+cpu. The model, attention, edit, pipeline and steps files passed 208/208 on both sides. The NPU module skipped there. Exact commands appear in `linux_x86_cpu.suite.pytest`. A supplementary forced CPU mutation test checks both contractions. No public Buildkite run is claimed.
- CPU dynamic fullgraph probes showed the same recompilation-limit failure at the ninth size with the default cache of eight. Boundary-only and diagnostic runs with the limit raised passed. [T4 checks](checks.json) use the first revision `d7772b0b` with identical model code and the FX eager backend. Both arms matched on six comparisons including the expected limit. T4 has no native BF16. This is a compile compatibility probe only. No Inductor benchmark was run.
- [Run sequence](proof/sequence.log), [original command script](run8.sh), [transfer inventory](INPUTS.sha256) and [MoE pins](manifest_moe32768.json) record provenance. The original launcher used private staging, a Git bundle and wheel caches. Use the commands here for a clean replay. The old staging locations and third-party packages are not distributed. Only the selected JSON records, step and control logs, source files and output pairs are retained. The copy omits device bus addresses, process IDs, environment dumps, generic stream logs and JUnit host metadata. Linux CPU temporary directory names are normalized. All metric and tensor values are unchanged. See [the root checksum list](../SHA256SUMS).
