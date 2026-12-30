# Device checks for MAGI-2 post at d82d17eb

The [revised test](https://github.com/YZYY95K/vllm-omni/blob/d82d17ebdf86aa71375aefdb8079eb07d59964ab/tests/diffusion/models/magi2/test_magi2_npu.py#L44-L102) first reads the active NPU name. The A3 decorator adds to the A2 and A5 marks on the module. A marker expression alone cannot tell us which device ran the calculations.

- [One 910B4](a2.json) selected the same node once under each of three marker expressions. All three calls skipped after line 49, before the test could allocate its inputs, call post or change the reported device. This covers a physical A2. No A5 was available.
- [One 910C chip](a3.json) reported `Ascend910_9362`. The A3 expression selected one node, which passed. The first 11 comparisons used the actual name. Three more exercised the aliases and fallback with simulated names. In `pytest_checks`, `expected` comes from the test's arguments. The test itself asserts the observed row counts of both contractions and compares output bytes.
- In a separate check after pytest restored the production settings, [the driver](d82_order.py) traced the actual tiled copies in [post](https://github.com/YZYY95K/vllm-omni/blob/d82d17ebdf86aa71375aefdb8079eb07d59964ab/vllm_omni/diffusion/models/magi2/modeling.py#L1320-L1353). Inputs stayed unchanged. Outputs were finite, and all 1,302,429,696 BF16 elements matched the untiled expression on the same chip.

| Local rows | Tiled copies | Last tile | Differing BF16 elements |
| ---: | ---: | ---: | ---: |
| 8,191 | 0 | Untiled | 0 |
| 8,192 | 32 | 256 | 0 |
| 8,193 | 33 | 1 | 0 |
| 28,420 | 112 | 4 | 0 |

These are instrumented checks with synthetic tensors. The [original measurements](../revision8/README.md) used the same production file at `be787c7f`. This follow-up changes only the NPU test. It adds no timing, peak memory, end-to-end service or trained 483B results.

## Reproduce

Use a fresh Linux environment with its own idle allocation. Both checks use Python 3.11 and the platform's PyTorch NPU extension. The drivers isolate unused imports, turn off third-party pytest plugin autoload and pass `--noconftest`. They do not run the full Buildkite job. The production post function on the A3 comes from the unmodified Git archive.

Run these common steps from this directory. Set `omni` to a local vLLM-Omni checkout containing the reviewed commit and use a new directory for each device.

```sh
omni=/path/to/vllm-omni
head=d82d17ebdf86aa71375aefdb8079eb07d59964ab
casefile=tests/diffusion/models/magi2/test_magi2_npu.py
work=$(mktemp -d)
```

### 910B4

The [probe](a2_guard.py) is the child script from the recorded notebook. The three project files must match the Git objects listed in [the A2 record](a2.json). The stand-ins cover imports that the test will never reach on this device. torch 2.9.0+cpu, torch_npu 2.9.0 and pytest 8.4.2 were used.

```sh
git -C "$omni" -c core.autocrlf=false -c core.eol=lf archive "$head" \
  "$casefile" tests/helpers/mark.py pyproject.toml | tar -x -C "$work"
touch "$work/tests/__init__.py" "$work/tests/helpers/__init__.py"
cp a2_guard.py "$work/probe.py"
(cd "$work" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS='' PYTHONPATH="$work" python3 -B probe.py)
```

### 910C

This run used CANN 9.0.0, npu-smi 25.5.5, torch 2.7.1+cpu, torch_npu 2.7.1.post4, pytest 8.3.2 and Triton 3.2.0. Leave the platform assignment unchanged. The driver checks mapping, health and idle status for a two-chip package and uses logical chip 0 only. It requires more than 20 GiB free for the four additional comparisons.

```sh
archive=magi2-d82d17eb-a3-raw.zip
TZ=UTC-8 git -C "$omni" -c core.autocrlf=false -c core.eol=lf archive \
  --format=zip -o "$work/$archive" "$head" -- "$casefile" tests/helpers/mark.py \
  pyproject.toml vllm_omni/diffusion/models/magi2 vllm_omni/platforms/npu/__init__.py \
  LICENSE tests/__init__.py tests/helpers/__init__.py
cp d82_order.py "$work/"
(cd "$work" && python3 -B d82_order.py)
```

The recorded driver pins the exact ZIP. The command above reproduced the archive SHA-256 with Git 2.48.1.windows.1 using POSIX `TZ=UTC-8` (UTC+8). Differences in ZIP encoding across platforms can cause the archive check to stop before execution. To run only the repository test in a fully installed A3 environment, check out the same commit in a clean worktree and use `python3 -m pytest -q tests/diffusion/models/magi2/test_magi2_npu.py -m "core_model and npu and A3" --run-level core_model`. Check that the node ran and passed.

The [record](a3.json) contains the SHA-256 of the archive, driver and six source files, all input and output digests, and each tile size. The original tensors were not saved. A failed preliminary mapping check assumed that the physical allocation was listed in logical order. The recorded driver sorts the assigned IDs before comparing with this package's mapping. Only the driver changed.
