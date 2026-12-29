# SPDX-License-Identifier: Apache-2.0
"""Recheck the two pinned MAGI-2 modules under torch.inference_mode on one idle 910C.

From a fresh copy of this directory with base/ and head/ checked out:
python -B replay_post.py --rows 8192 28420 --out proof/inference
Add --sample for the separate, compressible 28420-row output pair.
"""
import argparse
import hashlib
import os
from pathlib import Path
import platform
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from prep7 import A, B, BASE, HEAD, confirm, need

for key in ("MAGI2_DETERMINISTIC", "MAGI2_MHC_FUSION"):
    need(key not in os.environ, f"expected default behavior, found {key}")

import direct_magi7 as dm
import short_control as ctl
from trial_v7 import N, DT, DEVICE, digest, inputs, torch


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sample(functions, out):
    rows, period, seed = 28420, 16, 731209
    N.manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, device=DEVICE, dtype=DT)

    args = (
        normal(rows, 4, period).repeat(1, 1, 6144 // period),
        normal(rows, period).repeat(1, 6144 // period),
        (2 * torch.sigmoid(normal(rows, 4).float())).to(DT),
        normal(rows, 4, 4).float().softmax(-1).to(DT),
    )
    original = digest(*args)
    saved = {}
    for arm, post in functions.items():
        y = post(*args)
        need(y.is_contiguous() and y.shape == args[0].shape and torch.is_inference(y), "sample layout")
        expected = digest(y)
        path = out / f"{arm}.npz"
        with ZipFile(path, "x", compression=ZIP_DEFLATED) as z, z.open("bf16_bits.npy", "w") as raw:
            np.lib.format.write_array_header_1_0(
                raw, {"descr": "<u2", "fortran_order": False, "shape": tuple(y.shape)}
            )
            for chunk in y.split(512):
                raw.write(memoryview(chunk.view(torch.int16).cpu().numpy()).cast("B"))
            del chunk
        del y
        with np.load(path, allow_pickle=False) as z:
            a = z["bf16_bits"]
            need(a.shape == (rows, 4, 6144) and a.dtype == np.dtype("<u2"), "BF16 dump")
            need(hashlib.sha256(memoryview(a).cast("B")).hexdigest() == expected["sha256"], "payload")
            del a
        need(original == digest(*args), "sample mutated")
        saved[arm] = dict(output=expected, file=path.name, sha256=file_hash(path))
    need(saved["A"]["output"] == saved["B"]["output"], "sample mismatch")
    return dict(rows=rows, seed=seed, period=period, input=original, outputs=saved, timed=False)


def measure(functions, rows):
    seed = 971000 + rows
    free, total = map(int, N.mem_get_info())
    need(free > (2 << 30) + rows * 560000, "not enough free memory")
    args = inputs(rows, seed)
    original = digest(*args)
    ref, base_sizes = ctl.probe(functions["A"], args)
    actual, sizes = ctl.probe(functions["B"], args)
    expected = [rows] if rows < 8192 else [min(256, rows - i) for i in range(0, rows, 256)]
    need(base_sizes == [rows] and sizes == expected, "unanticipated dispatch")
    need(ctl.compare(ref, [actual])["passed"], "probe differs")
    del actual
    expected_hash = digest(ref)
    start, stop = N.Event(enable_timing=True), N.Event(enable_timing=True)
    trials = []
    for i in range(14):
        order = "AB" if i % 2 == 0 else "BA"
        pair = dict(order=order, warmup=i < 2)
        for arm in order:
            y, values = ctl.observe(functions[arm], args, start, stop)
            values["max_reserved"] = int(N.max_memory_reserved())
            values["check"] = ctl.compare(ref, [y])
            need(torch.is_inference(y) and values["check"]["passed"], "not finite or changed bits")
            pair[arm] = values
            del y
        trials.append(pair)
    need(original == digest(*args) and expected_hash == digest(ref), "mutated data")
    need(len({p[k]["live_before"] for p in trials[2:] for k in "AB"}) == 1, "unequal live bytes")
    metrics = {}
    for key in ("peak_bytes", "device_ms", "wall_ms", "max_allocated", "max_reserved"):
        a, b = ([p[k][key] for p in trials[2:]] for k in "AB")
        metrics[key] = dict(medians=[median(a), median(b)], ranges=[[min(a), max(a)], [min(b), max(b)]],
                            change_pct=100 * (median(b) / median(a) - 1))
    return dict(rows=rows, seed=seed, free=free, total=total, input=original, output=expected_hash,
                baseline=base_sizes, candidate=sizes, trials=trials, metrics=metrics)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[8192, 28420])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    need(len(set(args.rows)) == len(args.rows) and all(1 <= n <= 84778 for n in args.rows), "rows")
    need(not any(args.out.resolve().is_relative_to(p.resolve()) for p in (A, B)), "outside repo")
    args.out.mkdir(exist_ok=False, parents=True)
    sources = [confirm(A, BASE), confirm(B, HEAD)]
    need(N.is_available() and N.device_count() == 1, "expose one idle 910C")
    N.set_device(0)
    chip = N.get_device_name(0)
    need(chip.lower().startswith(("ascend910_93", "ascend910c")), "A3 only")
    need(not torch.is_autocast_enabled("npu") and not torch.are_deterministic_algorithms_enabled(), "mode")
    torch.set_num_threads(4)
    dm.prepare_imports()
    functions = {k: m.Magi2HyperConnection.post for k, m in zip("AB", dm.load_models(), strict=True)}
    report = dict(git=sources, driver=file_hash(Path(__file__)), modules=dm.record, chip=chip,
                  torch=str(torch.__version__), torch_npu=str(dm.torch_npu.__version__), numpy=np.__version__,
                  python=platform.python_version(), requested=args.rows, status="running", results=[],
                  scope="inference_mode, default dispatch, isolated post, import adapters, no checkpoint")
    path = args.out / "result.json"
    ctl.save(path, report)
    for n in args.rows:
        ctl.synchronize_clean()
        r = measure(functions, n)
        report["results"].append(r)
        ctl.save(path, report)
        print("Inference", n, [round(r["metrics"][key]["change_pct"], 4) for key in ctl.METRICS], flush=True)
    if args.sample:
        ctl.synchronize_clean()
        need(N.mem_get_info()[0] > (16 << 30), "sample memory")
        report["sample"] = sample(functions, args.out)
        print("Saved both BF16 samples", report["sample"]["outputs"]["A"]["output"], flush=True)
    need(sources == [confirm(A, BASE), confirm(B, HEAD)], "source changed")
    report["status"] = "complete"
    ctl.save(path, report)


if __name__ == "__main__":
    main()
