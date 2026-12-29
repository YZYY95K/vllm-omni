"""Cloud-only A3 operator matrix. Supplemental measurements, not an InferRSI verdict."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from statistics import median

HERE = Path(__file__).resolve().parent
HELPER = "af303ec19bfd498e8ac7c6a0da196a54c476f8237757e1fb7d0fd5453c64b300"
if hashlib.sha256((HERE / "trial_v7.py").read_bytes()).hexdigest() != HELPER:
    raise RuntimeError("trial_v7.py changed")
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
from trial_v7 import DEVICE, DT, FILE, N, PAIRS, PIN, WORKER, digest, get_operator, inputs, require, torch, torch_npu

require(WORKER == HELPER, "unexpected worker module")
ROWS = (4096, 8191, 8192, 8193, 11738, 28420, 76423, 84778, 132781)
GIB = 1 << 30
OUT_ROW = 4 * 6144 * 2
INPUT_ROW = OUT_ROW + 6144 * 2 + (4 + 16) * 2
METRICS = ("peak_bytes", "device_ms", "wall_ms")


def save(path, obj):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    scratch.replace(path)


def cleanup():
    gc.collect()
    N.synchronize()
    N.empty_cache()
    N.synchronize()


def room(t):
    # A may temporarily need three full FP32 stream tensors. Also allow one
    # retained BF16 output from B, all inputs, allocator slack and a reserve.
    free, total = (int(v) for v in N.mem_get_info())
    require(0 <= free <= total and total > 0, "invalid device memory information")
    expected = t * (INPUT_ROW + OUT_ROW + 6 * OUT_ROW)
    needed = expected + max(2 * GIB, expected // 8)
    return dict(free=free, total=total, expected=expected, needed=needed, sufficient=free >= needed)


def guarded(op, x):
    original, chunks = torch.einsum, []

    def observe(equation, *args, **kw):
        if equation == "tij,tjc->tic":
            chunks.append(int(args[1].shape[0]))
        return original(equation, *args, **kw)

    torch.einsum = observe
    try:
        y = op(*x)
        N.synchronize()
    finally:
        torch.einsum = original
    return y, chunks


def compare(a, b, t, full=False):
    for y in (a, b):
        require(y.shape == (t, 4, 6144) and y.dtype == DT and y.device == DEVICE, "output contract")
    counts, flags = [], []
    for lhs, rhs in zip(a.split(1024), b.split(1024), strict=True):
        counts.append(torch.count_nonzero(lhs.view(torch.int16) != rhs.view(torch.int16)))
        flags.append(torch.isfinite(lhs).all() & torch.isfinite(rhs).all())
    diff = int(torch.stack(counts).sum().item())
    finite = bool(torch.stack(flags).all().item())
    check = dict(differing_elements=diff, finite=finite, bitwise_equal=(diff == 0),
                 compared_elements=t * 4 * 6144, output_bytes=t * OUT_ROW)
    if full and finite:
        check["A"], check["B"] = digest(a), digest(b)
        check["hashes_equal"] = check["A"] == check["B"]
    check["passed"] = finite and diff == 0 and check.get("hashes_equal", True)
    return check


def time_op(fn, x, start, stop):
    N.synchronize()
    N.reset_peak_memory_stats()
    live = int(N.memory_allocated())
    reserved = int(N.memory_reserved())
    begin = time.perf_counter()
    start.record()
    y = fn(*x)
    stop.record()
    N.synchronize()
    wall = (time.perf_counter() - begin) * 1000
    maximum = int(N.max_memory_allocated())
    elapsed = float(start.elapsed_time(stop))
    require(0 < elapsed < math.inf and 0 < wall < math.inf and maximum > live, "invalid measurement")
    return y, dict(live_before=live, max_allocated=maximum, reserved_before=reserved, max_reserved=int(N.max_memory_reserved()), peak_bytes=maximum - live,
                   device_ms=elapsed, wall_ms=wall)


def summarize(row):
    pairs = row["pairs"]
    t = row["rows"]
    require(len(pairs) == 12, "incomplete pairs")
    stats = {}
    for m in METRICS:
        a, b = ([p[side][m] for p in pairs] for side in "AB")
        ma, mb = median(a), median(b)
        stats[m] = dict(A=ma, B=mb, reduction_pct=100 * (1 - mb / ma), wins=sum(
            x > y for x, y in zip(a, b, strict=True)), paired_median_A_over_B=median(
            x / y for x, y in zip(a, b, strict=True)),
            AB_median_A_over_B=median(p["A"][m] / p["B"][m] for p in pairs if p["order"] == "AB"),
            BA_median_A_over_B=median(p["A"][m] / p["B"][m] for p in pairs if p["order"] == "BA"))
    peak, event, wall = (stats[m] for m in METRICS)
    gates = dict(expected_dispatch=row["guard"]["matched"],
                 all_warmups_exact=all(w["check"]["passed"] for w in row["warmups"]),
                 all_measured_exact=all(p["check"]["passed"] for p in pairs),
                 inputs_unchanged=row["input_before"] == row["input_after"]
                 and all(p["inputs_unchanged"] for p in pairs),
                 peak_covers_output=all(p[s]["peak_bytes"] >= t * OUT_ROW for p in pairs for s in "AB"),
                 peak_reduction_at_least_70pct=(10 * peak["B"] <= 3 * peak["A"] if t >= 8192 else None),
                 device_nonregression=event["B"] <= event["A"], wall_nonregression=wall["B"] <= wall["A"])
    row.update(medians=stats, gates=gates, failed=[k for k, v in gates.items() if v is False])
    row["status"] = "failed" if row["failed"] else "passed"


@torch.no_grad()
def run_shape(row, fn, file):
    t = row["rows"]
    row["memory"] = room(t)
    save(file, row)
    if not row["memory"]["sufficient"]:
        row.update(status="skipped_memory", reason="insufficient free HBM with safety reserve")
        return
    x = inputs(t, row["seed"])
    versions = tuple(v._version for v in x)
    row["input_before"] = digest(*x)
    require(row["input_before"]["bytes"] == t * INPUT_ROW, "incomplete input")
    require(x[0].is_contiguous(), "expected contiguous residual")
    expected_b = [min(256, t - i) for i in range(0, t, 256)] if t >= 8192 else [t]
    expected = {"A": [t], "B": expected_b}
    seen = {}
    start, stop = N.Event(enable_timing=True), N.Event(enable_timing=True)
    start.record()
    stop.record()
    N.synchronize()
    start.elapsed_time(stop)
    for j, order in enumerate(("AB", "BA")):
        ys = {}
        for side in order:
            if j == 0:
                ys[side], seen[side] = guarded(fn[side], x)
            else:
                ys[side] = fn[side](*x)
                N.synchronize()
            require(tuple(v._version for v in x) == versions, "warmup input mutated")
        row["warmups"].append(dict(order=order, instrumented=(j == 0),
                                   check=compare(ys["A"], ys["B"], t)))
        del ys
        save(file, row)
    row["guard"] = dict(expected=expected, observed=seen, matched=seen == expected)
    save(file, row)
    for j in range(PAIRS):
        order = "AB" if j % 2 == 0 else "BA"
        p = dict(order=order, index=j + 1, seed=row["seed"], inputs_unchanged=True)
        ys = {}
        for side in order:
            ys[side], p[side] = time_op(fn[side], x, start, stop)
            p["inputs_unchanged"] &= tuple(v._version for v in x) == versions
        p["check"] = compare(ys["A"], ys["B"], t, full=(j == 0))
        del ys
        row["pairs"].append(p)
        save(file, row)
        require(p["inputs_unchanged"], "measurement input mutated")
    row["input_after"] = digest(*x)
    summarize(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--head", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    roots = {"baseline": args.base.resolve(strict=True), "candidate": args.head.resolve(strict=True)}
    out = args.out.resolve()
    require(not any(out.is_relative_to(r) for r in roots.values()), "result directory must be outside trees")
    hashes = {arm: hashlib.sha256((r / FILE).read_bytes()).hexdigest() for arm, r in roots.items()}
    require(hashes == PIN, "pinned source files changed")
    require(N.is_available() and N.device_count() == 1, "only one visible NPU is permitted")
    N.set_device(0)
    chip = N.get_device_name(0)
    require(chip == "Ascend910_9362" and N.current_device() == 0, "wrong Ascend device")
    require(not torch.is_autocast_enabled("npu") and not torch.are_deterministic_algorithms_enabled(),
            "unexpected policy")
    torch.set_num_threads(4)
    os.environ["MAGI2_DETERMINISTIC"] = "0"
    os.environ["MAGI2_MHC_FUSION"] = "0"
    out.mkdir(parents=True, exist_ok=False)
    info = dict(status="running", scope="single-process supplementary mHC post, no model weights",
                chip=chip, device=str(DEVICE), torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                source_sha256=hashes, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                helper_sha256=HELPER, policy=dict(fusion=False, min_rows=8192, tile=256,
                peak_gate_pct=70, paired_orders=["AB", "BA"], warmups_per_arm=2, pairs=PAIRS),
                planned_rows=ROWS, seed_rule="one fixed input per shape, seed=125000+rows", rows=[])
    target = out / "result.json"
    save(target, info)
    fn = {s: get_operator(roots[name], name) for s, name in zip("AB", ("baseline", "candidate"), strict=True)}
    for t in ROWS:
        path = out / f"rows-{t}.json"
        row = dict(rows=t, seed=125000 + t, status="running", warmups=[], pairs=[],
                   role="optimized" if t >= 8192 else "unoptimized_control")
        info["rows"].append(row)
        save(target, info)
        try:
            cleanup()
            run_shape(row, fn, path)
        except Exception as exc:
            row.update(status="error", error=str(exc)[:1200], trace=traceback.format_exc()[-2800:])
        save(path, row)
        save(target, info)
        print(t, row["status"], len(row["pairs"]), row.get("failed", []), row.get("error", "")[:120],
              flush=True)
        try:
            cleanup()
        except Exception as exc:
            info["cleanup_error"] = str(exc)[:800]
            break
    info["source_unchanged"] = hashes == {
        arm: hashlib.sha256((r / FILE).read_bytes()).hexdigest() for arm, r in roots.items()}
    info["optimized_passed"] = [r["rows"] for r in info["rows"] if r["rows"] >= 8192 and r["status"] == "passed"]
    info["completed_shapes"] = sum(r["status"] in ("passed", "failed") for r in info["rows"])
    info["remaining_rows"] = ROWS[len(info["rows"]):]
    complete = (info["completed_shapes"] == len(ROWS) and info["source_unchanged"]
                and "cleanup_error" not in info)
    info["status"] = ("incomplete" if not complete else
                      "failed" if any(r["status"] != "passed" for r in info["rows"]) else "passed")
    save(target, info)
    print(info["status"], info["optimized_passed"], flush=True)
    return {"passed": 0, "failed": 1, "incomplete": 2}[info["status"]]


if __name__ == "__main__":
    sys.exit(main())
