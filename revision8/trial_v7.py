"""Cloud-only worker for the pinned MAGI-2 mHC post v7, InferRSI run v0.

This worker has no data-replay mode. It requires one actual Ascend910_9362.
It extracts the post operator and its guards, not vLLM-Omni service code.
"""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from statistics import median

# Keep the operator worker on the one NPU exposed by the cloud allocation.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""

import torch
import torch_npu


N = torch.npu
DT = torch.bfloat16
FILE = Path("vllm_omni/diffusion/models/magi2/modeling.py")
PIN = {
    "baseline": "8035a72a1c730c2415927262da84e35b72d36c1714fe45f7f670c3c51de3d236",
    "candidate": "00921bb288cb30b5f3d454aaa218858b5c424c2002d4dde26a589d7bb2390215",
}
ROWS, PAIRS, WARM_SEED, START_SEED = 28420, 12, 97101, 97300
DEVICE = torch.device("npu:0")
WORKER = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def get_operator(root, arm):
    # Only a reviewed LF file can be imported. The source tree selects the arm.
    path = root.resolve(strict=True) / FILE
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == PIN[arm], f"modified {arm} source")
    helpers = {"_optimized_kernels_enabled", "_use_musa_kernels", "_npu_kernels_enabled",
               "_use_npu_kernels", "_use_npu_mhc_kernels", "_use_mhc_kernels", "_mhc_slices"}
    nodes = []
    for node in ast.parse(data).body:
        if isinstance(node, ast.FunctionDef) and node.name in helpers:
            nodes.append(node)
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in {"_XPU_MHC_ROWS", "_A3_MHC_POST_MIN_ROWS", "_A3_MHC_POST_CHUNK_ROWS"}
            for t in node.targets
        ):
            nodes.append(node)
        if isinstance(node, ast.ClassDef) and node.name == "Magi2HyperConnection":
            node.bases = []
            node.body = [f for f in node.body if isinstance(f, ast.FunctionDef) and f.name == "post"]
            require(len(node.body) == 1, "ambiguous post method")
            nodes.append(node)
    # Disable MUSA discovery. NPU fusion is explicitly disabled by the worker.
    ns = dict(torch=torch, os=os, HAS_TRITON=False, __name__="magi_operator")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    require(helpers <= ns.keys(), "incomplete fallback helpers")
    require((ns.get("_A3_MHC_POST_MIN_ROWS"), ns.get("_A3_MHC_POST_CHUNK_ROWS"))
            == ((8192, 256) if arm == "candidate" else (None, None)), "wrong tiling policy")
    probe = torch.empty((1, 4, 6144), device=DEVICE, dtype=DT)
    require(ns["_use_npu_kernels"](probe) and not ns["_use_mhc_kernels"](probe)
            and not ns["_use_npu_mhc_kernels"](probe), "wrong dispatcher")
    return ns["Magi2HyperConnection"].post


def inputs(t, seed, strided=False):
    N.manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, device=DEVICE, dtype=DT)

    residual = rand(t, 4, 6152)[:, :, 4:-4] if strided else rand(t, 4, 6144)
    branch = rand(t, 6152)[:, 3:-5] if strided else rand(t, 6144)
    gate = (2 * torch.sigmoid(rand(t, 4).float())).to(DT)
    mix = torch.softmax(rand(t, 4, 4).float(), -1).to(DT)
    return residual, branch, gate, mix


def digest(*tensors):
    # Full output, including BF16 sign bits. Always outside the timing window.
    h = hashlib.sha256()
    size = 0
    for x in tensors:
        require(x.device == DEVICE and x.dtype == DT, "device or dtype changed")
        for block in x.split(512):
            require(bool(torch.isfinite(block).all().item()), "nonfinite input or output")
            host = block.contiguous().view(torch.uint8).cpu().numpy()
            size += host.nbytes
            h.update(memoryview(host).cast("B"))
    expected = 2 * sum(x.numel() for x in tensors)
    require(size == expected, "incomplete BF16 readback")
    return {"sha256": h.hexdigest(), "bytes": size}


def trial_root(args):
    validation = args.arm == "validation"
    root = args.result.parents[1 if validation else 2]
    lock = json.loads((root / "run.lock.json").read_bytes())
    role_dir = "repo" if args.arm == "baseline" else "candidate_repo"
    require(Path(lock[role_dir]).resolve() == Path.cwd().resolve(), "wrong working tree")
    require(lock["repetitions"] == PAIRS and lock["direction"] == "minimize"
            and lock["metric_key"] == "metrics.peak_bytes" and lock["metric_unit"] == "bytes"
            and lock["min_improvement_pct"] == 70 and lock["backend"] == "ascend"
            and lock["required_trial_checks"] == ["qualified"], "different v0 run spec")
    require(len(lock["device_ids"]) == 1, "expected one allocated device ID")
    require(Path(lock["repo"]).resolve() != Path(lock["candidate_repo"]).resolve(), "one tree")
    if validation:
        require(args.result.parent == root / "validation", "validation path")
        require(args.baseline is not None and args.baseline.resolve() == Path(lock["repo"]).resolve(),
                "wrong independent reference")
    else:
        require(args.result.parent.parent == root / args.arm, "unexpected v0 trial path")
    return root


def inspect_output(x, y):
    require(y.shape == x[0].shape and y.device == DEVICE and y.dtype == DT, "output")
    return digest(y)


def measure(args):
    match = re.fullmatch(r"trial-(\d{3})", args.result.parent.name)
    require(match, "unexpected trial directory")
    index = int(match.group(1))
    require(1 <= index <= PAIRS, "unexpected trial index")
    op = get_operator(Path.cwd(), args.arm)
    x = inputs(ROWS, WARM_SEED)
    cold_input = digest(*x)
    warmup = []
    for _ in range(2):
        y = op(*x)
        N.synchronize()
        warmup.append(inspect_output(x, y))
        del y
    require(warmup[0] == warmup[1] and cold_input == digest(*x), "warmup changed bits")
    del x
    seed = START_SEED + index
    x = inputs(ROWS, seed)
    xhash = digest(*x)
    start, end = N.Event(enable_timing=True), N.Event(enable_timing=True)
    N.synchronize()
    N.reset_peak_memory_stats()
    live = int(N.memory_allocated())
    reserved = int(N.memory_reserved())
    begin = time.perf_counter()
    start.record()
    y = op(*x)
    end.record()
    N.synchronize()
    wall = (time.perf_counter() - begin) * 1000
    maximum = int(N.max_memory_allocated())
    peak = maximum - live
    ms = float(start.elapsed_time(end))
    require(math.isfinite(ms) and math.isfinite(wall) and min(ms, wall, peak) > 0, "metric")
    require(xhash == digest(*x), "input mutated")
    return dict(index=index, seed=seed, source_sha256=PIN[args.arm],
                warmup=dict(seed=WARM_SEED, inputs=cold_input, outputs=warmup),
                inputs=xhash, output=inspect_output(x, y), qualified=True,
                live_before=live, max_allocated=maximum, reserved_before=reserved, max_reserved=int(N.max_memory_reserved()),
                metrics=dict(peak_bytes=peak, device_ms=ms, wall_ms=wall))


def check_bytes(item, size):
    require(item["bytes"] == size and re.fullmatch("[0-9a-f]{64}", item["sha256"]),
            "incomplete tensor digest")


def validate(root, args, env):
    # This v0 manager starts the validation command only after all measurements.
    events = [json.loads(x) for x in (root / "events.jsonl").read_text().splitlines()]
    order = [(ev["trial"], ev["side"]) for ev in events if ev["phase"] == "measurement"]
    expected = [(i, arm) for i in range(1, PAIRS + 1)
                for arm in (("baseline", "candidate") if i % 2 else ("candidate", "baseline"))]
    require(order == expected and events[-1]["phase"] == "quality_validation", "order")
    a = get_operator(args.baseline, "baseline")
    b = get_operator(Path.cwd(), "candidate")
    checked, records = [], {arm: [] for arm in PIN}
    first_warm = None
    in_bytes, out_bytes = ROWS * (4 * 6144 + 6144 + 4 + 16) * 2, ROWS * 4 * 6144 * 2
    for i in range(1, PAIRS + 1):
        for side in PIN:
            directory = root / side / f"trial-{i:03d}"
            r = json.loads((directory / "result.json").read_bytes())
            receipt = json.loads((directory / "execution.json").read_bytes())
            require(r["arm"] == side and r["index"] == i and r["rows"] == ROWS
                    and r["seed"] == START_SEED + i and r["pairs"] == PAIRS
                    and r["source_sha256"] == PIN[side] and r["qualified"] is True
                    and r["environment"] == env, "trial identity mismatch")
            m = r["metrics"]
            require(set(m) == {"peak_bytes", "wall_ms", "device_ms"}
                    and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in m.values())
                    and type(m["peak_bytes"]) is int and m["peak_bytes"] >= out_bytes
                    and r["max_allocated"] - r["live_before"] == m["peak_bytes"], "trial metric")
            require(receipt["status"] == "completed" and receipt["returncode"] == 0
                    and receipt["metric"] == m["peak_bytes"] and receipt["trial_checks"]["qualified"] is True
                    and Path(receipt["result_path"]) == directory / "result.json", "trial receipt")
            check_bytes(r["inputs"], in_bytes)
            check_bytes(r["output"], out_bytes)
            warm = r["warmup"]
            check_bytes(warm["inputs"], in_bytes)
            require(warm["seed"] == WARM_SEED and len(warm["outputs"]) == 2, "warmup")
            for d in warm["outputs"]:
                check_bytes(d, out_bytes)
            if first_warm is None:
                first_warm = warm
            require(warm == first_warm and warm["outputs"][0] == warm["outputs"][1],
                    f"warmup differs in {side} {i}")
            records[side].append(r)
        ra, rb = (records[side][-1] for side in PIN)
        require(ra["inputs"] == rb["inputs"] and ra["output"] == rb["output"],
                f"trial {i} input/output bytes differ")
        checked.append(dict(index=i, seed=ra["seed"], inputs=ra["inputs"], output=ra["output"]))
    require(len({p["inputs"]["sha256"] for p in checked}) == PAIRS, "repeated inputs")
    med = {side: {k: median(r["metrics"][k] for r in arm) for k in arm[0]["metrics"]}
           for side, arm in records.items()}
    before, after = med["baseline"], med["candidate"]
    gates = {"peak_reduction_at_least_70pct": after["peak_bytes"] * 10 <= before["peak_bytes"] * 3,
             "device_median_nonregression": after["device_ms"] <= before["device_ms"],
             "wall_median_nonregression": after["wall_ms"] <= before["wall_ms"]}
    fresh = []
    for j, (rows, variant) in enumerate([(8191, "plain"), (8192, "plain"), (8193, "plain"),
                                         (8193, "strided"), (8193, "broadcast"), (ROWS, "plain")]):
        xs = inputs(rows, 97600 + j, variant == "strided")
        if variant == "broadcast":
            xs = (*xs[:3], xs[3][:, :1])
        key = digest(*xs)
        ya = a(*xs)
        require(digest(*xs) == key, "baseline mutated inputs")
        yb = b(*xs)
        require(digest(*xs) == key, "candidate mutated inputs")
        oa, ob = inspect_output(xs, ya), inspect_output(xs, yb)
        diff = sum(int(torch.count_nonzero(u.view(torch.int16) != v.view(torch.int16)).item())
                   for u, v in zip(ya.split(512), yb.split(512), strict=True))
        require(diff == 0 and oa == ob, f"fresh mismatch at {rows}, {variant}, {diff}")
        fresh.append(dict(rows=rows, variant=variant, differences=diff, seed=97600 + j,
                          inputs=key, baseline=oa, candidate=ob))
        del xs, ya, yb
    return dict(correct=True, paired=checked, warmup=first_warm, fresh=fresh, medians=med,
                peak_reduction_pct=100 * (1 - after["peak_bytes"] / before["peak_bytes"]),
                gates=gates, passed=all(gates.values()))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=(*PIN, "validation"))
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--rows", type=int, choices=(ROWS,), required=True)
    p.add_argument("--pairs", type=int, choices=(PAIRS,), required=True)
    p.add_argument("--worker-sha", required=True)
    args = p.parse_args()
    require(args.worker_sha == WORKER, "fixture changed")
    require(args.result == Path(os.environ["INFERRSI_RESULT_PATH"]), "unexpected result path")
    require(args.result.name == "result.json" and not args.result.exists(), "fresh outputs only")
    root = trial_root(args)
    require(N.is_available() and N.device_count() == 1, "expected one assigned logical NPU")
    N.set_device(0)
    torch.set_num_threads(4)
    os.environ["MAGI2_DETERMINISTIC"] = "0"
    os.environ["MAGI2_MHC_FUSION"] = "0"
    chip = N.get_device_name(0)
    require(chip == "Ascend910_9362" and not torch.is_autocast_enabled("npu"), "wrong target")
    env = dict(chip=chip, device=str(DEVICE), current_npu=N.current_device(),
               torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
               fixture_sha256=WORKER, fusion=False, triton_discovery=False)
    if args.arm == "validation":
        require(args.baseline is not None, "missing baseline")
        record = validate(root, args, env)
    else:
        record = measure(args)
    record.update(arm=args.arm, rows=args.rows, pairs=args.pairs, environment=env)
    with args.result.open("x", encoding="utf8") as out:
        json.dump(record, out, indent=2, allow_nan=False)
    if args.arm == "validation" and not record["passed"]:
        raise SystemExit(f"Failed frozen limits: {record['gates']}")


if __name__ == "__main__":
    main()
