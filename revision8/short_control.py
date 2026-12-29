"""Cloud-only supplemental A3 mHC post control. No InferRSI verdict or model loading."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import trial_v7 as helper

DEVICE, DT, N = helper.DEVICE, helper.DT, helper.N
torch, torch_npu, require = helper.torch, helper.torch_npu, helper.require
HELPER_PATH = Path(helper.__file__).resolve()
require(HELPER_PATH.parent == HERE, "wrong local worker")
SHAPES = (8191, 257, 4095, 4096, 4097, 8192, 8193)
ORDERS = ("ABBA", "BAAB")
WARM, GROUPS = 4, 32
METRICS = ("device_ms", "wall_ms", "peak_bytes")
ROW_BYTES = 4 * 6144 * 2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)


def synchronize_clean():
    gc.collect()
    N.synchronize()
    N.empty_cache()
    N.synchronize()


def fingerprint(roots):
    return dict(source_sha256={name: sha(root / helper.FILE) for name, root in roots.items()},
                helper_sha256=sha(HELPER_PATH), helper_name=HELPER_PATH.name,
                script_sha256=sha(Path(__file__).resolve()))


def probe(fn, x):
    calls = []
    original = torch.einsum

    def capture(equation, *args, **kwargs):
        if equation == "tij,tjc->tic":
            calls.append(int(args[1].shape[0]))
        return original(equation, *args, **kwargs)

    torch.einsum = capture
    try:
        y = fn(*x)
        N.synchronize()
    finally:
        torch.einsum = original
    return y, calls


def compare(reference, outputs):
    # Each comparison runs after both timing clocks have stopped.
    checks, counts = [], []
    for y in outputs:
        require(y.shape == reference.shape and y.dtype == DT and y.device == DEVICE, "wrong output")
        differences, finite = [], []
        for a, b in zip(reference.split(512), y.split(512), strict=True):
            differences.append(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)))
            finite.append(torch.isfinite(b).all())
        counts.append(torch.stack(differences).sum())
        checks.append(torch.stack(finite).all())
    diff = [int(n) for n in torch.stack(counts).cpu().tolist()]
    ok = [bool(v) for v in torch.stack(checks).cpu().tolist()]
    return dict(differing_elements=diff, finite=ok, passed=all(ok) and not any(diff))


def observe(fn, x, start, stop):
    N.synchronize()
    N.reset_peak_memory_stats()
    live = int(N.memory_allocated())
    reserved = int(N.memory_reserved())
    begin = time.perf_counter_ns()
    start.record()
    y = fn(*x)
    stop.record()
    N.synchronize()
    elapsed_ns = time.perf_counter_ns() - begin
    maximum = int(N.max_memory_allocated())
    ms = float(start.elapsed_time(stop))
    wall = elapsed_ns / 1_000_000
    require(0 < ms < math.inf and wall > 0 and maximum > live, "invalid measurement")
    return y, dict(device_ms=ms, wall_ms=wall, wall_ns=elapsed_ns,
                   wall_minus_event_ms=wall - ms, live_before=live,
                   max_allocated=maximum, peak_bytes=maximum - live)


def window(order, fn, x, versions, reference, start, stop, index, origin):
    # Keep one fixed reference only. Avoid allocator-dependent sizes of placeholders.
    records, differences, finite = [], [], []
    for pos, arm in enumerate(order):
        elapsed = time.perf_counter_ns() - origin
        y, stats = observe(fn[arm], x, start, stop)
        stats.update(position=pos + 1, arm=arm, occurrence=order[:pos + 1].count(arm),
                     elapsed_ns_before=elapsed, inputs_unchanged=tuple(a._version for a in x) == versions)
        records.append(stats)
        outcome = compare(reference, [y])
        del y
        differences.extend(outcome["differing_elements"])
        finite.extend(outcome["finite"])
    check = dict(differing_elements=differences, finite=finite, passed=all(finite) and not any(differences))
    return dict(index=index, order=order, calls=records, check=check)


def quantile_nearest(values, fraction):
    ordered = sorted(values)
    return ordered[math.ceil(fraction * len(ordered)) - 1]


def spread(v):
    return dict(count=len(v), median=median(v), minimum=min(v), p10=quantile_nearest(v, .1),
                p90=quantile_nearest(v, .9), maximum=max(v))


def metric_summary(groups, key):
    calls = [rec for g in groups for rec in g["calls"]]
    by_arm = {s: [r[key] for r in calls if r["arm"] == s] for s in "AB"}
    ma, mb = (median(by_arm[s]) for s in "AB")
    repeats, means, positions = {}, {}, {}
    for s in "AB":
        samples = [[r[key] for r in g["calls"] if r["arm"] == s] for g in groups]
        require(all(len(row) == 2 for row in samples), "unbalanced quartet")
        means[s] = [(x + y) / 2 for x, y in samples]
        signed = [y - x for x, y in samples]
        magnitude = [200 * abs(y - x) / (x + y) for x, y in samples]
        repeats[s + s] = dict(second_minus_first=spread(signed),
                              absolute_symmetric_pct=spread(magnitude))
        positions[s] = [median(r[key] for r in calls if r["arm"] == s and r["position"] == pos)
                        for pos in range(1, 5)]
    reductions = [100 * (1 - b / a) for a, b in zip(means["A"], means["B"], strict=True)]
    result = dict(A=spread(by_arm["A"]), B=spread(by_arm["B"]),
                  reduction_pct=100 * (1 - mb / ma), B_minus_A=mb - ma,
                  combined_medians_nonregression=(mb <= ma),
                  quartet_mean_reduction_pct=spread(reductions),
                  B_wins_by_quartet=sum(r > 0 for r in reductions),
                  ties_by_quartet=sum(r == 0 for r in reductions),
                  repeats=repeats, positions=positions)
    if len(groups) == GROUPS:
        require([g["order"] for g in groups] == [ORDERS[j % 2] for j in range(GROUPS)], "order drift")
        # Each 8-call block puts each arm once at each of the four positions.
        ratios = [100 * (1 - sum(means["B"][j:j + 2]) / sum(means["A"][j:j + 2]))
                  for j in range(0, GROUPS, 2)]
        result.update(balanced_8_call_reduction_pct=spread(ratios),
                      balanced_B_wins=sum(r > 0 for r in ratios), balanced_ties=sum(r == 0 for r in ratios),
                      balanced_reductions=ratios)
    # Restricted order has only two positions per arm, so compute it separately.
    result["by_order"] = {}
    for order in ORDERS:
        rows = [g for g in groups if g["order"] == order]
        values = {s: [[r[key] for r in group["calls"] if r["arm"] == s] for group in rows] for s in "AB"}
        a, b = (median(x for pair in values[s] for x in pair) for s in "AB")
        result["by_order"][order] = dict(A=a, B=b, reduction_pct=100 * (1 - b / a),
            repeat_abs_symmetric_pct={s + s: spread([200 * abs(y - x) / (x + y) for x, y in values[s]])
                                      for s in "AB"})
    return result


def summarize(row):
    groups = row["groups"]
    require(len(groups) == GROUPS and len(row["warmups"]) == WARM, "incomplete windows")
    calls = [r for g in groups for r in g["calls"]]
    require(len(calls) == GROUPS * 4, "missing records")
    summaries = {k: metric_summary(groups, k) for k in METRICS}
    for arm in "AB":
        require(all(summaries[k][arm]["count"] == GROUPS * 2 for k in METRICS), "lost arm")
    row["metrics"] = summaries
    row["live_before"] = spread([r["live_before"] for r in calls])
    row["wall_minus_event_ms"] = {s: spread([r["wall_minus_event_ms"] for r in calls if r["arm"] == s])
                                   for s in "AB"}
    peak = summaries["peak_bytes"]
    row["checks"] = dict(
        exact=row["probe"]["comparison"]["passed"]
        and all(g["check"]["passed"] for g in row["warmups"] + groups),
        input_integrity=row["before"] == row["after"] and all(
            r["inputs_unchanged"] for g in row["warmups"] + groups for r in g["calls"]),
        dispatch=row["probe"]["expected_dispatch"],
        live_before_constant=row["live_before"]["minimum"] == row["live_before"]["maximum"],
        peak_covers_output=all(r["peak_bytes"] >= ROW_BYTES * row["rows"] for r in calls),
        device_nonregression=summaries["device_ms"]["combined_medians_nonregression"],
        wall_nonregression=summaries["wall_ms"]["combined_medians_nonregression"],
        peak_70pct_positive_control=(10 * peak["B"]["median"] <= 3 * peak["A"]["median"]
                                     if row["rows"] >= 8192 else None))
    row["flags"] = [k for k, value in row["checks"].items() if value is False]
    row["status"] = "flagged" if row["flags"] else "clean"


@torch.no_grad()
def measure(row, fn, path):
    rows = row["rows"]
    free, total = map(int, N.mem_get_info())
    needed = 2 * (1 << 30) + rows * (11 * ROW_BYTES + 6144 * 2 + 40)
    row["memory"] = dict(free=free, total=total, reserve_included=needed)
    require(needed <= free <= total, "not enough free HBM for quartet with retained reference")
    x = helper.inputs(rows, row["seed"])
    row["before"] = helper.digest(*x)
    versions = tuple(a._version for a in x)
    reference, seen_a = probe(fn["A"], x)
    other, seen_b = probe(fn["B"], x)
    require(reference.shape == (rows, 4, 6144) and reference.dtype == DT and reference.device == DEVICE,
            "reference output")
    expected_b = [rows] if rows < 8192 else [min(256, rows - i) for i in range(0, rows, 256)]
    row["probe"] = dict(A=seen_a, B=seen_b, comparison=compare(reference, [other]),
                        expected_dispatch=seen_a == [rows] and seen_b == expected_b,
                        reference=helper.digest(reference))
    del other
    start, stop = N.Event(enable_timing=True), N.Event(enable_timing=True)
    start.record()
    stop.record()
    N.synchronize()
    start.elapsed_time(stop)
    save(path, row)
    origin = time.perf_counter_ns()
    for name, count in (("warmups", WARM), ("groups", GROUPS)):
        for j in range(count):
            group = window(ORDERS[j % 2], fn, x, versions, reference, start, stop, j + 1, origin)
            row[name].append(group)
            require(all(r["inputs_unchanged"] for r in group["calls"]), "mutated inputs")
            if (j + 1) % 8 == 0 or j + 1 == count:
                save(path, row)
    row["after"] = helper.digest(*x)
    row["reference_after"] = helper.digest(reference)
    require(row["probe"]["reference"] == row["reference_after"], "reference mutated")
    summarize(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    roots = dict(baseline=args.base.resolve(strict=True), candidate=args.head.resolve(strict=True))
    out = args.out.resolve()
    require(not any(out.is_relative_to(r) for r in roots.values()), "choose output outside both trees")
    pins = fingerprint(roots)
    require(pins["source_sha256"] == helper.PIN and pins["helper_sha256"] == helper.WORKER,
            "source does not match supplied worker")
    require(N.is_available() and N.device_count() == 1, "expected only one accessible NPU")
    N.set_device(0)
    chip = N.get_device_name(0)
    require(chip == "Ascend910_9362" and N.current_device() == 0, "wrong device")
    require(not torch.is_autocast_enabled("npu") and not torch.are_deterministic_algorithms_enabled(),
            "unexpected policy")
    torch.set_num_threads(4)
    os.environ["MAGI2_DETERMINISTIC"] = "0"
    os.environ["MAGI2_MHC_FUSION"] = "0"
    out.mkdir(exist_ok=False, parents=True)
    info = dict(status="running", scope="supplementary mHC post measurements only, no end-to-end model or InferRSI verdict",
                chip=chip, device=str(DEVICE), torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                pins=pins, rows=[], plan=dict(shapes=SHAPES, primary=8191, orders=ORDERS,
                warm_quartets=WARM, measured_quartets=GROUPS, fusion=False, same_input_per_shape=True,
                primary_summary="per-arm medians of all 64 calls, B <= A for each time metric",
                reduction_pct="100*(1-B/A), negative values indicate a regression",
                repeat_abs_pct="200*abs(second-first)/(first+second), descriptive only",
                balanced="16 consecutive ABBA+BAAB blocks, compare each arm's mean",
                quantiles="nearest-rank p10 and p90, conventional even-sample median",
                note="No significance claim. Same-arm repeat scatter does not excuse slowdowns."))
    target = out / "result.json"
    save(target, info)
    fn = {s: helper.get_operator(roots[name], name) for s, name in zip("AB", ("baseline", "candidate"), strict=True)}
    for t in SHAPES:
        path = out / f"rows-{t}.json"
        row = dict(rows=t, seed=156000 + t, status="running", warmups=[], groups=[])
        info["rows"].append(row)
        try:
            synchronize_clean()
            measure(row, fn, path)
        except Exception as exc:
            row.update(status="error", error=str(exc)[:1200], trace=traceback.format_exc()[-2600:])
        save(path, row)
        save(target, info)
        print(t, row["status"], row.get("flags", []), row.get("error", "")[:160], flush=True)
        for key, value in row.get("metrics", {}).items():
            print(key, value["A"]["median"], value["B"]["median"], value["reduction_pct"], flush=True)
        try:
            synchronize_clean()
        except Exception as exc:
            info["cleanup_error"] = str(exc)[:800]
            break
    info["pins_after"] = fingerprint(roots)
    complete = len(info["rows"]) == len(SHAPES) and "cleanup_error" not in info and pins == info["pins_after"]
    complete &= all(r["status"] in ("clean", "flagged") for r in info["rows"])
    info["status"] = ("incomplete" if not complete else
                      "flagged" if any(r["flags"] for r in info["rows"]) else "clean")
    save(target, info)
    print(info["status"], flush=True)
    return {"clean": 0, "flagged": 1, "incomplete": 2}[info["status"]]


if __name__ == "__main__":
    sys.exit(main())
