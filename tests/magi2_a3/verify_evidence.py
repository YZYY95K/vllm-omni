#!/usr/bin/env python3
"""Recompute MAGI-2 mHC post v7 gates from proof/, its parent, or the run ZIP.

Python 3.10+, no dependencies. This checks recorded hashes, comparisons and
measurements. It cannot remeasure a device or reconstruct tensors from hashes.
Exit 0: optimized cases met their gates (see WARN for untiled controls).
Exit 1: a gate failed on an optimized shape. Exit 2: invalid or incomplete proof.
"""
import argparse
import json
import math
import re
import sys
import zipfile
from pathlib import Path
from statistics import median

BASE = "03fc5b510e571e8d39646fd071e219aad431ffb5"
HEAD = "d7772b0b182ecf1b31dea7aac290d1748bb3d6fa"
SOURCE = {
    "baseline": "8035a72a1c730c2415927262da84e35b72d36c1714fe45f7f670c3c51de3d236",
    "candidate": "00921bb288cb30b5f3d454aaa218858b5c424c2002d4dde26a589d7bb2390215",
}
WORKER = "af303ec19bfd498e8ac7c6a0da196a54c476f8237757e1fb7d0fd5453c64b300"
MATRIX = "e95aad8dab0dca44ff6ccc336edf08a6f9c16ccb5a1b515e316d20e4dbce06fe"
GUARD = "6bec85defcb8c54b8e53282f2c58b8a2d4e9b474f7adcc8b487d601777dcf7d9"
CONTROL = "8e626c621fa1e218511f6998f505e3cdc283c8d9b79c9bf0dc78c4e2b19dce2e"
CHIP = "Ascend910_9362"
ROWS = [4096, 8191, 8192, 8193, 11738, 28420, 76423, 84778, 132781]
METRICS = ("peak_bytes", "device_ms", "wall_ms")
IN_BYTES, OUT_BYTES = 2 * (5 * 6144 + 20), 2 * 4 * 6144


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check(obj, where, **fields):
    for k, expected in fields.items():
        seen = obj[k]
        require(seen == expected and isinstance(seen, bool) == isinstance(expected, bool),
                f"{where}: {k} differs from expected value")


def read(path):
    return json.loads(path.read_bytes())


def digest(item, size):
    check(item, "BF16 digest", bytes=size)
    require(re.fullmatch("[a-f0-9]{64}", item["sha256"]), "invalid tensor SHA-256")


def chunks(n):
    return [min(256, n - i) for i in range(0, n, 256)] if n >= 8192 else [n]


def metrics(record, n):
    m = record.get("metrics", record)
    for key in METRICS:
        v = m[key]
        require(type(v) in (int, float) and 0 < v < math.inf, f"{n}: invalid {key}")
    live, high = record["live_before"], record["max_allocated"]
    require(all(type(v) is int for v in (high, live, m["peak_bytes"])) and live >= 0
            and high - live == m["peak_bytes"] >= n * OUT_BYTES, f"{n}: inconsistent peak")
    return m


def report(label, n, a, b):
    require(len(a) == len(b) == (64 if label == "quartets" else 12), f"{label}: missing samples")
    ma, mb = ({k: median(r[k] for r in arm) for k in METRICS} for arm in (a, b))
    reduction = 100 * (1 - mb["peak_bytes"] / ma["peak_bytes"])
    gates = {"peak": 10 * mb["peak_bytes"] <= 3 * ma["peak_bytes"] if n >= 8192 else None,
             "device": mb["device_ms"] <= ma["device_ms"], "wall": mb["wall_ms"] <= ma["wall_ms"]}
    bad = [k for k, v in gates.items() if v is False]
    state = ("FAIL" if n >= 8192 else "WARN") if bad else "OK"
    print(f"{state:4} {label:9} {n:6} {len(a):2} per arm   "
          f'{ma["peak_bytes"]:.0f} -> {mb["peak_bytes"]:.0f} B ({reduction:+.2f}% saved)   '
          f'device {ma["device_ms"]:.5f} -> {mb["device_ms"]:.5f} ms '
          f'({100 * (mb["device_ms"] / ma["device_ms"] - 1):+.2f}%)   '
          f'wall {ma["wall_ms"]:.5f} -> {mb["wall_ms"]:.5f} ms '
          f'({100 * (mb["wall_ms"] / ma["wall_ms"] - 1):+.2f}%)'
          + ("   untiled control" if n < 8192 else "") + ("   " + ", ".join(bad) if bad else ""))
    return ma, mb, gates, state


def primary(ir, runtime, physical):
    lock = read(ir / "run.lock.json")
    contract = dict(metric_key="metrics.peak_bytes", metric_unit="bytes", direction="minimize",
                    min_improvement_pct=70, required_trial_checks=["qualified"],
                    comparison_scope="isolated_mhc_post_allocated_including_result")
    check(lock, "run", **contract, backend="ascend", repetitions=12, device_ids=[physical],
          workload_id=f"magi2-v7-bf16-4x6144-28420-12-{WORKER}")
    repos = read(ir / "repositories.lock.json")
    require(repos == read(ir / "repositories.final.json"), "changed source snapshots")
    for side, rev, repo in (("baseline", BASE, "repo"), ("candidate", HEAD, "candidate_repo")):
        check(repos[side], side, head=rev, available=True, dirty=False, path=lock[repo])
    events = [json.loads(line) for line in (ir / "events.jsonl").read_bytes().splitlines()]
    order = [(i, side) for i in range(1, 13) for side in (SOURCE if i % 2 else reversed(SOURCE))]
    require([e["phase"] for e in events] == ["source_snapshot"] + ["measurement"] * 24
            + ["quality_validation", "complete"], "InferRSI phases")
    require([(e["trial"], e["side"]) for e in events if e["phase"] == "measurement"] == order, "InferRSI order")
    sources = read(ir / "source_checks.json")
    require(len(sources) == 25, "expected 25 source checks")
    for side in SOURCE:
        trials = {d.name for d in (ir / side).iterdir() if d.is_dir()}
        require(trials == {f"trial-{j:03d}" for j in range(1, 13)}, f"{side}: unexpected trial set")
    expected_env = dict(runtime, current_npu=0, fixture_sha256=WORKER, fusion=False, triton_discovery=False)
    records = {s: [] for s in SOURCE}
    for (i, arm), source in zip(order + [(0, "validation")], sources, strict=True):
        side = arm if i else "candidate"
        path = f"{arm}/trial-{i:03d}" if i else arm
        d = ir / path
        result, run = read(d / "result.json"), read(d / "execution.json")
        require(read(d / "source.json") == source and source["path"].endswith("/" + path), path)
        check(source, path, side=side, before=repos[side], after=repos[side])
        check(result, path, arm=arm, environment=expected_env, rows=28420, pairs=12)
        expected_argv = [run["result_path"] if s == "{result}" else s for s in lock[arm + "_command"]]
        check(run, path, result_path=source["path"] + "/result.json",
              cwd=repos[side]["path"], argv=expected_argv)
        require(run["argv"][3:11] == ["--worker-sha", WORKER, "--rows", "28420", "--pairs", "12",
                                      "--result", run["result_path"]], "unexpected driver")
        if not i:
            v, vr = result, run
            break
        check(run, path, status="completed", returncode=0, trial_checks={"qualified": True},
              metric=metrics(result, 28420)["peak_bytes"])
        check(result, path, index=i, seed=97300 + i, qualified=True, source_sha256=SOURCE[side])
        records[side].append(result)

    warm = v["warmup"]
    digest(warm["inputs"], 28420 * IN_BYTES)
    check(warm, "warmup", seed=97101)
    require(len(warm["outputs"]) == 2 and warm["outputs"][0] == warm["outputs"][1], "warmup mismatch")
    digest(warm["outputs"][0], 28420 * OUT_BYTES)
    pairs = []
    for a, b in zip(*records.values(), strict=True):
        digest(a["inputs"], 28420 * IN_BYTES)
        digest(a["output"], 28420 * OUT_BYTES)
        pair = {k: a[k] for k in ("index", "seed", "inputs", "output")}
        check(b, f'pair {a["index"]}', **pair)
        require(a["warmup"] == b["warmup"] == warm, "warmup drift")
        pairs.append(pair)
    check(v, "validation", paired=pairs, correct=True)
    fresh = [(8191, "plain"), (8192, "plain"), (8193, "plain"), (8193, "strided"),
             (8193, "broadcast"), (28420, "plain")]
    for j, ((n, kind), f) in enumerate(zip(fresh, v["fresh"], strict=True)):
        check(f, "fresh", rows=n, variant=kind, seed=97600 + j, differences=0, candidate=f["baseline"])
        digest(f["inputs"], n * (IN_BYTES - (24 if kind == "broadcast" else 0)))
        digest(f["baseline"], n * OUT_BYTES)
    digests = [r["inputs"]["sha256"] for r in pairs + v["fresh"] + [warm]]
    require(len(set(digests)) == 19, "seed reuse across trials, warmup or validation")
    print("12 alternating seed pairs, two warmups per arm, six fresh comparisons, 25 source checks verified.")
    a, b, gates, state = report("InferRSI", 28420, *[[r["metrics"] for r in rs] for rs in records.values()])
    pct = 100 * (1 - b["peak_bytes"] / a["peak_bytes"])
    check(v, "validation", medians=dict(baseline=a, candidate=b), peak_reduction_pct=pct,
          gates=dict(peak_reduction_at_least_70pct=gates["peak"], device_median_nonregression=gates["device"],
                     wall_median_nonregression=gates["wall"]), passed=state == "OK")
    if state == "FAIL":
        return state
    check(vr, "validation receipt", status="completed", returncode=0)
    evaluation = read(ir / "evaluation.json")
    check(evaluation, "evaluation", **contract, verdict="PASS")
    check(evaluation["source_integrity"], "source integrity", verified=True, command_checks=25)
    require(math.isclose(evaluation["improvement_pct"], pct, abs_tol=1e-10), "InferRSI improvement")
    for side, rs in records.items():
        peaks = [r["metrics"]["peak_bytes"] for r in rs]
        check(evaluation[side], side, values=peaks, median=median(peaks), min=min(peaks),
              max=max(peaks), excluded_trials=0)
    for obj in (read(ir / "status.json"), events[-1]):
        check(obj, "InferRSI final state", verdict="PASS", state="completed", phase="complete")
    return state


def matrix_row(row, n, default=False):
    where = f"matrix {n}"
    seed = 125000 + n
    expected = dict(A=[n], B=chunks(n))
    check(row, where, rows=n, seed=seed, input_after=row["input_before"])
    check(row["guard"], where, expected=expected, observed=expected, matched=True)
    digest(row["input_before"], n * IN_BYTES)
    require(len(row["warmups"]) == 2 and len(row["pairs"]) == 12, where + " incomplete")
    for j, p in enumerate(row["warmups"] + row["pairs"]):
        check(p, where, order="BA" if j % 2 else "AB")
        c = p["check"]
        check(c, where, finite=True, bitwise_equal=True, passed=True, differing_elements=0,
              compared_elements=n * 4 * 6144, output_bytes=n * OUT_BYTES)
        if j < 2:
            check(p, where, instrumented=j == 0)
        else:
            check(p, where, index=j - 1, seed=seed, inputs_unchanged=True)
            if j == 2 or "A" in c or "B" in c:
                digest(c["A"], n * OUT_BYTES)
                check(c, where, B=c["A"], hashes_equal=True)
    aa, bb = ([metrics(p[s], n) for p in row["pairs"]] for s in "AB")
    a, b, gates, state = report("default" if default else "matrix", n, aa, bb)
    for k in METRICS:
        ratios = [x[k] / y[k] for x, y in zip(aa, bb, strict=True)]
        check(row["medians"][k], where + " " + k, A=a[k], B=b[k], reduction_pct=100 * (1 - b[k] / a[k]),
              wins=sum(r > 1 for r in ratios), paired_median_A_over_B=median(ratios),
              AB_median_A_over_B=median(ratios[::2]), BA_median_A_over_B=median(ratios[1::2]))
    expected_gates = dict(expected_dispatch=True, all_warmups_exact=True, all_measured_exact=True,
                          inputs_unchanged=True, peak_covers_output=True,
                          peak_reduction_at_least_70pct=gates["peak"],
                          device_nonregression=gates["device"], wall_nonregression=gates["wall"])
    check(row, where, gates=expected_gates, failed=[k for k, v in expected_gates.items() if v is False],
          status="passed" if state == "OK" else "failed")
    return state


def matrix(root, runtime):
    doc = read(root / "result.json")
    check(doc, "matrix", **runtime, source_sha256=SOURCE, script_sha256=MATRIX, helper_sha256=WORKER,
          source_unchanged=True, planned_rows=ROWS, completed_shapes=len(ROWS), remaining_rows=[])
    check(doc["policy"], "matrix policy", fusion=False, min_rows=8192, tile=256, peak_gate_pct=70,
          warmups_per_arm=2, paired_orders=["AB", "BA"], pairs=12)
    states = {}
    for n, r in zip(ROWS, doc["rows"], strict=True):
        require(read(root / f"rows-{n}.json") == r, f"{n}: matrix copies differ")
        states[n] = matrix_row(r, n)
    check(doc, "matrix summary", status="passed" if set(states.values()) == {"OK"} else "failed",
          optimized_passed=[n for n in ROWS if n >= 8192 and states[n] == "OK"])
    return list(states.values())


def dispatch(root):
    state = matrix_row(read(root / "rows-32068.json"), 32068, default=True)
    audit = read(root / "audit.json")
    check(audit, "default", chip=CHIP, status="complete", passed=state == "OK",
          moderate="passed" if state == "OK" else "failed")
    check(audit["guard"], "default", is_a5=False, device_name=CHIP)
    for s in "AB":
        check(audit["guard"][s], s, kernel_enabled=True, fused=False, supported=False)
    names = ("inference noncontig-out strided-gates broadcast broadcast-gate residual-stride fp32-out "
             "fp32-mix deterministic-env deterministic-torch grad-mode autocast short empty one signed-zero")
    for j, (name, test) in enumerate(zip(names.split(), audit["tests"], strict=True)):
        n = {"short": 8191, "empty": 0, "one": 1}.get(name, 8193)
        tiled = name in ("inference", "noncontig-out", "strided-gates", "signed-zero")
        check(test, name, mode=name, seed=33100 + j, t=n, tiled=tiled, exact=True, ok=True,
              A=[n], B=chunks(n) if tiled else [n], shape=[n, 4, 6144], dtype="torch.bfloat16")
    print("16 default dispatch and byte-equality probes verified.")
    return state


def quartets(root, runtime):
    doc = read(root / "result.json")
    check(doc, "quartets", **runtime, pins_after=doc["pins"])
    check(doc["pins"], "quartets", source_sha256=SOURCE, script_sha256=CONTROL, helper_sha256=WORKER)
    lengths = [8191, 257, 4095, 4096, 4097, 8192, 8193]
    check(doc["plan"], "quartet plan", shapes=lengths, orders=["ABBA", "BAAB"], primary=8191,
          warm_quartets=4, measured_quartets=32, fusion=False, same_input_per_shape=True)
    states = []
    for n, r in zip(lengths, doc["rows"], strict=True):
        where = f"quartets {n}"
        require(read(root / f"rows-{n}.json") == r, where + " copies differ")
        check(r, where, rows=n, seed=156000 + n, after=r["before"], reference_after=r["probe"]["reference"])
        digest(r["before"], n * IN_BYTES)
        digest(r["reference_after"], n * OUT_BYTES)
        check(r["probe"], where, A=[n], B=chunks(n), expected_dispatch=True)
        check(r["probe"]["comparison"], where, differing_elements=[0], finite=[True], passed=True)
        samples = {"A": [], "B": []}
        for key, count in (("warmups", 4), ("groups", 32)):
            require(len(r[key]) == count, where + " incomplete " + key)
            for j, g in enumerate(r[key]):
                order = "BAAB" if j % 2 else "ABBA"
                check(g, where, order=order, index=j + 1)
                check(g["check"], where, differing_elements=[0] * 4, finite=[True] * 4, passed=True)
                for pos, (s, call) in enumerate(zip(order, g["calls"], strict=True), 1):
                    check(call, where, position=pos, arm=s, occurrence=order[:pos].count(s),
                          inputs_unchanged=True, wall_ms=call["wall_ns"] / 1_000_000)
                    metrics(call, n)
                    if key == "groups":
                        samples[s].append(call)
        a, b, gates, state = report("quartets", n, *samples.values())
        for k in METRICS:
            summary = r["metrics"][k]
            check(summary["A"], where, count=64, median=a[k])
            check(summary["B"], where, count=64, median=b[k])
            check(summary, where, reduction_pct=100 * (1 - b[k] / a[k]),
                  combined_medians_nonregression=b[k] <= a[k])
        live = {x["live_before"] for side in samples.values() for x in side}
        checks = dict(exact=True, input_integrity=True, dispatch=True, live_before_constant=len(live) == 1,
                      peak_covers_output=True, device_nonregression=gates["device"],
                      wall_nonregression=gates["wall"], peak_70pct_positive_control=gates["peak"])
        flags = [k for k, v in checks.items() if v is False]
        check(r, where, checks=checks, flags=flags, status="flagged" if flags else "clean")
        require(len(live) == 1, where + " live allocation changed")
        states.append(state)
    check(doc, "quartet summary", status="clean" if set(states) == {"OK"} else "flagged")
    return states


def verify(root):
    if (root / "proof").is_dir():
        root = root / "proof"
    fixed = read(root / "fixed.json")
    checks = {
        "base": (BASE, "8e8be20a6e52aa30bb6f56291569835095d0937f"),
        "head": (HEAD, "342a96c1f1553300ff9d91a3cc995ff514d731b4"),
        "rsi": ("e0cd489babc3dd2e8762049890d53c66e4b3c119", "0552799be2b6777cd16cbc0546fbeb55d2426b60"),
    }
    require(len(fixed["git"]) == 3 and {g["dir"] for g in fixed["git"]} == checks.keys(), "trees")
    for g in fixed["git"]:
        rev, tree = checks[g["dir"]]
        check(g, g["dir"], commit=rev, tree=tree, dirty=False)
    check(fixed["fixture"], "fixture", **{"trial_v7.py": WORKER, "matrix7.py": MATRIX,
          "guard7.py": GUARD, "short_control.py": CONTROL})
    scan = read(root / "scan.json")
    check(scan, "scan", device=CHIP, logical=0, visible_count=1, process_count=0, process_table=True)
    runtime = dict(chip=CHIP, device="npu:0", torch=scan["torch"], torch_npu=scan["torch_npu"])
    paths = [d for d in (root / "ir").iterdir() if d.is_dir()]
    require(len(paths) == 1, "expected one InferRSI run")
    print(f"{BASE} -> {HEAD}\n{CHIP}, torch {scan['torch']}, torch_npu {scan['torch_npu']}.")
    print("Medians of incremental peak allocated bytes (return included), device and synchronized wall times.")
    states = [primary(paths[0], runtime, str(scan["card"]["phy_id"]))]
    states.extend(matrix(root / "matrix", runtime))
    states.append(dispatch(root / "default"))
    states.extend(quartets(root / "control", runtime))
    if "FAIL" in states:
        print("Optimized shape failed at least one frozen gate.")
        return 1
    print("Optimized mHC post cases met the three median gates and recorded bitwise checks.")
    if "WARN" in states:
        print("WARNING: untiled control timing regressed. A blanket no-regression claim is unsupported.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="proof directory, its parent or corresponding ZIP")
    path = parser.parse_args().path
    try:
        if path.is_dir():
            return verify(path)
        with zipfile.ZipFile(path) as z:
            require(len(set(z.namelist())) == len(z.namelist()), "duplicate ZIP entries")
            return verify(zipfile.Path(z))
    except (OSError, zipfile.BadZipFile, ArithmeticError, LookupError, TypeError, ValueError, AttributeError) as exc:
        print(f"INCOMPLETE OR INCONSISTENT: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
