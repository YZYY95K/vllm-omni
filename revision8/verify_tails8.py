#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read-only, standard-library verification of the revision 8 MAGI-2 A3 tail probe.

Python 3.11+. Pass the directory containing result.json, A.npz and B.npz.
Use --json for detailed adverse observations and --sources DIR to check the
cloud workers against their recorded digests. No project modules are imported.

All timing statistics come from raw calls. Four warm-up quartets and the
separate periodic-output sample are excluded. Reported per-call equivalence
is audited from the records. Only the two archived tensors can be re-read.
Exit 2 indicates incomplete or inconsistent evidence. Exit 1 indicates a
failed tiled median criterion. Exit 0 still requires inspecting tail warnings,
untiled controls and baseline drift. No service-latency claim is implied.
"""
import argparse
import ast
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
import zipfile
import zlib

BASE = "03fc5b510e571e8d39646fd071e219aad431ffb5"
HEAD = "be787c7feb76b5a502dd6f97bb8d8e5548d9ad37"
TREE = "baad07b25239ad4b940f5c01d9dcde66256eaed2"
RSI = "e0cd489babc3dd2e8762049890d53c66e4b3c119"
WORKERS = {
    "tails8.py": "71ebc1faccc0381a6fb375fde163c56935e8287b3b49d08573d490f70e4a6f3f",
    "short_control.py": "8e626c621fa1e218511f6998f505e3cdc283c8d9b79c9bf0dc78c4e2b19dce2e",
    "trial_v7.py": "af303ec19bfd498e8ac7c6a0da196a54c476f8237757e1fb7d0fd5453c64b300",
    "native_long7.py": "0a6d2479da86c76a8401e6544e85008e30512e3b42156d0a0b54bb273f0d71e0",
}
POST = {
    "A": "fec7a807ba106b82f3e2d108740eafc9bc36e0a5d1ae5f33127c5a726a35cbdb",
    "B": "1c58b22529353c54b632c395bd37a74e225fac02e7c6bcf12099f7d942a567e4",
}
PLAN = [[8191, "AA"], [8191, "AB"], [8192, "AB"], [8192, "AA"], [8193, "AB"],
        [9318, "AB"], [28420, "AB"], [37272, "AB"], [84778, "AB"]]
ORDERS = ("ABBA", "BAAB")
METRICS = ("device_ms", "wall_ms", "peak_bytes", "max_allocated", "reserved")
KEYS = ("min", "p50", "p95", "p99", "max")
WARM, MEASURED = 4, 64
IN_ROW, OUT_ROW = 2 * (5 * 6144 + 20), 2 * 4 * 6144
CHUNK = 1 << 20


def need(ok, where):
    if not ok:
        raise ValueError(where)


def unique(pairs):
    obj = dict(pairs)
    need(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def number(x, where):
    need(type(x) in (int, float) and math.isfinite(x), where)
    return x


def check(record, where, **fields):
    for k, v in fields.items():
        need(type(record[k]) is type(v) and record[k] == v, f"{where} / {k}")


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(item, size, where):
    check(item, where, bytes=size)
    need(re.fullmatch("[a-f0-9]{64}", item["sha256"]), where + " SHA-256")
    return item["sha256"]


def provenance(doc, sources):
    check(doc, "experiment", base=BASE, head=HEAD, tree=TREE, status="complete",
          allocator="expandable_segments:True", chip="Ascend910_9362", plan=PLAN,
          warmup_quartets=WARM, quartets=MEASURED, idle=True, post_sha256=POST)
    need(number(doc["elapsed"], "elapsed") > 0, "elapsed time")
    need(doc["scope"].startswith("inference_mode, default dispatch, one chip,"), "scope")
    for op in ("npu_fused_infer_attention_score_v2", "npu_moe_init_routing_v2", "npu_grouped_matmul",
               "npu_clipped_swiglu", "npu_moe_token_unpermute"):
        need(doc["ops"][op] is True, "recorded capability " + op)
    trees = {"base": BASE, "head": HEAD, "rsi": RSI}
    need(len(doc["git"]) == 3 and {g["dir"] for g in doc["git"]} == trees.keys(), "checkouts")
    for g in doc["git"]:
        check(g, "checkout", commit=trees[g["dir"]], dirty=False)
        if g["dir"] == "head":
            check(g, "candidate", tree=TREE)
    check(doc["imports"]["source"], "modeling.py",
          baseline="8035a72a1c730c2415927262da84e35b72d36c1714fe45f7f670c3c51de3d236",
          candidate="00921bb288cb30b5f3d454aaa218858b5c424c2002d4dde26a589d7bb2390215")
    # kit.prepare() reuses the 'driver' key for the hardware driver version.
    # Bind the supplied source files directly.
    fixtures = doc["fixtures"]
    need(set(fixtures) == {"trial_v7.py", "native_long7.py", "prep7.py", "direct_magi7.py"}, "fixture set")
    for name, pin in fixtures.items():
        need(re.fullmatch("[a-f0-9]{64}", pin) and pin == WORKERS.get(name, pin), "fixture " + name)
    if sources is not None:
        for name, pin in {**fixtures, **WORKERS}.items():
            need(file_hash(sources / name) == pin, "source digest " + name)


def check_call(call, label, rows, where, sample=False):
    check(call, where, arm=label)
    verdict = call["check"]
    check(verdict, where, passed=True, differing_elements=[0], finite=[True])
    need(type(verdict["differing_elements"][0]) is int and verdict["finite"][0] is True, where + " bits")
    for k in ["wall_ns", "live_before", "peak_bytes", "max_allocated"] + ([] if sample else ["reserved"]):
        need(type(call[k]) is int and call[k] > 0, where + " " + k)
    for k in ("device_ms", "wall_ms", "wall_minus_event_ms"):
        number(call[k], where + " " + k)
    need(call["device_ms"] > 0 and call["wall_ms"] == call["wall_ns"] / 1_000_000 and
         call["wall_minus_event_ms"] == call["wall_ms"] - call["device_ms"], where + " clocks")
    need(call["max_allocated"] == call["live_before"] + call["peak_bytes"] and
         call["peak_bytes"] >= rows * OUT_ROW and call["live_before"] >= rows * (IN_ROW + OUT_ROW),
         where + " allocation accounting")
    if not sample:
        need(call["reserved"] >= call["max_allocated"], where + " reserved bytes")


def open_array(stack, path, rows):
    z = stack.enter_context(zipfile.ZipFile(path))
    need(z.namelist() == ["bf16_bits.npy"], f"{path} member inventory")
    info = z.infolist()[0]
    size = rows * OUT_ROW
    need(info.compress_type == zipfile.ZIP_DEFLATED and not info.flag_bits & 1 and
         size < info.file_size <= size + 4106, f"{path} format or length")
    f = stack.enter_context(z.open(info))
    first = f.read(10)
    need(len(first) == 10 and first[:8] == b"\x93NUMPY\x01\x00", f"{path} NPY v1")
    length = int.from_bytes(first[8:], "little")
    need(length + 10 + size == info.file_size and (length + 10) % 16 == 0, f"{path} header length")
    header = f.read(length)
    need(header.endswith(b"\n"), f"{path} truncated header")
    node = ast.parse(header.decode("ascii").strip(), mode="eval").body
    need(isinstance(node, ast.Dict) and len(node.keys) == 3, f"{path} header")
    meta = ast.literal_eval(node)
    check(meta, str(path), descr="<u2", fortran_order=False, shape=(rows, 4, 6144))
    need(all(type(x) is int for x in meta["shape"]), f"{path} dimensions")
    return f


def archived_pair(folder, sample):
    rows = 28420
    check(sample, "separate sample", rows=rows, seed=731209, period=16)
    digest(sample["input"], rows * IN_ROW, "sample input")
    size = rows * OUT_ROW
    expected = digest(sample["reference"], size, "sample reference")
    archives = {}
    for i, (label, call) in enumerate(zip("ABBABA", sample["calls"], strict=True)):
        check(call, "sample order", warm=i < 4)
        check_call(call, label, rows, f"sample {i}", sample=True)
        if i >= 4:
            path = folder / (label + ".npz")
            archives[label] = file_hash(path)
            need(archives[label] == call["file_sha256"], f"{path} archive SHA-256")
    # Bound working space to two chunks and one high-byte view. The two ZIPs
    # may have different metadata. Compare the complete BF16 payloads in order.
    left, right = hashlib.sha256(), hashlib.sha256()
    with ExitStack() as stack:
        a, b = [open_array(stack, folder / (label + ".npz"), rows) for label in "AB"]
        for offset in range(0, size, CHUNK):
            count = min(CHUNK, size - offset)
            x, y = a.read(count), b.read(count)
            need(len(x) == len(y) == count, f"truncated BF16 payload at byte {offset}")
            if x != y:
                at = next(i for i, (u, v) in enumerate(zip(x, y)) if u != v)
                raise ValueError(f"BF16 payload mismatch at byte {offset + at}")
            # For little-endian BF16, exponent 255 requires high byte 7f/ff
            # and bit 7 of the low byte. Both signed zeros remain distinct.
            high = x[1::2]
            if b"\x7f" in high or b"\xff" in high:
                for match in re.finditer(rb"[\x7f\xff]", high):
                    pos = 2 * match.start()
                    need(x[pos] < 128, f"nonfinite BF16 at byte {offset + pos}")
            left.update(x)
            right.update(y)
        need(a.read(1) == b.read(1) == b"", "trailing BF16 data")
    need(left.hexdigest() == right.hexdigest() == expected, "BF16 reference SHA-256")
    return dict(payload_bytes_each=size, payload_sha256=expected, archive_sha256=archives,
                bit_exact=True, finite=True, included_in_percentiles=False)


def distribution(values):
    ordered = sorted(values)
    n = len(ordered)
    # Nearest ranks use one-based indices. The median averages the two
    # middle values. For 128 calls p95 and p99 use ranks 122 and 127.
    return dict(min=ordered[0], p50=median(ordered), p95=ordered[(95 * n - 1) // 100],
                p99=ordered[(99 * n - 1) // 100], max=ordered[-1])


def signs(deltas):
    return dict(lower=sum(v < 0 for v in deltas), tied=sum(v == 0 for v in deltas),
                higher=sum(v > 0 for v in deltas))


def metric(groups, name, logged, where, compensated):
    by_label = {s: [x[name] for g in groups for x in g["calls"] if x["arm"] == s] for s in "AB"}
    need(all(len(v) == 128 for v in by_label.values()), where + " missing calls")
    a, b = (distribution(by_label[s]) for s in "AB")
    pct = {k: 100 * (b[k] / a[k] - 1) for k in KEYS}
    changes = [k for k in KEYS if b[k] > a[k]]
    slower, deltas, adjacent, ids = [], [], [], []
    for g in groups:
        calls = g["calls"]
        terms = [x[name] if x["arm"] == "B" else -x[name] for x in calls]
        # Reproduce the producer's sum across Python float-summation versions.
        d = (math.fsum(terms) if compensated else ((terms[0] + terms[1]) + terms[2]) + terms[3]) / 2
        deltas.append(d)
        if d > 0:
            ids.append(g["id"])
        # Adjacent comparisons are descriptive. In both ABBA and BAAB the
        # adjacent pairs cover each call once, reversing first/second order.
        for i in (0, 2):
            ai, bi = (i, i + 1) if calls[i]["arm"] == "A" else (i + 1, i)
            av, bv = calls[ai][name], calls[bi][name]
            adjacent.append(bv - av)
            if bv > av:
                slower.append(dict(quartet=g["id"], A_slot=ai + 1, B_slot=bi + 1, A=av, B=bv, delta=bv - av))
        need(math.isclose(d, (adjacent[-1] + adjacent[-2]) / 2, abs_tol=1e-10, rel_tol=1e-12),
             where + " paired arithmetic")
    for label, recomputed in (("A", a), ("B", b)):
        check(logged[label], where + " " + label, **recomputed)
    check(logged, where, mean_faster_quartets=signs(deltas)["lower"])
    for field, expected in (("change_pct", pct["p50"]), ("median_quartet_delta", median(deltas))):
        observed = number(logged[field], where + " " + field)
        need(math.isclose(observed, expected, abs_tol=1e-12, rel_tol=1e-12), where + " " + field)
    orders = {}
    for order in ORDERS:
        batch = [d for d, group in zip(deltas, groups, strict=True) if group["order"] == order]
        need(len(batch) == 32, where + " quartet order")
        orders[order] = dict(median_delta=median(batch), **signs(batch))
    balanced = [(deltas[i] + deltas[i + 1]) / 2 for i in range(0, MEASURED, 2)]
    return dict(A=a, B=b, change_pct=pct, higher_statistics=changes,
                quartets=dict(delta=distribution(deltas), higher_ids=ids, by_order=orders, **signs(deltas)),
                balanced_eight_calls=dict(median_delta=median(balanced), **signs(balanced)),
                adjacent_pairs=dict(higher_calls=slower, **signs(adjacent)))


def population(row, rows, pattern, compensated):
    where = f"{pattern} {rows}"
    tiled = pattern == "AB" and rows >= 8192
    role = "baseline_repeat" if pattern == "AA" else ("tiled" if tiled else "untiled_control")
    dispatch = [min(256, rows - i) for i in range(0, rows, 256)] if tiled else [rows]
    check(row, where, rows=rows, pattern=pattern, seed=971000 + rows, baseline=[rows], compared=dispatch)
    need(type(row["free"]) is int and row["free"] > (2 << 30) + 560000 * rows, where + " free bytes")
    inp = digest(row["input"], rows * IN_ROW, where + " input")
    out = digest(row["output"], rows * OUT_ROW, where + " output")
    trials = row["trials"]
    need(len(trials) == WARM + MEASURED, where + " incomplete trial list")
    for i, g in enumerate(trials):
        order = ORDERS[i % 2]
        context = f"{where} quartet {i}"
        check(g, context, id=i, order=order, warm=i < WARM)
        need(len(g["calls"]) == len(order), context + " missing call")
        for slot, (x, label) in enumerate(zip(g["calls"], order, strict=True), start=1):
            check_call(x, label, rows, f"{context} slot {slot}")
    groups = trials[WARM:]
    live = {x["live_before"] for g in groups for x in g["calls"]}
    need(len(live) == 1, where + " changing live allocation")
    need(set(row["stats"]) == set(METRICS), where + " summary fields")
    stats = {k: metric(groups, k, row["stats"][k], where + " " + k, compensated) for k in METRICS}
    gaps = {s: distribution(x["wall_minus_event_ms"] for g in groups for x in g["calls"] if x["arm"] == s)
            for s in "AB"}
    gates = None
    if tiled:
        gates = {k: stats[k]["B"]["p50"] <= stats[k]["A"]["p50"] for k in ("device_ms", "wall_ms")}
        gates["peak_bytes"] = stats["peak_bytes"]["B"]["p50"] < stats["peak_bytes"]["A"]["p50"]
    return dict(rows=rows, pattern=pattern, role=role, seed=row["seed"], measured_calls_per_label=128,
                input_sha256=inp, reference_sha256=out, live_before=live.pop(), metrics=stats,
                wall_minus_event_ms=gaps, median_criteria=gates)


def verify(folder, sources):
    raw = (folder / "result.json").read_bytes()

    def reject_constant(value):
        raise ValueError("nonfinite JSON value " + value)

    doc = json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant)
    provenance(doc, sources)
    match = re.match(r"(\d+)\.(\d+)", doc["python"])
    need(match, "missing Python version")
    compensated = tuple(map(int, match.groups())) >= (3, 12)
    need(len(doc["results"]) == len(PLAN), "incomplete set of populations")
    cases, shared, failed, adverse, drift = [], {}, [], [], []
    for (rows, pattern), row in zip(PLAN, doc["results"], strict=True):
        case = population(row, rows, pattern, compensated)
        signature = (case["input_sha256"], case["reference_sha256"])
        need(shared.setdefault(rows, signature) == signature, f"AA/AB input or reference mismatch at {rows}")
        cases.append(case)
        for key, ok in (case["median_criteria"] or {}).items():
            if not ok:
                failed.append([rows, key])
        for key, stat in case["metrics"].items():
            for summary in stat["higher_statistics"]:
                record = [rows, case["role"], key, summary, stat["change_pct"][summary]]
                (drift if pattern == "AA" else adverse).append(record)
    sample = archived_pair(folder, doc["sample"])
    return dict(status="failed_median_criteria" if failed else "verified", base=BASE, head=HEAD,
                allocator=doc["allocator"], result_sha256=hashlib.sha256(raw).hexdigest(),
                worker_sources_checked=sources is not None, sample=sample, populations=cases,
                AA_higher_statistics=drift, AB_higher_statistics=adverse, failed_median_criteria=failed)


def render(report):
    print(f"{BASE} -> {HEAD}")
    print("Allocator", report["allocator"], "| result.json SHA-256", report["result_sha256"])
    print("Worker files", "verified" if report["worker_sources_checked"] else "not supplied")
    print("The final clean-checkout check occurs after result.json is written. Audit the run log separately.")
    pair = report["sample"]
    print("Independent archived pair excluded from latency statistics")
    print("Finite identical BF16 payload bytes per arm", pair["payload_bytes_each"], pair["payload_sha256"])
    for arm in "AB":
        print(f"{arm}.npz SHA-256", pair["archive_sha256"][arm])
    print("AA uses baseline for both labels. Untiled AB compares the two implementations below threshold.")
    print("Each population excludes 4 warm-up quartets and retains 64 quartets, 128 calls per label.")
    print("Nearest-rank p95/p99. Positive change means higher B. Quartet delta is mean(B) minus mean(A).")
    print("Adjacent comparisons pair positions 1/2 and 3/4. Use --json for individual higher calls.")
    for case in report["populations"]:
        print(f"\n{case['pattern']} {case['rows']}  {case['role']}")
        print("metric          A / B (change %) for p50, p95, p99, max")
        for key, stats in case["metrics"].items():
            print(f"{key:15}", "  ".join(
                f"{stats['A'][k]:.11g}/{stats['B'][k]:.11g} ({stats['change_pct'][k]:+.5g}%)"
                for k in KEYS[1:]))
            q, p = stats["quartets"], stats["adjacent_pairs"]
            print(f"  median quartet delta {q['delta']['p50']:+.9g} | lower/tied/higher "
                  f"{q['lower']}/{q['tied']}/{q['higher']} | higher adjacent pairs {p['higher']}/128")
            if stats["higher_statistics"]:
                label = "AA DRIFT" if case["pattern"] == "AA" else "AB HIGHER"
                print(" ", label, key, ", ".join(stats["higher_statistics"]))
        gaps = case["wall_minus_event_ms"]
        print("Median wall minus event (ms)", *(f"{s} {gaps[s]['p50']:+.9g}" for s in "AB"))
    print("\nTiled median criteria", report["failed_median_criteria"] or "met")
    print("AA drift and AB tail increases are reported independently of median criteria.")
    tails = [item for item in report["AB_higher_statistics"]
             if item[2] in ("device_ms", "wall_ms") and item[3] in ("p95", "p99")]
    for rows, role, metric_name, key, pct in tails:
        print(f"WARNING {role} {rows} {metric_name} {key} {pct:+.8g}%")
    print("Evidence status", report["status"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory with result.json, A.npz and B.npz")
    parser.add_argument("--sources", type=Path, help="optional generated worker directory for digest checks")
    parser.add_argument("--json", action="store_true", help="emit the full audit on standard output")
    args = parser.parse_args()
    try:
        report = verify(args.folder, args.sources)
        if args.json:
            print(json.dumps(report, allow_nan=False, indent=2))
        else:
            render(report)
        return 1 if report["failed_median_criteria"] else 0
    except (ArithmeticError, AttributeError, EOFError, LookupError, OSError, RuntimeError, SyntaxError,
            TypeError, ValueError, zipfile.BadZipFile, zlib.error) as exc:
        print("INCOMPLETE OR INCONSISTENT EVIDENCE", type(exc).__name__, str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
