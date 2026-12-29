#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline, untimed A3 replay of the first measured MAGI-2 single-layer input.

Example:
  python -B save_layer_pairs.py --case native --runs proof/chain --out replay-native

The *.npy files are newly computed velocity tensors, not outputs captured during
the historical timed execution and not rendered media. Runs can be a tree of
result.json files or one explicit result file. Pin any alternate driver with
--driver and --driver-sha256. The selected report must have the identical pin.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

V7 = "0a6d2479da86c76a8401e6544e85008e30512e3b42156d0a0b54bb273f0d71e0"
HERE = Path(__file__).resolve()
CHANNELS = ("video", "audio")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def blob_info(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": sha(data)}


def write_json(path, record):
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def choose_report(runs, name, pin):
    files = [runs] if runs.is_file() else sorted(runs.rglob("result.json"))
    matches = []
    for path in files:
        raw = path.read_bytes()
        report = json.loads(raw)
        if (not isinstance(report, dict) or report.get("status") != "complete"
                or report.get("driver_sha256") != pin or report.get("device") != "npu:0"):
            continue
        rows = [r for r in report.get("rows", []) if r.get("case") == name and r.get("phase") == "complete"]
        if not rows:
            continue
        check(len(rows) == 1, "Duplicate case in " + str(path))
        matches.append((path, raw, report, rows[0]))
    check(matches, "No complete npu:0 report for the requested case and driver digest")
    # Never choose between conflicting historical measurements by the new result.
    if len(matches) > 1:
        first = matches[0][3]["first_pair_fingerprints"]
        check(all(m[3]["first_pair_fingerprints"] == first for m in matches),
              "Prior fingerprints differ. Pass one exact result.json as --runs.")
        matches.sort(key=lambda m: (-len(m[3]["pairs"]), str(m[0])))
    return matches[0], len(matches)


def load_driver(path, pin):
    check(path.is_file() and sha(path.read_bytes()) == pin, "Driver SHA-256 does not match the pinned digest")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("_magi2_replay_driver", path)
    check(spec is not None and spec.loader is not None, "Expected a Python source file")
    driver = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = driver
    spec.loader.exec_module(driver)
    return driver


def validate_prior(driver, report, row, case):
    for key, value in (("base", driver.UPSTREAM), ("original_blob", driver.UPSTREAM_MODEL_BLOB),
                       ("experimental_blob", driver.BLOBS["modeling.py"]), ("sources", driver.BLOBS),
                       ("methods", driver.METHOD_SHA256), ("patch_sha256", driver.EXPERIMENT_PATCH),
                       ("full_model", False), ("byteorder", sys.byteorder)):
        check(report[key] == value, "Prior/driver identity mismatch: " + key)
    check(row["weight_seed"] == driver.WEIGHT_SEED and row["trace"]["seed"] == driver.TRACE_SEED,
          "Wrong weight or diagnostic seed")
    check(row["kind"] == "dit" and row["layers"] == 1 and row["case"] == case, "Not the selected single layer")
    check(row["ref_attention_override"] == (case == "fullref"), "Prior attention mode did not match")
    check(row["exercised_chunking"] and all(row["controls"].values()), "Incomplete original checks")
    check(len(row["pairs"]) == report["per_case_pairs"] > 0, "Prior paired measurements incomplete")
    first = row["pairs"][0]
    check(first["seed"] == driver.PAIR_SEED and first["order"] == "AB", "Expected the first measured A/B seed")
    check([v["output"] for v in first["outputs"]] == list(CHANNELS), "Missing velocity output")
    check(first["equal"] and driver.valid(first["outputs"]), "Prior pair did not pass its equality checks")
    check(driver.pair_fingerprints(first["outputs"]) == row["first_pair_fingerprints"],
          "Prior fingerprints disagree with the first measured pair")
    expected = {}
    for arm in "AB":
        expected[arm] = {}
        for v in first["outputs"]:
            channel = v["output"]
            expected[arm][channel] = dict(row["first_pair_fingerprints"][arm][channel],
                                          shape=v["shape"], dtype=v["dtype"], elements=v["elements"])
    return expected


def save_tensor(driver, np, x, path, expected):
    check(x.device == driver.DEVICE, "Unexpected output device")
    host = x.detach().contiguous().cpu().numpy()
    with path.open("xb") as f:
        np.save(f, host, allow_pickle=False)
    loaded = np.load(path, allow_pickle=False)
    raw = loaded.tobytes(order="C")
    check(loaded.shape == host.shape and loaded.dtype == host.dtype and raw == host.tobytes(order="C"),
          "NPY readback mismatch")
    actual = dict(sha256=sha(raw), md5=hashlib.md5(raw, usedforsecurity=False).hexdigest(),
                  bytes=len(raw), shape=list(loaded.shape), dtype=str(x.dtype), elements=int(loaded.size))
    device_hash = driver.output_fingerprint(x)
    check(all(actual[k] == device_hash[k] for k in ("sha256", "md5", "bytes")), "Tensor/file payload mismatch")
    diffs = {k: {"old": v, "replay": actual[k]} for k, v in expected.items() if actual[k] != v}
    return loaded, dict(file=path.name, npy=blob_info(path), numpy_dtype=loaded.dtype.str,
                        payload=actual, matches_prior=not diffs, differences=diffs,
                        finite=bool(np.isfinite(loaded).all()))


def compare_arrays(np, a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return dict(equal=False, error="Shape or dtype mismatch")
    mask = a.view(np.dtype("u" + str(a.itemsize))) != b.view(np.dtype("u" + str(b.itemsize)))
    differing = int(np.count_nonzero(mask))
    info = dict(equal=not differing, mismatching_elements=differing, elements=int(a.size))
    if differing:
        first = int(mask.argmax())
        info.update(first_flat_index=first, first=str(a.flat[first]), second=str(b.flat[first]))
    return info


def replay(args, rec):
    out, pin, case = args.out, args.driver_sha256.lower(), args.case
    source = args.driver.resolve()
    check(sha(source.read_bytes()) == pin, "Unrecognized --driver. Supply its independently verified SHA-256.")
    (path, raw, old, row), count = choose_report(args.runs, case, pin)
    rec.update(prior_report=path.name, prior_sha256=sha(raw), matching_reports=count,
               selection="most pairs, then path, only when all matching fingerprints agree",
               driver_sha256=pin, replay_script_sha256=sha(HERE.read_bytes()))
    (out / "prior.json").write_bytes(raw)
    (out / "save_layer_pairs.py").write_bytes(HERE.read_bytes())
    (out / "driver.py").write_bytes(source.read_bytes())
    command = (f"MAGI2_NATIVE_T={row['t']} python -B save_layer_pairs.py --driver driver.py --driver-sha256 {pin} "
               f"--case {case} --runs prior.json --out new-replay")
    (out / "reproduce.txt").write_text(command + "\n", encoding="utf-8")
    rec["reproduce_from_output_directory"] = command
    # Narrow the existing mapping to its first visible entry. Never choose a
    # different physical card and never modify the device identity returned by torch.
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0").split(",")[0].strip()
    check(visible.isdecimal(), "Cannot establish the first visible NPU from the current mapping")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = visible
    driver = load_driver(source, pin)
    import numpy as np
    rec["expected"] = validate_prior(driver, old, row, case)
    current = rec["runtime"] = {}
    driver.setup("npu", current)
    npu = driver.NPU
    check(npu.current_device() == 0 and npu.device_count() == 1, "Expected only logical NPU 0 to be visible")
    for key in ("chip", "torch_npu", "torch", "cann", "device", "methods", "pre_sha256",
                "sinkhorn_sha256", "forward_sha256", "fusion_flag", "deterministic", "min_rows", "rows_bound"):
        check(current[key] == old[key], f"Runtime differs at {key}: {current[key]!r} vs {old[key]!r}")
    rec.update(weight_seed=driver.WEIGHT_SEED, text_seed=driver.WEIGHT_SEED+1,
               diagnostic_seed=driver.TRACE_SEED, measured_input_seed=driver.PAIR_SEED,
               uninstrumented_preparation="AB" + "AA" + "BB" + "ABBA",
               replay_orders=["AB","AB"], files={}, comparisons={}, direct_AB={})
    write_json(out / "result.json", rec)
    tensors = {}
    with driver.torch.inference_mode(), driver.attention_mode(case):
        npu.empty_cache()
        actual_row = {}
        sample = driver.build(case, actual_row)
        for k, v in actual_row.items():
            if k != "free_bytes_before_model":
                check(json.loads(json.dumps(v)) == row[k], "Model configuration differs at " + k)
        rec["configuration"] = actual_row
        # Prime cached sequence metadata in the original order, with no hooks,
        # profiling, event timing or patching beyond the driver's own post selector.
        prime = sample(driver.TRACE_SEED)
        for arm in rec["uninstrumented_preparation"]:
            driver.launch(arm, prime, False)
        del prime
        call = sample(driver.PAIR_SEED)
        for i in (1, 2):
            # Retain both outputs just as in the original AB pair, before any
            # host transfer. Both repetitions see the same exact input closure.
            pair = {arm: driver.launch(arm, call, False) for arm in "AB"}
            for arm, ys in pair.items():
                for channel, y in zip(CHANNELS, ys, strict=True):
                    label = f"{arm}{i}_{channel}"
                    expected = rec["expected"][arm][channel]
                    arr, info = save_tensor(driver, np, y, out / (label + ".npy"), expected)
                    rec["files"][label] = info
                    tensors[label] = arr
            write_json(out / "result.json", rec)
            if any({"shape","dtype"} & rec["files"][f"{a}{i}_{c}"]["differences"].keys()
                   for a in "AB" for c in CHANNELS):
                rec["direct_AB"][str(i)] = None  # Preserve both replay pairs and mismatching metadata.
            else:
                rec["direct_AB"][str(i)] = driver.compare(pair["A"], pair["B"], actual_row, True)
            del pair, ys, y
    for left, right in (("A1","B1"), ("A2","B2"), ("A1","A2"), ("B1","B2")):
        for ch in CHANNELS:
            rec["comparisons"][f"{left}_{right}_{ch}"] = compare_arrays(
                np, tensors[f"{left}_{ch}"], tensors[f"{right}_{ch}"])
    rec["raw_matches_prior"] = len(rec["files"]) == 8 and all(v["matches_prior"] for v in rec["files"].values())
    rec["bitwise_repeated_and_equal"] = all(v["equal"] for v in rec["comparisons"].values())
    rec["device_checks_pass"] = all(v is not None and driver.valid(v) for v in rec["direct_AB"].values())
    rec["all_finite"] = all(v["finite"] for v in rec["files"].values())
    rec["status"] = ("complete" if rec["raw_matches_prior"] and rec["bitwise_repeated_and_equal"]
                     and rec["device_checks_pass"] and rec["all_finite"] else "mismatch")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", required=True, choices=("native","fullref","portable"))
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--driver", type=Path, default=HERE.with_name("native_long7.py"))
    ap.add_argument("--driver-sha256", default=V7, help="Expected file digest for a separately reviewed driver")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rec = dict(status="starting", case=args.case, full_model=False, timed=False, original_timed_outputs=False,
               scope="New replay on seeded, untrained single-layer MAGI-2. Raw velocity tensors only.",
               file_order="A1 B1 A2 B2. Each pair uses the original first measured seed.",
               payload_hashes="MD5 and SHA-256 of logical contiguous tensor bytes, excluding the NPY header.")
    try:
        replay(args, rec)
    except Exception as exc:
        rec["status"] = "error"
        rec["error"] = repr(exc)
        (args.out / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        print(repr(exc), file=sys.stderr, flush=True)
    write_json(args.out / "result.json", rec)
    manifest = {p.name: blob_info(p) for p in sorted(args.out.iterdir()) if p.is_file()}
    write_json(args.out / "manifest.json", manifest)
    print(rec["status"], args.out / "result.json", flush=True)
    return {"complete":0, "mismatch":2}.get(rec["status"], 1)


if __name__ == "__main__":
    raise SystemExit(main())
