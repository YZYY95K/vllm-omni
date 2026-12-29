#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
r"""Derive a separate MAGI-2 MoE limit probe from fixed/ without importing the kit.

Run in a fresh cloud working directory containing fixed/, base/, head/, rsi/:
    python3.11 -B build_moe.py
    export ASCEND_RT_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    python3.11 -B -m torch.distributed.run --standalone --nproc-per-node=2 --max-restarts=0 \
        sp_moe7.py --rows 74543 --chunks 32768 --out proof/moesp-74543-32768
Leave ASCEND_VISIBLE_DEVICES as assigned by the cloud. A smoke run can use
--smoke --chunks 32768 with a separate --out. Compare A and B only within a job.
"""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIXED = ROOT / "fixed"
PIN = "0dd7eb9fdc65dd0b9ea833b802c9922f1edb3668ba6df35c57edea962f704958"
TP, SHAPES, SP, MOE, RUN = "tp2_layer.py", "sp1_shapes7.py", "ulysses2_7.py", "moe_single7.py", "sp_moe7.py"
COPY = ("native_long7.py", "direct_magi7.py", "trial_v7.py", "prep7.py")
MANIFEST = "manifest_moe32768.json"


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


# These fragments replace only the old package-specific checks in preflight.
# The original setup subsequently validates Ascend910_9362 on BOTH local ranks.
ENV = r'''    assigned = os.environ.get("ASCEND_VISIBLE_DEVICES", "")
    require(re.fullmatch(r"[0-9]+,[0-9]+", assigned), "expected two assigned physical IDs")
    physical = tuple(map(int, assigned.split(",")))
    require(len(set(physical)) == 2, "duplicate physical ID")
    allocator = os.environ.get("PYTORCH_NPU_ALLOC_CONF")
    require(allocator == "expandable_segments:True", "unexpected allocator environment")'''

CHECK = r'''        # npu-smi info -m columns: package, chip, logical ID, physical ID, name.
        rows = re.findall(r"(?m)^[ \t]*(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]+Ascend910\b", mapping)
        chips = sorted((tuple(map(int, v)) for v in rows if int(v[3]) in physical), key=lambda v: v[2])
        require(len(chips) == 2 and [v[2] for v in chips] == [0, 1] and
                {v[1] for v in chips} == {0, 1} and {v[3] for v in chips} == set(physical),
                "allocated logical/physical chip map mismatch")
        package = chips[0][0]
        require(chips[1][0] == package, "expected both chips of one package")
        health = re.findall(rf"\|\s*{package}\s+Ascend910\s*\|\s*([^|\s]+)\s*\|", smi)
        require(health == ["OK", "OK"], "package health missing or degraded")
        require(re.search(rf"No running processes found in NPU\s+{package}\b", smi), "package busy or unreadable")
        dump(ready, dict(identity=identity, checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                         package=package, physical=[v[3] for v in chips], assigned=assigned, chip_map=chips,
                         health="OK", idle=True, PYTORCH_NPU_ALLOC_CONF=allocator,
                         smi_sha256=sha(smi.encode()), mapping_sha256=sha(mapping.encode())))'''


def main():
    need(Path.cwd().resolve() == ROOT, "run from the directory containing build_moe.py")
    raw = (FIXED / "manifest7.json").read_bytes()
    need(sha(raw) == PIN, "unexpected original manifest7.json")
    original = json.loads(raw)
    need(len(original) == 31, "original kit inventory")
    fixed = {name: (FIXED / name).read_bytes() for name in original}
    for name, blob in fixed.items():
        need(sha(blob) == original[name], "changed original: " + name)
    src = {name: fixed[name].decode("utf-8") for name in (*COPY, TP, SHAPES, SP, MOE, RUN)}

    def edit(name, old, new):
        need(src[name].count(old) == 1, "missing or ambiguous anchor in " + name + ": " + old[:50])
        src[name] = src[name].replace(old, new, 1)

    def repin(parent, child):
        edit(parent, original[child], sha(src[child].encode()))

    edit(TP, '    require(os.environ.get("ASCEND_VISIBLE_DEVICES") == "8,9", "CANNLab allocation changed")', ENV)
    edit(TP, "job, args.driver_sha256, args.rows,",
         'job, args.driver_sha256, args.rows, physical, allocator, getattr(args, "chunks", None),')
    start = src[TP].index("        chips = re.findall(")
    stop = src[TP].index("\n    else:\n        limit = time.monotonic()", start)
    edit(TP, src[TP][start:stop], CHECK)
    repin(SHAPES, TP)
    repin(SP, TP)
    repin(SP, SHAPES)
    edit(MOE, "LIMITS = (250000, 16384)", "LIMITS = (250000, 16384, 32768)")
    repin(RUN, SP)
    repin(RUN, MOE)
    edit(RUN, "choices=(250000, 16384), default=250000", "choices=(250000, 16384, 32768), default=250000")
    edit(RUN, "    parts = moe.chunks(n + n % 2, args.chunks)", '''    parts = moe.chunks(n + n % 2, args.chunks)
    if (n, args.chunks) == (74543, 32768):
        require(parts == [24848] * 3, "expected three balanced MoE chunks")''')
    edit(RUN, "        protocol=dict(", '''        protocol=dict(
            PYTORCH_NPU_ALLOC_CONF=os.environ["PYTORCH_NPU_ALLOC_CONF"],
            allocation=json.loads((args.out / "idle.json").read_bytes()),
            probe_manifest_sha256=digest(ROOT / "manifest_moe32768.json"),''')

    # Check the generated sources without importing them or acquiring a device.
    # In particular, do not rewrite the clock, A/B controls, model or trace.
    for name, text in src.items():
        ast.parse(text, filename=name)
    for name, marker in ((TP, "def setup("), (SHAPES, "def require("), (SP, "def require("), (MOE, "def need(")):
        need(src[name].split(marker, 1)[1] == fixed[name].decode().split(marker, 1)[1], "logic drift: " + name)
    need(src[RUN].split("def require(", 1)[1].split("def verify_experts(", 1)[0] ==
         fixed[RUN].decode().split("def require(", 1)[1].split("def verify_experts(", 1)[0], "model drift")
    files = {name: text.encode() for name, text in src.items()}
    hashes = {name: sha(blob) for name, blob in files.items()}
    need(all(hashes[k] == original[k] for k in COPY), "changed timing or model loader")
    info = dict(original_manifest_sha256=PIN, verified_count=len(original),
                builder_sha256=sha(Path(__file__).read_bytes()), scripts=hashes,
                changed_from={k: original[k] for k in files if original[k] != hashes[k]},
                intended_probe=dict(rows=74543, padded=74544, moe_chunk_rows=32768, parts=[24848] * 3,
                                    PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"))
    files[MANIFEST] = (json.dumps(info, indent=2, sort_keys=True) + "\n").encode()
    # Check all destinations before creating anything. Exclusive mode also
    # prevents an intervening writer from being overwritten.
    for name, blob in files.items():
        path = ROOT / name
        need(not path.is_symlink() and (not path.exists() or path.read_bytes() == blob), "conflict: " + name)
    for name, blob in files.items():
        path = ROOT / name
        if not path.exists():
            with path.open("xb") as f:
                f.write(blob)
        need(path.read_bytes() == blob, "readback mismatch: " + name)
    print("Verified 31 frozen files and 9 derived workers.", MANIFEST, sha(files[MANIFEST]))
    print(RUN, hashes[RUN])


if __name__ == "__main__":
    main()
