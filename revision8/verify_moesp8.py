#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Use the pinned first-revision checker for the separate A3 32,768-row measurement."""
from pathlib import Path
import argparse
import hashlib
import importlib.util


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proof", type=Path)
    parser.add_argument("--folder", default="moesp-74543-32768")
    parser.add_argument("--workers", type=Path)
    parser.add_argument("--checker", type=Path)
    opts = parser.parse_args()
    w = opts.workers or opts.proof.parent
    src = opts.checker or w / "templates" / "fixed" / "check_layers7.py"
    if sha(src) != "22614230ded943ae3d70cb04d13b5c046f342d3ecc15582d242d4488d714afa0":
        raise SystemExit("Unexpected checker")
    spec = importlib.util.spec_from_file_location("paired_layer_checks",src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    folder=opts.proof/opts.folder
    doc=mod.load(folder/"result.json")
    manifest=w/"manifest_moe32768.json"
    pins=mod.load(manifest)
    # The native driver identifies the original *model* change. HEAD additionally changes just a test.
    mod.need(mod.PATCH=="97f2a0e95f92cdc412c4403fabf58ff058252cc36ccb2b02c96e022c255e47e8","production origin")
    mod.HEAD="be787c7feb76b5a502dd6f97bb8d8e5548d9ad37"
    mod.fields(pins,derived_for=mod.HEAD)
    for file, expected in pins["scripts"].items():
        mod.need(Path(file).name==file and sha(w/file)==expected,"source "+file)
    mod.WORKER["moesp"]=pins["scripts"]["sp_moe7.py"]
    mod.EXTRA[folder.name]=32768
    mod.fields(doc,chip="Ascend910_9362",base=mod.BASE,candidate=mod.HEAD,post_sha256=mod.POST)
    mod.fields(doc["protocol"],PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
               probe_manifest_sha256=sha(manifest),allocation=mod.load(folder/"idle.json"))
    mod.fields(doc["protocol"]["allocation"],idle=True,health="OK",PYTORCH_NPU_ALLOC_CONF="expandable_segments:True")
    mod.fields(doc["git"][1],commit=mod.HEAD,tree="baad07b25239ad4b940f5c01d9dcde66256eaed2",dirty=False)
    mod.need(mod.parts(74544,32768)==[24848]*3,"balanced split")
    result=list(mod.distributed(folder,doc))
    mod.need(len(result)==1,"case count")
    print("PASS. Maximize each metric across ranks before taking per-arm medians.")
    print(*result,sep="\n")
    print("Raw velocity arrays for pair 0. Pairs 1-11 use recorded byte digests. No checkpoint or service.")


if __name__=="__main__":
    main()
