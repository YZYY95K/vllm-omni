"""Verify actual paired tensors, full-layer traces and timing arithmetic from a proof directory.
Run with Python 3.10+ and NumPy. No NPU or downloads required.
"""
from pathlib import Path
from statistics import median
import sys
import json
import hashlib
import numpy as np

DRIVER="753ac9b002144673a2819576ab1dcef38c53347575d22de108d4989656820c4e"
LONG="0a6d2479da86c76a8401e6544e85008e30512e3b42156d0a0b54bb273f0d71e0"
BASE="03fc5b510e571e8d39646fd071e219aad431ffb5"
HEAD="d7772b0b182ecf1b31dea7aac290d1748bb3d6fa"
PATCH="97f2a0e95f92cdc412c4403fabf58ff058252cc36ccb2b02c96e022c255e47e8"

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(val):
    return hashlib.sha256(val).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def raw(root):
    folder=root/"raw-post"
    note=read(folder/"manifest.json")
    need(note["bitwise_equal"] and note["rows"]==8193 and note["period"]==32,"operator pair")
    out=[]
    for key,want in (("baseline",BASE),("candidate",HEAD)):
        meta=note["outputs"][key]
        p=folder/(key+".npz")
        need(want==meta["commit"] and sha(p.read_bytes())==meta["compressed_sha256"],"npz revision or file")
        with np.load(p,allow_pickle=False) as z:
            a=z["bf16_bits"]
        need(a.dtype==np.dtype("<u2") and a.shape==(8193,4,6144),"npz shape")
        need(a.nbytes==meta["bits"]["bytes"] and sha(memoryview(a).cast("B"))==meta["bits"]["sha256"],"raw BF16")
        need(all(np.all((chunk&0x7f80)!=0x7f80) for chunk in np.array_split(a,16)),"nonfinite BF16")
        out.append(a)
    need(np.array_equal(*out),"operator mismatch")
    print("8193 periodic sample: identical BF16 words",out[0].size)

def layer(report,ext):
    need(report["status"]=="complete" and report["driver_sha256"]==(LONG if ext else DRIVER),"driver")
    need(report["base"]==BASE and report["patch_sha256"]==PATCH and not report["full_model"],"source")
    need(report["chip"]=="Ascend910_9362" and report["fusion_flag"]=="0","device")
    for r in report["rows"]:
        n=r["t"]
        case=r["case"]
        want=("native",int(ext)) if ext else (case,n)
        need((case,n)==want and r["phase"]=="complete" and all(r["controls"].values()),"trace controls")
        if n==32068:
            need(r["ref_rows"]==3648 and len(r["ref_sha256"])==2 and r["image_spans"][0]["start"]==28420
                 and r["video_spans"][0]["start"]==28932,"references")
        for arm in "AB":
            chunks=[min(256,n-i) for i in range(0,n,256)] if arm=="B" and n>=8192 else [n]
            count=2 if r["kind"]=="dit" else 1
            need(len(r["trace"][arm])==count and all(x["chunks"]==chunks for x in r["trace"][arm]),"post trace")
            cnt=r["observed_calls"][arm]
            need(cnt["pre"]==cnt["sinkhorn"]==count and cnt["mlp"]==1,"missing branch")
            if case=="native":
                need(cnt["score_v2"]==1 and not cnt["upstream_torch"], "native attention")
        need(len(r["pairs"])==12,"pair count")
        for i,pair in enumerate(r["pairs"]):
            need(pair["equal"] and pair["seed"]==298200+i and pair["order"]==("AB" if not i%2 else "BA"),"seed/order")
            need(all(a["finite"] and a["bit_mismatches"]==0 and a["torch_equal"] for a in pair["outputs"]),"bits")
            for arm in "AB":
                m=pair[arm]
                need(m["peak"]==m["max_allocated_bytes"]-m["live_bytes"]>0 and min(m["wall_ms"],m["ms"])>0,"meter")
        for key in ("ms","wall_ms","peak"):
            for arm in "AB":
                need(median(p[arm][key] for p in r["pairs"])==r["summary"][key][arm],"median")
        rec={k:[round(r["summary"][k][a],5) for a in "AB"] for k in ("ms","wall_ms","peak")}
        if ext:
            rec["diagnostic_post_peak"]=[[x["peak"] for x in r["post_peaks"][a]] for a in "AB"]
        print(case,n,"12/12 exact",rec,r["point_check"])
        yield (case,n),r

def velocity(folder,r,prior):
    d=read(folder/"result.json")
    need(d["status"]=="complete" and d["prior_sha256"]==prior and len(d["files"])==8,"replay: "+str(folder))
    need(sha((folder/"prior.json").read_bytes())==prior,"measurement linkage")
    for c in ("video","audio"):
        first=None
        for arm in "AB":
            for rep in (1,2):
                key=arm+str(rep)+"_"+c
                ref=r["first_pair_fingerprints"][arm][c]
                a=np.load(folder/(key+".npy"),allow_pickle=False)
                dims=(48,*r["latent_grid"]) if c=="video" else (r["audio_hops"],64)
                need(a.shape==dims and a.dtype==np.float32 and np.isfinite(a).all(),"output")
                b=a.tobytes(order="C")
                need(len(b)==ref["bytes"] and sha(b)==ref["sha256"],"prior timed hash")
                if first is None:
                    first=b
                need(first==b,"replay bytes")
        print(folder.name,c,len(first),"bytes x4 exact")

def main(root):
    raw(root)
    rows={}
    for path in [root/"chain",*(root/("long-"+str(n)) for n in (11738,28420,32068))]:
        length=path.name.split("-")[-1] if path.name!="chain" else None
        for f in sorted(path.glob("*/result.json")):
            for key,value in layer(read(f),length):
                need(key not in rows,"duplicate measurement")
                rows[key]=(value,sha(f.read_bytes()))
    need(set(rows)=={("edge1",8191),("chain1",8192),("chain3",8193),("long3",28420),
                     ("native",8193),("fullref",8193),("native",11738),("native",28420),("native",32068)},"case list")
    for k,n in (("native",8193),("fullref",8193),("native",32068)):
        velocity(root/("velocity-"+(k if n==8193 else str(n))),*rows[(k,n)])
    print("Numerical checks complete. Inspect all point checks above for timing and peak, including controls.")

if __name__=="__main__":
    main(Path(sys.argv[1]))
