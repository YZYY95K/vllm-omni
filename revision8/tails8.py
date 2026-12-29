# SPDX-License-Identifier: Apache-2.0
"""A3 default-dispatch latency distributions on the same BF16 input per size."""
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import time
from zipfile import ZIP_DEFLATED, ZipFile

import moe_single7 as kit
from moe_single7 import need

PLAN = [(8191,"AA"), (8191,"AB"), (8192,"AB"), (8192,"AA"), (8193,"AB"),
        (9318,"AB"), (28420,"AB"), (37272,"AB"), (84778,"AB")]
OUT = Path("proof/tails")
ORDERS = ("ABBA", "BAAB")
WARM, GROUPS = 4, 64


def stats(values):
    xs=sorted(values)
    need(len(xs)==128, "128 observations")
    return dict(min=xs[0],p50=median(xs),p95=xs[math.ceil(0.95*len(xs))-1],
                p99=xs[math.ceil(0.99*len(xs))-1],max=xs[-1])


def run_case(r,fn,t,pattern):
    import trial_v7 as h
    import short_control as ctl

    n=r.n
    seed=971000+t
    ctl.synchronize_clean()
    free=int(n.mem_get_info()[0])
    need(free>(2<<30)+t*560000,"insufficient free memory")
    args=h.inputs(t,seed)
    initial=h.digest(*args)
    ref,a=ctl.probe(fn["A"],args)
    other,b=ctl.probe(fn[pattern[1]],args)
    expected=[t] if t<8192 or pattern=="AA" else [min(256,t-i) for i in range(0,t,256)]
    need(a==[t] and b==expected and ctl.compare(ref,[other])["passed"],"dispatch or parity")
    del other
    reference=h.digest(ref)
    trials=[]
    start,stop=n.Event(enable_timing=True),n.Event(enable_timing=True)
    for i in range(WARM+GROUPS):
        order=ORDERS[i%2]
        g=dict(id=i,order=order,warm=i<WARM,calls=[])
        for arm in order:
            target=fn[pattern["AB".index(arm)]]
            y,item=ctl.observe(target,args,start,stop)
            item["arm"]=arm
            item["reserved"]=int(n.max_memory_reserved())
            item["check"]=ctl.compare(ref,[y])
            need(r.t.is_inference(y) and item["check"]["passed"],"timed output byte mismatch")
            g["calls"].append(item)
            del y
        trials.append(g)
    need(initial==h.digest(*args) and reference==h.digest(ref),"mutation")
    calls=[x for g in trials if not g["warm"] for x in g["calls"]]
    need(len({x["live_before"] for x in calls})==1,"live bytes changed")
    desc={}
    for key in ("device_ms","wall_ms","peak_bytes","max_allocated","reserved"):
        a1,b1=(stats([x[key] for x in calls if x["arm"]==k]) for k in "AB")
        per=[sum(x[key] if x["arm"]=="B" else -x[key] for x in g["calls"])/2
             for g in trials if not g["warm"]]
        desc[key]=dict(A=a1,B=b1,change_pct=100*(b1["p50"]/a1["p50"]-1),
                       mean_faster_quartets=sum(v<0 for v in per),median_quartet_delta=median(per))
    row=dict(pattern=pattern,rows=t,seed=seed,free=free,input=initial,output=reference,
             baseline=a,compared=b,stats=desc,trials=trials)
    print(pattern,t,[(k,round(v["change_pct"],4),v["mean_faster_quartets"])
                     for k,v in desc.items()][:3],flush=True)
    return row


def sample(r,fn):
    import short_control as ctl
    import trial_v7 as h
    np,n,t = r.np,r.n,r.t
    ctl.synchronize_clean()
    need(n.mem_get_info()[0] > 17<<30,"sample capacity")
    seed,rows,period=731209,28420,16
    n.manual_seed(seed)
    def rand(*shape):
        return t.randn(*shape,device=h.DEVICE,dtype=h.DT)
    args=(rand(rows,4,period).repeat(1,1,6144//period),rand(rows,period).repeat(1,6144//period),
          (2*t.sigmoid(rand(rows,4).float())).to(h.DT),rand(rows,4,4).float().softmax(-1).to(h.DT))
    ref=fn["A"](*args)
    rec=dict(seed=seed,rows=rows,period=period,input=h.digest(*args),reference=h.digest(ref),calls=[],
             scope="Independent serialized timed outputs. Excluded from latency populations.")
    start,stop=n.Event(enable_timing=True),n.Event(enable_timing=True)
    for i,arm in enumerate("ABBABA"):
        y,m=ctl.observe(fn[arm],args,start,stop)
        m.update(arm=arm,warm=i<4,check=ctl.compare(ref,[y]))
        need(m["check"]["passed"],"sample mismatch")
        if not m["warm"]:
            name=OUT/(arm+".npz")
            with ZipFile(name,"x",compression=ZIP_DEFLATED) as z,z.open("bf16_bits.npy","w") as raw:
                np.lib.format.write_array_header_1_0(raw,{"descr":"<u2","fortran_order":False,"shape":tuple(y.shape)})
                for piece in y.split(256):
                    raw.write(memoryview(piece.view(t.int16).cpu().numpy()).cast("B"))
                del piece
            m["file_sha256"]=hashlib.sha256(name.read_bytes()).hexdigest()
            with np.load(name,allow_pickle=False) as z:
                bits=z["bf16_bits"]
                need(bits.shape==(rows,4,6144) and bits.dtype==np.dtype("<u2"),"format")
                need(hashlib.sha256(memoryview(bits).cast("B")).hexdigest()==rec["reference"]["sha256"],"roundtrip")
                del bits
        rec["calls"].append(m)
        del y
    need(rec["input"]==h.digest(*args),"sample input mutated")
    return rec


def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=False,parents=True)
    allocator=os.environ.get("PYTORCH_NPU_ALLOC_CONF")
    need(allocator=="expandable_segments:True","allocator")
    report=dict(base=kit.BASE,head=kit.HEAD,tree=kit.TREE,allocator=allocator,plan=PLAN,
                driver=kit.sha(Path(__file__).read_bytes()),warmup_quartets=WARM,quartets=GROUPS,
                scope="inference_mode, default dispatch, one chip, AA=baseline twice, percentiles nearest rank except p50",
                status="starting",results=[])
    def save():
        report["elapsed"]=round(time.monotonic()-start,3)
        tmp=OUT/"current"
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        tmp.replace(OUT/"result.json")
    save()
    r=kit.prepare(report)
    with r.t.inference_mode():
        for rows,pattern in PLAN:
            report["status"]=pattern+str(rows)
            save()
            report["results"].append(run_case(r,r.post,rows,pattern))
            save()
        report["status"]="sample"
        save()
        report["sample"]=sample(r,r.post)
        report["status"]="complete"
        save()
    for path,rev in ((r.p.A,kit.BASE),(r.p.B,kit.HEAD)):
        r.p.confirm(path,rev)


if __name__=="__main__":
    main()
