# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Two local CANNLab A3 chips, synthetic BF16 streams and actual MAGI-2
sequence split/gather, pre, and paired post. No external weights or service.
Run with python3 -B sp30_dual.py in the directory containing the verified files.
"""
import os
import sys
import json
import time
import datetime
import importlib
import subprocess
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
import a3_relays as v
from a3_relays import need

HERE = Path(__file__).resolve().parent
SCRIPT = "c5d15f35ae7e781acd3b94ff3d2d68047e6f2334d8a268c6bfef468a5412afc3"
LENS = (8191, 8192, 8193, 14210)
LEVEL = 8192
CHUNK = 256


def verify_bundle():
    need(v.sha(HERE / "a3_relays.py")==SCRIPT, "driver changed")
    v.plain_sources()
    v.grab_sources()
    v.record["sp2_driver"] = v.sha(Path(__file__))


def prepare_parent():
    verify_bundle()
    v.idle()
    need(os.environ.get("ASCEND_RT_VISIBLE_DEVICES","0,1")=="0,1", "existing mask")
    need(os.environ.get("WORLD_SIZE","1")=="1", "nested group")
    need(not any((HERE/f"sp2-rank-{i}.json").exists() for i in range(2)),"fresh directory")
    p = HERE/"sp2-owner.json"
    need(not p.exists(), "empty output")
    v.record["status"] = "preflight"
    v.OUTPUT=p
    v.save()
    print("SP2 idle and pinned",flush=True)
    env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES="0,1",OMP_NUM_THREADS="2",
             PYTHONDONTWRITEBYTECODE="1",PYTORCH_NPU_ALLOC_CONF="expandable_segments:True")
    for k in ("MAGI2_MHC_FUSION","MAGI2_DETERMINISTIC","MAGI2_NORM_ROPE"):
        env.pop(k,None)
    subprocess.run([sys.executable,"-B","-m","torch.distributed.run","--standalone",
                    "--nnodes=1","--nproc-per-node=2",str(Path(__file__).resolve()),"worker"],
                   env=env,cwd=HERE,check=True)
    a,b=[json.loads((HERE/f"sp2-rank-{i}.json").read_bytes()) for i in range(2)]
    need(a["status"]==b["status"]=="complete" and a["rank"]==0 and b["rank"]==1, "rank completion")
    need(a["weights"]==b["weights"] and a["sp2_driver"]==b["sp2_driver"]==v.record["sp2_driver"],"workers")
    need(len(a["runs"])==len(b["runs"])==4, "case count")
    for n,x,y in zip(LENS,a["runs"],b["runs"],strict=True):
        need(x["input"]==y["input"] and x["local_s"]!=y["local_s"], "replicas or shards")
        need(x["global_hash"]==y["global_hash"] and x["local_hash"]!=y["local_hash"], "global output")
        need(x["sizes"]==y["sizes"]==[n,n] and x["tokens"]==y["tokens"]==2*n, "rows")
        need(x["combined_equal"] and y["combined_equal"],"joined bytes")
    need(len(a["guards"])==len(b["guards"])==11,"guard count")
    print("SP2_PAIRED_OK",len(LENS),"globals",len(a["guards"]),"guard conditions per rank",flush=True)


def run_post(fn, args):
    events = []
    real = v.torch.einsum
    def record(eq, a, b):
        need(a.dtype==b.dtype==v.torch.float32, "contraction dtype")
        need(eq in ("tij,tjc->tic","tn,tc->tnc"),"operand")
        events.append([eq,len(a),len(b)])
        return real(eq,a,b)
    v.torch.einsum = record
    try:
        y=fn(*args)
        v.N.synchronize()
        return y,events
    finally:
        v.torch.einsum=real


def trace_full(args):
    s,out,gate,res=args
    return [["tn,tc->tnc",len(gate),len(out)],["tij,tjc->tic",len(res),len(s)]]


def trace_pr(args):
    if len(args[0])<LEVEL:
        return trace_full(args)
    return [[eq,min(CHUNK,len(args[0])-i),min(CHUNK,len(args[0])-i)]
            for i in range(0,len(args[0]),CHUNK) for eq in ("tij,tjc->tic","tn,tc->tnc")]


def compare_words(a,b):
    t=v.torch
    need(a.shape==b.shape and a.dtype==b.dtype and a.device==b.device==v.DEVICE,"output metadata")
    need(a.shape[1:]==(4,6144),"residual shape")
    # Including the BF16 sign bit, and the FP32 stream case.
    import numpy as np
    for x,y in zip(a.split(256),b.split(256),strict=True):
        xc,yc=x.contiguous().cpu(),y.contiguous().cpu()
        need(t.isfinite(xc).all().item() and t.isfinite(yc).all().item(),"nonfinite")
        need(np.array_equal(xc.view(t.uint8).numpy(),yc.view(t.uint8).numpy()),"byte mismatch")
    return a.numel()*a.element_size()


def guards(r,args):
    s,branch,gate,h=args
    n=len(s)
    need(n==8193,"guard rows")
    controls=(
        ("broadcast-one-gate-row",lambda:(s,branch,gate[:1],h)),
        ("broadcast-one-gate-stream",lambda:(s,branch,gate[:,:1].contiguous(),h)),
        ("broadcast-one-branch-row",lambda:(s,branch[:1],gate,h)),
        ("broadcast-one-residual-row",lambda:(s,branch,gate,h[:1])),
        ("one-residual-destination",lambda:(s,branch,gate,h[:,:1].contiguous())),
        ("only-branch-fp32",lambda:(s,branch.float(),gate,h)),
        ("only-gate-fp32",lambda:(s,branch,gate.float(),h)),
        ("only-residual-fp32",lambda:(s,branch,gate,h.float())),
        ("only-streams-fp32",lambda:(s.float(),branch,gate,h)),
        ("all-fp16",lambda:tuple(x.half() for x in args)),
        ("all-fp32",lambda:tuple(x.float() for x in args)),
    )
    records=[]
    for label,make in controls:
        a=make()
        x, ops=run_post(r.post["A"],a)
        y, now=run_post(r.post["B"],a)
        need(ops==now==trace_full(a) and x.dtype==y.dtype==a[0].dtype, "guard "+label)
        count=compare_words(x,y)
        records.append(dict(name=label,shapes=[list(t.shape) for t in a],dtypes=[str(t.dtype) for t in a],
                            steps=now,bytes_compared=count,differing_bytes=0,output_sha=v.tensor_hash(x)))
        del a,x,y
    return records

def broadcast_bits(t,dist):
    need(t.is_contiguous() and t.element_size()*t.numel()%4==0,"unaligned")
    for a in t.view(-1).view(v.torch.int32).split(8<<20):
        dist.broadcast(a,src=0,group=dist.group.WORLD)


def roundtrip(r,rank,dist,sp,group,n):
    t=v.torch
    z=dict(tokens=2*n,local=n,rank=rank)
    # Inputs are replicated at the SP boundary. Other rank starts with zeros.
    v.seed(431700+n)
    make = t.randn if rank==0 else t.zeros
    x=make((2*n,4,6144),dtype=t.bfloat16,device=v.DEVICE)
    broadcast_bits(x,dist)
    z["input"]=v.tensor_hash(x)
    s,sizes=sp.shard_sequence(x,group=group)
    z["local_s"]=v.tensor_hash(s)
    z["sizes"]=sizes
    need(sizes==[n,n] and s.shape==(n,4,6144) and s.is_contiguous(),"shard")
    need(not r.m._use_npu_mhc_kernels(s) and not r.m._use_mhc_kernels(s) and r.m._use_npu_kernels(s),"route")
    counts=[n,0,0] if rank==0 else [n-400,272,128]
    ctx=SimpleNamespace(sizes=counts)
    z["counts"]=counts
    hp,hr,mixed=r.hc.pre(s,ctx)
    args=(s,mixed,hp,hr)
    need(all(a.dtype==t.bfloat16 for a in args),"pre dtype")
    z["before"]=[v.tensor_hash(a) for a in args]
    x0,a=run_post(r.post["A"],args)
    x1,b=run_post(r.post["B"],args)
    need(a==trace_full(args) and b==trace_pr(args), "dispatch")
    z.update(base_ops=a,head_ops=b,compared=compare_words(x0,x1),local_hash=v.tensor_hash(x0))
    gather=lambda p:sp.gather_sequence(p,sizes,group)
    ga,gb=gather(x0),gather(x1)
    z["global_compared"]=compare_words(ga,gb)
    z["global_hash"]=v.tensor_hash(gb)
    z["own_gather"]=v.tensor_hash(gb[rank*n:(rank+1)*n])
    need(z["own_gather"]==z["local_hash"],"rank order")
    # Stitch the true local operands. Do not attribute rounding from a
    # different projection batch to post. Nothing on this path is timed.
    gm,gp,gr=map(gather,(mixed,hp,hr))
    need([v.tensor_hash(u[rank*n:(rank+1)*n]) for u in (gm,gp,gr)]==z["before"][1:],"operand order")
    whole=r.post["A"](x,gm,gp,gr)
    z["vs_unpartitioned_bytes"]=compare_words(whole,gb)
    z["combined_equal"]=True
    del ga,gb,whole,gm,gp,gr,x0,x1
    if n==8193:
        v.record["guards"]=guards(r,args)
    z["after"]=[v.tensor_hash(t) for t in args]
    need(z["before"]==z["after"] and v.tensor_hash(x)==z["input"],"mutation")
    return z


def launch():
    rank=int(os.environ["LOCAL_RANK"])
    need(rank in (0,1) and os.getenv("RANK")==str(rank) and os.getenv("WORLD_SIZE")=="2","rank")
    need(os.getenv("ASCEND_RT_VISIBLE_DEVICES")=="0,1" and os.getenv("LOCAL_WORLD_SIZE")=="2","local allocation")
    rank_path=HERE/f"sp2-rank-{rank}.json"
    need(not rank_path.exists(),"no replacement")
    v.OUTPUT=rank_path
    verify_bundle()
    import pytest
    import torch
    import torch_npu
    import torch.distributed as dist
    n=torch.npu
    need(n.is_available() and n.device_count()==2,"need both allocated chips")
    n.set_device(rank)
    v.N,v.DEVICE,v.pytest,v.torch=n,torch.device("npu",rank),pytest,torch
    chip=n.get_device_name(rank)
    need(n.current_device()==rank and chip.lower().startswith(("ascend910_93","ascend910c")),"real A3")
    need(not torch.is_autocast_enabled("npu") and not torch.are_deterministic_algorithms_enabled(),"default eager")
    torch.set_num_threads(2)
    free,total=n.mem_get_info()
    need(free>=(32<<30),"insufficient free memory")
    v.record.update(rank=rank,logical_device=str(v.DEVICE),chip=chip,free=int(free),torch=str(torch.__version__),
                    torch_npu=str(torch_npu.__version__),python=sys.version,runs=[],guards=[])
    v.save()
    os.chdir(v.B)
    v.prepare_imports()
    r=v.setup(v.record)
    sp=importlib.import_module(v.PKG+".parallel")
    need(r.m._A3_MHC_POST_MIN_ROWS==LEVEL and r.m._A3_MHC_POST_CHUNK_ROWS==CHUNK,
         "production constants")
    need(r.hc.proj.tp_group.world_size==1 and r.m.shard_sequence is sp.shard_sequence,"post-only SP")
    v.save()
    dist.init_process_group("hccl",init_method="env://",timeout=datetime.timedelta(minutes=6))
    try:
        need(dist.get_backend()=="hccl" and dist.get_rank()==rank and dist.get_world_size()==2,"HCCL")
        g=sp.Magi2ParallelGroup(dist.group.WORLD,2,rank)
        token=torch.tensor([rank+1],device=v.DEVICE,dtype=torch.int32)
        dist.all_reduce(token,group=dist.group.WORLD)
        n.synchronize()
        need(token.item()==3,"collective")
        v.record.update(backend="hccl",members=2,control=int(token.item()),grad="no_grad")
        with torch.no_grad():
            for p in r.hc.parameters():
                broadcast_bits(p,dist)
        for name,p in r.hc.named_parameters():
            v.record["weights"]["hc."+name]["sha256"]=v.tensor_hash(p)
        # Initialization of the pre-adapter was checked in the single-device
        # driver. No pre-adapter invocation in the SP2 operator control.
        v.record["weights"]={k:a for k,a in v.record["weights"].items() if k.startswith("hc.")}
        with torch.no_grad():
            for rows in LENS:
                v.clean(r)
                z=roundtrip(r,rank,dist,sp,g,rows)
                v.record["runs"].append(z)
                v.save()
                print("SP2_RANK_OK",rank,rows,z["global_hash"][:12],len(z["head_ops"]),flush=True)
        n.synchronize()
    finally:
        dist.destroy_process_group()
    v.record["status"]="complete"


if __name__=="__main__":
    try:
        if sys.argv[1:]==["worker"]:
            launch()
        else:
            need(not sys.argv[1:],"usage: python3 -B sp30_dual.py")
            prepare_parent()
            v.record["status"]="complete"
    except Exception as exc:
        v.record.update(status="failed",reason=str(exc)[:400])
        raise
    finally:
        v.record["end"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
        v.save()
