# SPDX-License-Identifier: Apache-2.0
"""Single A3, untrained native MAGI-2 blocks 0/1/2. Only the post method varies.

Runs the actual 16-step schedule, two synthetic references and shared seeded
weights under inference_mode. No checkpoint, text encoder or media processing.
A/B and reverse-order repeats. Tracing and copies make these non-timing runs.
"""
from __future__ import annotations
import ast
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import moe_single7 as kit
from moe_single7 import need, sha

OUT = Path("proof/step")
FILES = {"pipeline.py": "db75d8f6dc6b6fd5fe1132cfbdec4cc7c85c01fe",
         "sampler.py": "1909f819969a2f838ae7b8a7db296f3e8472615c"}
ALLOCATION = "expandable_segments:True"


def bind(r, report):
    import direct_magi7 as dm
    root = Path(r.p.SRC).parent
    for name, pin in FILES.items():
        path = (root / name).as_posix()
        need(all(r.p.git(p, "hash-object", path) == pin for p in (r.p.A, r.p.B)), name)
    # No edit is requested. This import supplies a type annotation only.
    dm.namespace(dm.PKG + ".editing", LatentEdit=object)
    sampler = importlib.import_module(dm.PKG + ".sampler")
    pipe = r.p.B / root / "pipeline.py"
    need(Path(sampler.__file__).resolve() == (pipe.parent / "sampler.py").resolve(), "sampler")
    body = ast.parse(pipe.read_bytes()).body
    klass, = [c for c in body if isinstance(c, ast.ClassDef) and c.name == "Magi2VideoPipeline"]
    method, = [f for f in klass.body if isinstance(f, ast.FunctionDef) and f.name == "_prepare_denoise"]
    streams, = [f for f in body if isinstance(f, ast.Assign) and
                any(getattr(s, "id", None) == "_NOISE_STREAMS" for s in f.targets)]
    ns = dict(torch=r.t, sample_noise=sampler.sample_noise, Magi2References=r.data.Magi2References,
              Magi2Sequence=r.data.Magi2Sequence, MAGI2_GENERATION_CONFIG=r.cfg.MAGI2_GENERATION_CONFIG)
    exec(compile(ast.Module(body=[streams, method], type_ignores=[]), str(pipe), "exec"), ns)
    need(ns["_NOISE_STREAMS"] == ("base_video", "base_audio"), "noise labels")
    report["scope"]["stream_labels"] = ns["_NOISE_STREAMS"]
    return ns["_prepare_denoise"], sampler


def layers(r, report):
    t = r.t
    base = r.cfg.Magi2Config()
    need((base.num_layers, base.multimodal_layers, base.moe.layers[0]) == (40, (0, 1, 38, 39), 2), "config")
    cfg = replace(base, num_layers=3, multimodal_layers=(0,1), moe=replace(base.moe, layers=(2,)))
    cfg.validate()
    r.d.seed(710000)
    with t.device(r.d.DEVICE):
        net = r.m.Magi2Transformer(cfg)
    net.to(r.d.DEVICE).eval()
    need(len(net.layers)==3 and net.layout.sp.world_size==net.layout.tp.world_size==1, "layout")
    bank = net.layers[2].mlp.moe_mlp
    r.expert.enable_mhmoe_if_available(net)
    need(bank.supports_npu_experts() and bank.flashinfer is None and not net.layers[2].mlp.use_mhmoe,
         "native experts required")
    need(bank.chunk_rows==250000 and tuple(bank.W_gate_up.shape)==(4096,4096,512), "MoE")
    need([b.mhc_attn.proj.num_modality for b in net.layers] == [3,3,1], "modality layout")
    params = {}
    for i,(name, w) in enumerate(net.named_parameters()):
        params[name] = kit.init_weight(r,w,name,710001+i)
    bias = kit.init_weight(r,bank.router.expert_bias,"router.expert_bias",717801)
    report.update(cfg=asdict(cfg), params=params, router_bias=bias, param_count=sum(v.numel() for v in net.parameters()))
    r.n.synchronize()
    r.n.empty_cache()
    report["after_weights"] = list(map(int, r.n.mem_get_info()))
    need(report["after_weights"][0] > 24 * 1024**3, "insufficient room for 29399 rows")
    return net


def trace_post(r, arm, stats):
    def run(s, out, hp, hr):
        t = r.t
        need(s.shape==(29399,4,6144) and s.dtype==t.bfloat16, "live shape")
        original = t.einsum
        sizes = {"tij,tjc->tic": [], "tn,tc->tnc": []}
        def trace(eq, *args, **kw):
            if eq in sizes:
                sizes[eq].append([len(x) for x in args])
            return original(eq,*args,**kw)
        t.einsum = trace
        try:
            y = r.post[arm](s,out,hp,hr)
        finally:
            t.einsum = original
        n = len(s)
        lengths = [n] if arm=="A" else [min(256,n-i) for i in range(0,n,256)]
        need(all(v==[[i,i] for i in lengths] for v in sizes.values()), "both contractions must take the same tiles")
        stats["post_calls"]+=1
        stats["mix_and_spread_rows"]=lengths
        return y
    return run


def measurement(r, model, prep, sampler, arm, tag):
    t, np = r.t, r.np
    stats = dict(tag=tag, arm=arm, arrays={}, steps=[], post_calls=0)
    def array(name, x):
        a = x.detach().contiguous().cpu().numpy()
        need(np.isfinite(a).all(), "nonfinite " + name)
        stats["arrays"][name]=dict(shape=list(a.shape),dtype=str(a.dtype),sha256=sha(a.tobytes()),nbytes=a.nbytes)
        if tag in ("A","B"):
            np.save(OUT / f"{tag}-{name}.npy",a,allow_pickle=False)
    gen = t.Generator(device="cpu").manual_seed(731230)
    def feat(*shape):
        return t.randn(*shape, generator=gen, dtype=t.float32,device="cpu")
    text, still, clip = feat(128,5120), feat(48,1,64,64), feat(48,7,32,56)
    cond = dict(text=text,ref_audios=[],ref_images=[still],ref_videos=[clip],audio_parents=[],first_frame=None)
    for key,x in (("text",text),("ref-image",still),("ref-video",clip)):
        array(key,x)
    cfg = replace(r.cfg.MAGI2_GENERATION_CONFIG,fps=12.5)
    nf, na = cfg.latent_lengths(2.)
    grid=(nf,32,56)
    need((nf,na,cfg.output_frames(nf),cfg.num_inference_steps)==(7,87,25,16), "input profile")
    ctx=SimpleNamespace(device_str=r.d.DEVICE,_sequence_parallel_size=1,_is_output_rank=False)
    seq,vid,aud,first=prep(ctx,cond,grid=grid,audio_len=na,seed=42,cfg=cfg)
    need(first is None and seq.valid==seq.total==29399, "input pack")
    stats.update(total=seq.total, cfg=asdict(cfg), ref_image=seq.image_spans, ref_video=seq.ref_video_spans)
    for key,x in (("noise-video",vid),("noise-audio",aud),("packed",seq.static_x),
                  ("coords",seq.coords),("modality",seq.modality)):
        array(key,x)
    counters=Counter()
    original={k:getattr(r.backend,k) for k in kit.OPS}
    def wrap(k):
        def op(*a,**kw):
            counters[k]+=1
            return original[k](*a,**kw)
        return op
    def velocity(x,tx,y,ty):
        old=stats["post_calls"]
        uv,ua=seq.forward(model,x,tx,y,ty)
        need(stats["post_calls"]==old+6,"post count")
        stats["steps"].append(dict(i=len(stats["steps"]),t_video=tx.tolist(),t_audio=float(ty),
                                    v_video=r.d.tensor_hash(uv),v_audio=r.d.tensor_hash(ua)))
        return uv,ua
    r.n.reset_peak_memory_stats()
    try:
        for k in original:
            setattr(r.backend,k,wrap(k))
        with kit.install_post(r,trace_post(r,arm,stats)):
            video,audio=sampler.denoise(velocity,video=vid,audio=aud,first_frame=first,steps=16,
                                        video_shift=cfg.shift,audio_shift=cfg.audio_shift)
    finally:
        for k,fn in original.items():
            setattr(r.backend,k,fn)
    r.n.synchronize()
    stats["untimed_max_allocated"]=int(r.n.max_memory_allocated())
    stats["calls"]=dict(counters)
    need(len(stats["steps"])==16 and stats["post_calls"]==96 and counters["npu_fused_infer_attention_score_v2"]==48
         and counters["npu_grouped_matmul"]>=16, "full execution")
    need(tuple(video.shape)==(48,7,32,56) and tuple(audio.shape)==(87,64) and
         video.dtype==audio.dtype==t.float32 and not t.equal(video,vid) and not t.equal(audio,aud), "latent outputs")
    array("video",video)
    array("audio",audio)
    print(tag, stats["post_calls"],stats["calls"],stats["arrays"]["video"]["sha256"],flush=True)
    return stats


def main():
    need(os.environ.get("PYTORCH_NPU_ALLOC_CONF")==ALLOCATION,"allocator environment")
    OUT.mkdir(exist_ok=False,parents=True)
    start=time.monotonic()
    report=dict(status="preflight",base=kit.BASE, head=kit.HEAD, tree=kit.TREE, sources=FILES, arms=[],
                allocator=ALLOCATION, source_sha256=sha(Path(__file__).read_bytes()),
                scope=dict(weights="random, 3 of 40 real blocks and both adapters",condition_seed=731230,noise_seed=42,
                           features="synthetic 128 text, 1024^2 still, silent 2 s 896x512 12.5 fps reference",
                           schedule="original sampler.denoise with Magi2VideoPipeline._prepare_denoise method via AST",
                           shims="unrelated imports, no edit, no service, native attention metadata adapter",
                           exclusions="no text encoder, reference encoders, trained weights, DLO or service"))
    def save():
        report["elapsed"]=round(time.monotonic()-start,3)
        (OUT/"progress.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        (OUT/"progress.json").replace(OUT/"result.json")
    save()
    r=kit.prepare(report)
    prep,sampler=bind(r,report)
    with r.t.inference_mode():
        report["status"]="materializing";save()
        net=layers(r, report)
        print("Weights ready",report["param_count"],report["after_weights"],flush=True)
        for arm,tag in (("A","A"),("B","B"),("B","B2"),("A","A2")):
            report["status"]="running "+tag;save()
            r.n.empty_cache()
            report["arms"].append(measurement(r,net,prep,sampler,arm,tag))
            save()
    a=report["arms"][0]
    for b in report["arms"][1:]:
        need(a["arrays"]==b["arrays"] and a["steps"]==b["steps"],"input, latent or velocity mismatch "+b["tag"])
    for name in a["arrays"]:
        need((OUT/f"A-{name}.npy").read_bytes()==(OUT/f"B-{name}.npy").read_bytes(),"serialized pair")
    for path,rev in ((r.p.A,kit.BASE),(r.p.B,kit.HEAD)):
        r.p.confirm(path,rev)
    report["status"]="complete"
    save()
    print("All stages agree",len(a["arrays"]),"array pairs and",len(a["steps"]),"velocity pairs, repeated",flush=True)


if __name__=="__main__":
    main()
