"""Independent eager dispatch & contracted-bit probes, no trained model or accelerator substitution."""
from pathlib import Path
import hashlib,sys,os,json,ast,types,traceback
from trial_v7 import get_operator, inputs, torch, N, digest, require, DEVICE, DT
from prep7 import V,ROOT,SRC
from matrix7 import run_shape, save, cleanup
root=Path(os.getenv("LITE_ROOT",str(ROOT)))
out=V/"default"
out.mkdir(exist_ok=False)
os.environ["MAGI2_DETERMINISTIC"]="0"
os.environ["MAGI2_MHC_FUSION"]="0"
base=root/"base"
head=root/"head"
require(N.is_available() and N.device_count()==1 and N.get_device_name(0)=="Ascend910_9362","actual A3")
N.set_device(0)
torch.set_num_threads(4)
chip=N.get_device_name(0)
report=dict(status="started",chip=chip,source={},guard={},tests=[])
def finish():
    save(out/"audit.json",report)
def guard_source(path,funcs,names):
    content=path.read_bytes()
    report["source"][str(path.relative_to(head))]=hashlib.sha256(content).hexdigest()
    nodes=[]
    for n in ast.parse(content).body:
        if isinstance(n,ast.FunctionDef) and n.name in funcs: nodes.append(n)
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets): nodes.append(n)
    return compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec")
def configure(ops):
    try:
        from vllm.triton_utils import HAS_TRITON, tl
        origin="vllm.triton_utils"
    except ImportError:
        try:
            import triton.language as tl
            HAS_TRITON=True
            origin="triton.language directly (vllm unavailable)"
        except ImportError:
            HAS_TRITON=False
            tl=None
            origin="no triton installed"
    mod=types.ModuleType("magi_operator.layers.npu.mhc_kernels")
    mod.__dict__.update(torch=torch,tl=tl,HAS_TRITON=HAS_TRITON)
    exec(guard_source(head/"vllm_omni/platforms/npu/__init__.py",{"is_a5"},set()),mod.__dict__)
    exec(guard_source((head/SRC).parent/"layers/npu/mhc_kernels.py",{"mhc_kernels_supported"},
                {"_cann","extract_slice","_FORMAT_ND","_MAX_TOKENS"}),mod.__dict__)
    for p in ("magi_operator","magi_operator.layers","magi_operator.layers.npu"):
        sys.modules[p]=types.ModuleType(p)
        sys.modules[p].__path__=[]
    sys.modules[mod.__name__]=mod
    report["guard"].update(origin=origin,has_triton=HAS_TRITON,extract_slice=mod.extract_slice is not None,
                           is_a5=mod.is_a5(DEVICE),device_name=chip)
    os.environ.pop("MAGI2_MHC_FUSION",None)
    os.environ.pop("MAGI2_DETERMINISTIC",None)
    probe=torch.empty(8192,4,6144,device=DEVICE,dtype=DT)
    for key,op in ops.items():
        ns=op.__globals__
        ns["__package__"]="magi_operator"
        enabled=ns["_use_npu_kernels"](probe)
        fused=ns["_use_npu_mhc_kernels"](probe)
        report["guard"][key]=dict(kernel_enabled=enabled,fused=fused,supported=mod.mhc_kernels_supported(probe))
        require(enabled and not fused,"unexpected A5 dispatch")
    del probe
    finish()
@torch.no_grad()
def run():
    ops={k:get_operator(d,arm) for k,d,arm in [("A",base,"baseline"),("B",head,"candidate")]}
    configure(ops)
    cleanup()
    # Additional lighter multi-reference estimate: 10s + one 1024^2 reference + a 4s silent clip.
    row=dict(rows=32068,seed=125000+32068,role="default_guard_optimized",status="running",warmups=[],pairs=[])
    run_shape(row,ops,out/"rows-32068.json")
    save(out/"rows-32068.json",row)
    report["moderate"]=row["status"]
    print("default",row["status"],row.get("medians",{}),flush=True)
    cleanup()
    for i,mode in enumerate(["inference","noncontig-out","strided-gates","broadcast","broadcast-gate",
                              "residual-stride","fp32-out","fp32-mix","deterministic-env","deterministic-torch",
                              "grad-mode","autocast","short","empty","one","signed-zero"]):
        t={"short":8191,"empty":0,"one":1}.get(mode,8193)
        x,y,p,m=inputs(max(1,t),33100+i,mode=="residual-stride")
        x,y,p,m=(tens[:t] for tens in (x,y,p,m))
        if mode=="noncontig-out": y=x[:,0]
        if mode=="strided-gates": p,m=p.t().contiguous().t(),m.transpose(1,2)
        if mode=="broadcast": y=y[:1]
        if mode=="broadcast-gate": p=p[:1]
        if mode=="fp32-out": y=y.float()
        if mode=="fp32-mix": m=m.float()
        if mode=="signed-zero":
            x[::2].fill_(-0.0)
            y[::3].fill_(0.0)
        args=(x,y,p,m)
        if mode=="deterministic-env": os.environ["MAGI2_DETERMINISTIC"]="1"
        if mode=="deterministic-torch": torch.use_deterministic_algorithms(True)
        expected=mode in ("inference","noncontig-out","strided-gates","signed-zero")
        case=dict(mode=mode,t=t,seed=33100+i,tiled=expected)
        report["tests"].append(case)
        from contextlib import nullcontext
        from matrix7 import guarded
        try:
            ctx={"grad-mode":torch.enable_grad,"inference":torch.inference_mode,
                 "autocast":lambda:torch.autocast("npu",dtype=DT)}.get(mode,nullcontext)
            with ctx():
                a,asizes=guarded(ops["A"],args)
                b,bsizes=guarded(ops["B"],args)
            same=bool(torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))
            case.update(A=asizes,B=bsizes,shape=list(b.shape),dtype=str(b.dtype),exact=same)
            case["ok"]=bool(same and (asizes==[t]) and (bsizes==([256]*32+[1] if expected else [t])))
            del a,b
        except Exception as exc:
            case.update(ok=False,error=repr(exc)[:600],trace=traceback.format_exc()[-850:])
        finally:
            os.environ.pop("MAGI2_DETERMINISTIC",None)
            if mode=="deterministic-torch": torch.use_deterministic_algorithms(False)
        print(mode,case["ok"],case.get("error","")[:200],flush=True)
        del args,x,y,p,m
        finish()
    report["status"]="complete"
    report["passed"]=all(c["ok"] for c in report["tests"]) and report["moderate"]=="passed"
try:
    run()
except Exception:
    report.update(status="error",trace=traceback.format_exc()[-2500:])
    raise
finally:
    finish()
if not report["passed"]: raise SystemExit(1)
