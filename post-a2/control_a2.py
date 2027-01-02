# SPDX-License-Identifier: Apache-2.0
"""Check MAGI-2 #13339's fallback on one real Ascend 910B2C.
Counterbalanced repeated timings with an identical baseline and an isolated getter cache control. Uses real device identity. Runs no model weights or services.
"""
import gc
import math
import inspect
from statistics import median
import hashlib
import importlib
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace

HEAD = "abcf483fc84e87ab4db29ca1a8167c593397d569"
TREE = "10d3ccb870ae34851af25c8459075934922bd97d"
ARCHIVE = Path(__file__).resolve().parent / "omni-abcf483f-lf.zip"
ARCHIVE_SHA256 = "964a787d29355ecc437e91e1c24e50eb0b8b97effa429777d2e3363ea84376da"
TEST = "tests/diffusion/models/magi2/test_magi2_npu.py"
SRC = "vllm_omni/diffusion/models/magi2/modeling.py"
PKG = "vllm_omni.diffusion.models.magi2"
TEST_CASE = "test_base_a3_mhc_post_chunking"
REPORT = Path(tempfile.mkdtemp(prefix="magi2-13339-a2-", dir=os.getcwd())).resolve()
B = REPORT / "sources"
OUTPUT = REPORT / "result.json"
record = dict(head=HEAD, tree=TREE, status="started", selected=[], checks=[], adapters=[], source={},
              started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def need(value, message):
    if not value:
        raise RuntimeError(message)


def save():
    OUTPUT.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plain_sources():
    need(sys.platform.startswith("linux"), "Linux Ascend runtime required")
    need(sha(ARCHIVE) == ARCHIVE_SHA256, "unexpected source archive")
    with zipfile.ZipFile(ARCHIVE, "r") as zf:
        need(zf.comment == HEAD.encode("ascii"), "unexpected Git archive revision")
        members = [item for item in zf.infolist() if not item.is_dir()]
        need(len(members) == len({m.filename for m in members}) == 85, "archive inventory")
        for m in members:
            p = B / m.filename
            need(B in p.resolve().parents and (m.external_attr >> 16) & 0o170000 != 0o120000, "path")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(zf.read(m))
    record["archive"] = ARCHIVE_SHA256
    record["driver"] = sha(Path(__file__))


def sample_allocation():
    smi=subprocess.check_output(["npu-smi","info"],text=True,timeout=30)
    lines=smi.splitlines()
    devices=[(i,re.search(r"\|\s*(\d+)\s+910B2C\s*\|\s*OK",line)) for i,line in enumerate(lines)]
    devices=[(i,m.group(1)) for i,m in devices if m]
    need(len(devices)==1,"one healthy 910B2C")
    i,n=devices[0]
    vals=[s.strip() for s in lines[i+1].split("|") if s.strip()]
    counts=re.fullmatch(r"(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)",vals[-1])
    need(counts is not None,"unrecognized memory status")
    util,used,total=map(int,counts.groups())
    marker=next(i for i,t in enumerate(lines) if "process id" in " ".join(t.lower().split()))
    procs=[r for r in lines[marker+1:] if re.match(rf"\|\s*{n}\s+0\s*\|\s*\d+",r)]
    return dict(health="OK",used_mb=used,total_mb=total,ai_core_pct=util,active=len(procs))


def idle():
    rec=sample_allocation()
    need(rec["active"]==0 and rec["ai_core_pct"]==0 and rec["total_mb"]-rec["used_mb"]>52*1024,"idle 910B2C required")
    smi=subprocess.check_output(["npu-smi","info"],text=True,timeout=30)
    need("No running processes found in NPU" in smi,"idle indication")
    record["before_device"]=rec
    record["allocator_limit_fraction"]=0.12
    record["smi"]=next(t.strip(" |") for t in smi.splitlines() if "npu-smi" in t)


def sample_solo():
    rec=sample_allocation()
    need(rec["active"]==1 and rec["total_mb"]-rec["used_mb"]>40*1024,"another job active or insufficient free HBM")
    return rec


def namespace(name, package=False, **attributes):
    need(name not in sys.modules, "preloaded module: " + name)
    module = ModuleType(name)
    module.__spec__ = ModuleSpec(name, loader=None, is_package=package)
    if package:
        module.__path__ = [str(B.joinpath(*name.split(".")))] if name.startswith("vllm_omni") else []
        module.__spec__.submodule_search_locations = module.__path__
    module.__dict__.update(attributes)
    sys.modules[name] = module
    if "." in name:
        parent, child = name.rsplit(".", 1)
        setattr(sys.modules[parent], child, module)
    record["adapters"].append(name)


def unsupported(*args, **kwargs):
    raise RuntimeError("An out-of-scope layer was called")


class UnusedOp:
    __call__ = unsupported
    forward = unsupported


def prepare_imports():
    # The previous A3 image had Triton-Ascend but not vllm. Preserve the real
    # CANN extension when available. An absent Triton cannot launch any kernel.
    if importlib.util.find_spec("triton") is not None:
        import triton
        import triton.language as tl

        has_triton = True
    else:
        triton = SimpleNamespace(jit=lambda fn: unsupported)
        tl = SimpleNamespace(constexpr=object)
        has_triton = False
    record["triton"] = getattr(triton, "__version__", None)
    namespace("vllm", True)
    namespace("vllm.logger", init_logger=logging.getLogger)
    namespace("vllm.triton_utils", HAS_TRITON=has_triton, tl=tl, triton=triton)
    namespace("vllm_omni", True)
    platform = SimpleNamespace(is_npu=N.is_available, is_musa=lambda: False, is_cuda=lambda: False)
    namespace("vllm_omni.platforms", True, current_omni_platform=platform)
    for suffix in ("diffusion", "diffusion.models", "diffusion.attention", "diffusion.attention.backends",
                   "diffusion.layers"):
        namespace("vllm_omni." + suffix, True)
    namespace("vllm_omni.diffusion.attention.backends.abstract", AttentionMetadata=unsupported)
    namespace("vllm_omni.diffusion.attention.layer", Attention=unsupported)
    namespace("vllm_omni.diffusion.layers.swiglu7", SwiGLU7=UnusedOp)
    namespace("vllm_omni.diffusion.layers.rope", apply_rotary_emb_torch_npu=unsupported)
    namespace("vllm_omni.diffusion.layers.mhc", MHCMix=UnusedOp, MHCPostResidual=UnusedOp)
    # The current layout imports MoE head types and helpers while defining classes.
    # This run never calls MoE or HCCL. Fail if such a helper runs.
    namespace("vllm_omni.diffusion.distributed", True)
    namespace("vllm_omni.diffusion.distributed.mh_moe_head_groups",
              MoEParallelGroup=unsupported, get_head_group_layout=unsupported,
              get_head_group_processes=unsupported, get_moe_ep_group=unsupported)
    sys.path.insert(0, str(B))



def load_real():
    model = importlib.import_module(PKG + ".modeling")
    platform = importlib.import_module("vllm_omni.platforms.npu")
    kernels = importlib.import_module(PKG + ".layers.npu.mhc_kernels")
    modules = [(SRC, model), ("tests/helpers/mark.py", importlib.import_module("tests.helpers.mark")),
               ("vllm_omni/platforms/npu/__init__.py", platform),
               (str(Path(SRC).parent / "layers/npu/mhc_kernels.py"), kernels)]
    for key, mod in modules:
        need(Path(mod.__file__).resolve() == B / key, key)
        record["source"][key] = sha(B / key)
    record["source"][TEST] = sha(B / TEST)
    record["source"]["pyproject.toml"] = sha(B / "pyproject.toml")
    need(Path(model.Magi2HyperConnection.post.__code__.co_filename).resolve() == B / SRC, "post")
    need(kernels.is_a5 is platform.is_a5 and not platform.is_a5(DEVICE), "unexpected A5")
    return model



class Cases:
    def pytest_collection_finish(self,session):
        for case in session.items:
            need(Path(case.path).resolve()==B/TEST,"wrong file")
            record["selected"].append(dict(name=case.name,marks=sorted(m.name for m in case.iter_markers())))

    def pytest_runtest_logreport(self,report):
        if report.when=="call" or report.skipped or report.failed:
            record["pytest"].append(dict(name=report.nodeid.split("::")[-1],outcome=report.outcome,
                                          reason=str(report.longrepr)[-250:] if report.skipped else ""))


def run_test(model):
    record["pytest"]=[]
    argv=["--noconftest", "-p","no:cacheprovider", "-c",str(B/"pyproject.toml"), "-o","addopts=", "--strict-markers", "-sv", "--tb=short",
          "--junitxml="+str(REPORT/"pytest.xml"), "-m","core_model and npu and A2", "-k","test_base_npu_kernel_selection or test_base_a3_mhc_post_chunking",str(B/TEST)]
    before=N.get_device_name
    record["pytest_rc"]=int(pytest.main(argv, plugins=[Cases()]))
    save()
    outcomes={x["name"]:x["outcome"] for x in record["pytest"]}
    need(record["pytest_rc"]==0 and outcomes=={"test_base_npu_kernel_selection":"passed",TEST_CASE:"skipped"},"selection")
    need(len(record["selected"])==2 and record["chip"] in next(x["reason"] for x in record["pytest"] if x["name"]==TEST_CASE),"skip reason")
    need(N.get_device_name is before and N.get_device_name(0)==record["chip"],"name changed")
    need(model._A3_MHC_POST_MIN_ROWS==8192 and model._A3_MHC_POST_CHUNK_ROWS==256,"threshold leak")


def digest(t):
    h = hashlib.sha256()
    for tile in t.split(512):
        cpu = tile.contiguous().cpu()
        need(bool(torch.isfinite(cpu).all()), "non-finite tensor")
        h.update(cpu.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


BASE = "988fd0d986a03cef800f85d28f768824c781265b"
BASE_FILE = ARCHIVE.with_name("base-988fd0d9-lf.zip")
BASE_SUM = "74eea49a73161332e046dceac215b050ab9e7d84375a879a9d5199de01bc5807"
GIT_BLOBS = {"A":"28a40f57935b723b943929edfcf0e34cc7d03fae","B":"43e58d7dfa762059fd6e5a37b2efe1fd14361b87"}
POST = {"A": "fec7a807ba106b82f3e2d108740eafc9bc36e0a5d1ae5f33127c5a726a35cbdb",
        "B": "1c58b22529353c54b632c395bd37a74e225fac02e7c6bcf12099f7d942a567e4"}
PRE = "0aad6dd727342a7684e886213724d2076caeef7c10f839fc9bf7e6b4131b9c90"
PARAM = 421100


def grab_sources():
    need(sha(BASE_FILE)==BASE_SUM, "base archive sha256")
    with zipfile.ZipFile(BASE_FILE) as z:
        need(z.comment == BASE.encode("ascii") and SRC in z.namelist(), "base archive revision")
        raw = {"A":z.read(SRC), "B":(B/SRC).read_bytes()}
    for key, value in raw.items():
        need(hashlib.sha1(b"blob %d\0" % len(value) + value).hexdigest()==GIT_BLOBS[key], "wrong "+key+" source")
    (B/SRC).with_name("_factor_A.py").write_bytes(raw["A"])
    record.update(base=BASE, objects=GIT_BLOBS, baseline_archive=BASE_SUM,
                  factor_sha={k:hashlib.sha256(data).hexdigest() for k,data in raw.items()})
    save()

def seed(value):
    torch.manual_seed(value)
    N.manual_seed_all(value)


def tensor_hash(x):
    h = hashlib.sha256()
    for z in x.split(512):
        buf = z.contiguous().view(torch.uint8).cpu().numpy()
        h.update(memoryview(buf).cast("B"))
    return h.hexdigest()


def paired(current, report):
    ref = importlib.import_module(PKG + "._factor_A")
    need(Path(ref.__file__).resolve()==(B/SRC).with_name("_factor_A.py"), "reference file")
    mods = {"A":ref,"B":current}
    post = {k:mod.Magi2HyperConnection.post for k,mod in mods.items()}
    pc = {k:hashlib.sha256(inspect.getsource(op).encode()).hexdigest() for k,op in post.items()}
    pre = {k:hashlib.sha256(inspect.getsource(mod.Magi2HyperConnection.pre).encode()).hexdigest() for k,mod in mods.items()}
    report.update(post=pc, pre=pre)
    need(pc==POST and pre["A"]==pre["B"]==PRE,"dispatched implementation differs")
    return post


def count_diff(ref,val):
    need(ref.shape==val.shape and ref.dtype==val.dtype==torch.bfloat16 and ref.device==val.device==DEVICE,"output")
    return int(torch.stack([torch.count_nonzero(x.view(torch.int16)!=y.view(torch.int16))
                            for x,y in zip(ref.split(512),val.split(512),strict=True)]).sum().item())



def controls(ops):
    import types,functools
    op=ops["B"]
    need(op.__globals__["torch"] is torch and op.__closure__ is None,"post globals")
    lib=types.ModuleType("torch_isolated")
    lib.__dict__.update(vars(torch))
    nlib=types.ModuleType("npu_isolated")
    nlib.__dict__.update(vars(N))
    getter=functools.lru_cache(8)(N.get_device_name)
    need(getter(0)==record["chip"],"warm")
    nlib.get_device_name=getter
    lib.npu=nlib
    op_d=types.FunctionType(op.__code__,dict(op.__globals__,torch=lib),op.__name__,op.__defaults__,op.__closure__)
    need(op_d.__code__ is op.__code__ and torch.npu is N and N.get_device_name is not getter,"isolation")
    op_d.__annotations__=op.__annotations__
    ops.update(C=ops["A"],D=op_d)
    record["arms"]={"A":"base","C":"the same base function","B":"unchanged head","D":"head body with isolated cached real get_device_name"}
    timings=[]
    for j in range(8):
        for name,fn in ([("direct",N.get_device_name),("cached",getter)] if j%2==0 else [("cached",getter),("direct",N.get_device_name)]):
            t0=time.perf_counter_ns()
            for _ in range(512): actual=fn(0)
            total=time.perf_counter_ns()-t0
            need(actual==record["chip"],"name")
            timings.append(dict(key=name,each_ns=total/512))
    record["host_getter"]=timings
    return getter


def run_block(ops,rows,getter):
    import random
    gc.collect()
    N.synchronize()
    N.empty_cache()
    need(N.mem_get_info()[0]>(40<<30),"free HBM")
    seed(20270101+rows)
    data=dict(device=DEVICE,dtype=torch.bfloat16)
    s=torch.randn(rows,4,6144,**data)
    out=torch.randn(rows,6144,**data)
    gate=(2*torch.rand(rows,4,device=DEVICE)).bfloat16()
    res=torch.randn(rows,4,4,device=DEVICE).softmax(-1).bfloat16()
    args=(s,out,gate,res)
    before=[tensor_hash(t) for t in args]
    gold=ops["A"](*args)
    N.synchronize()
    d=dict(rows=rows,seed=20270101+rows,inputs=before,expected=digest(gold),warm=[],blocks=[])
    prior=getter.cache_info()
    start,end=N.Event(enable_timing=True),N.Event(enable_timing=True)
    orders=["ABDC","BCAD","CDBA","DACB"]
    rng=random.Random(13339+rows)
    for b in range(9):
        record["solo_checks"].append(sample_solo())
        rng.shuffle(orders)
        block=[]
        for line in orders:
            series=[]
            for arm in line:
                fn=ops[arm]
                N.synchronize()
                t0=time.perf_counter_ns()
                start.record()
                y=fn(*args)
                end.record()
                N.synchronize()
                ns=time.perf_counter_ns()-t0
                ms=float(start.elapsed_time(end))
                diff=count_diff(gold,y)
                need(diff==0 and ms>0 and ns>0 and math.isfinite(ms),"mismatch")
                del y
                series.append(dict(arm=arm,device_ms=ms,wall_ns=ns,different_bf16=diff))
            block.append(series)
        if b==0: d["warm"]=block
        else: d["blocks"].append(block)
    d["hits"]=getter.cache_info().hits-prior.hits
    d["misses"]=getter.cache_info().misses-prior.misses
    need(d["hits"]==(0 if rows<8192 else 36) and d["misses"]==0,"unexpected getter count")
    need(before==[tensor_hash(x) for x in args],"mutation")
    d["median_us"]={arm:median(c["device_ms"]*1e3 for block in d["blocks"] for series in block for c in series if c["arm"]==arm) for arm in "ABCD"}
    print("BLOCK",rows,d["hits"],d["median_us"],flush=True)
    return d


def main():
    global torch,N,DEVICE,pytest
    print("Evidence",REPORT,flush=True)
    sys.dont_write_bytecode=True
    idle()
    plain_sources()
    grab_sources()
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]="1"
    for key in ("MAGI2_MHC_FUSION","MAGI2_DETERMINISTIC","PYTEST_ADDOPTS","PYTEST_PLUGINS"):
        os.environ.pop(key,None)
    import torch
    import torch_npu
    import pytest
    N=torch.npu
    need(N.is_available() and N.device_count()==1,"requires one physical device")
    N.set_device(0)
    DEVICE=torch.device("npu:0")
    N.set_per_process_memory_fraction(record["allocator_limit_fraction"],0)
    chip=N.get_device_name(0)
    record.update(chip=chip,torch=str(torch.__version__),torch_npu=str(torch_npu.__version__),
                  pytest=pytest.__version__,python=sys.version,logical=N.current_device())
    need(chip=="Ascend910B2C","device identity")
    torch.set_num_threads(1)
    os.chdir(B)
    prepare_imports()
    model=load_real()
    ops=paired(model,record)
    getter=controls(ops)
    record["timing"]=[]
    record["solo_checks"]=[]
    with torch.inference_mode():
        for n in (8193,8191,12132,8192):
            record["solo_checks"].append(sample_solo())
            record["timing"].append(run_block(ops,n,getter))
            record["solo_checks"].append(sample_solo())
            save()
    N.synchronize()
    N.empty_cache()
    record["after_checks"]=sample_solo()
    record["status"]="complete"


if __name__=="__main__":
    try:
        main()
    except Exception as e:
        record.update(status="failed",reason=str(e)[:400])
        raise
    finally:
        record["ended"]=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save()
        print(record["status"])
