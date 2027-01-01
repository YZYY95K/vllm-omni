# SPDX-License-Identifier: Apache-2.0
"""Re-run the actual abcf483f MAGI-2 A3 test on an idle, assigned Ascend 910C.

Run as a fresh Python process next to the unmodified source archive. This
test does not download anything, install packages or serve a model.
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
REPORT = Path(tempfile.mkdtemp(prefix="magi2-13339-a3-", dir=os.getcwd())).resolve()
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


def idle():
    # CANNLab 910C has one package with two chips. Correlate both npu-smi
    # views with the original allocation before any torch/NPU import.
    allocated = os.environ.get("ASCEND_VISIBLE_DEVICES", "").split(",")
    need(len(allocated) == 2 and all(x.isdigit() for x in allocated), "expected 910C allocation")
    physical = list(map(int, allocated))
    need(len(set(physical)) == 2, "duplicate allocation")
    mapping = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=30)
    smi = subprocess.check_output(["npu-smi", "info"], text=True, timeout=30)
    rows = re.findall(r"(?m)^[ \t]*(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]+Ascend910\b", mapping)
    chips = sorted([tuple(map(int, v)) for v in rows if int(v[3]) in physical], key=lambda v: v[2])
    need(len(chips) == 2 and [c[2] for c in chips] == [0, 1] and {c[1] for c in chips} == {0, 1}
         and [c[3] for c in chips] == sorted(physical), "assigned chip map")
    package = chips[0][0]
    need(chips[1][0] == package, "expected both chips of one package")
    health = re.findall(rf"\|\s*{package}\s+Ascend910\s*\|\s*([^|\s]+)\s*\|", smi)
    need(health == ["OK", "OK"], "package health missing or degraded")
    for _, chip, _, phy in chips:
        need(re.search(rf"(?m)^\|[ \t]*{package}\s+Ascend910\s*\|\s*OK\s*\|[^\n]*\n\|\s*{chip}\s+{phy}\s*\|", smi),
             "unverified chip health mapping")
    lines = smi.splitlines()
    cut = next((i for i, x in enumerate(lines) if "process id" in " ".join(x.lower().split())), None)
    need(cut is not None, "unrecognized process table")
    body = [x.strip("| \t") for x in lines[cut + 1:] if x.strip().startswith("|") and x.strip("| \t")]
    need(body and all(re.fullmatch(r"No running processes found in NPU\s+\d+", x) for x in body),
         "cannot confirm idle allocation")
    need(any(re.fullmatch(rf"No running processes found in NPU\s+{package}", x) for x in body),
         "no idle record for the assigned package")
    record["allocation"] = dict(mapped_chips=len(chips), package_idle=True, health=health)
    record["driver_header"] = next((s.strip("| ") for s in lines if "npu-smi" in s.lower()), "")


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
    # This run uses Magi2ParallelGroup and HCCL directly. Fail if an MoE helper runs.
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


class Selection:
    def pytest_collection_finish(self, session):
        for item in session.items:
            record["selected"].append(dict(node=item.nodeid, marks=sorted(m.name for m in item.iter_markers())))
            need(Path(item.path).resolve() == (B / TEST).resolve(), "test path")

    def pytest_runtest_logreport(self, report):
        if report.when == "call":
            record["test_call"] = report.outcome


def run_test(model):
    argv = ["--noconftest", "-p", "no:cacheprovider", "-c", str(B / "pyproject.toml"),
            "-o", "addopts=", "--strict-markers", "-sv", "--tb=short",
            "--junitxml=" + str(REPORT / "pytest.xml"), "-m", "core_model and npu and A3", str(B / TEST)]
    op = model.Magi2HyperConnection.post
    record["pytest_rc"] = int(pytest.main(argv, plugins=[Selection()]))
    save()
    need(record["pytest_rc"] == 0 and record.get("test_call") == "passed", "pytest failed or skipped")
    selected = record["selected"]
    need(len(selected) == 1 and selected[0]["node"].endswith("::" + TEST_CASE), "wrong A3 selection")
    need({"core_model", "A3", "npu", "cards_1"} <= set(selected[0]["marks"]), "missing test marks")
    need(model.Magi2HyperConnection.post is op and model._A3_MHC_POST_MIN_ROWS == 8192
         and model._A3_MHC_POST_CHUNK_ROWS == 256, "pytest state leaked")



def checked_pytest(model):
    # Profile entries to the unmodified test's inner check. No name, tensor,
    # mark, einsum or production operator is replaced by this driver.
    original = N.get_device_name
    calls = []
    code_path = str(B / TEST)
    def trace(frame, event, arg):
        if event == "call" and frame.f_code.co_name == "check" and frame.f_code.co_filename == code_path:
            calls.append(dict(rows=frame.f_locals["rows"], expected=frame.f_locals["chunks"],
                              name=N.get_device_name(N.current_device()), original=N.get_device_name is original))

    need(sys.getprofile() is None, "unexpected external profiler")
    sys.setprofile(trace)
    try:
        run_test(model)
    finally:
        sys.setprofile(None)
        record["pytest_checks"] = calls
        save()
    need(N.get_device_name is original and len(calls) == 14, "test did not restore the device name")
    need(all(c["original"] and c["name"] == record["chip"] for c in calls[:11]), "early override")
    need(all(not c["original"] for c in calls[11:]), "selector checks")
    need([c["name"] for c in calls[11:]] == ["Ascend910_9362", "Ascend910C", "Ascend910B3"], "selector names")
    need([c["expected"] for c in calls[:4]] == [[8], [8, 1], [8, 8], [8, 8, 1]], "test boundary")


def real_boundary(model, rows):
    # Default dispatch with production thresholds. Trace Python line entries
    # only to confirm the number of rows copied by the actual chunk loop.
    need(N.mem_get_info()[0] > (20 << 30), "insufficient free memory")
    need(all(k not in os.environ for k in ("MAGI2_DETERMINISTIC", "MAGI2_MHC_FUSION")), "pytest fixture leak")
    seed = 20261230 + rows
    torch.manual_seed(seed)
    data = {"device": DEVICE, "dtype": torch.bfloat16}
    with torch.inference_mode():
        s = torch.randn(rows, 4, 6144, **data)
        out = torch.randn(rows, 6144, **data)
        gate = (2 * torch.rand(rows, 4, device=DEVICE)).bfloat16()
        res = torch.randn(rows, 4, 4, device=DEVICE).softmax(-1).bfloat16()
        need(model._use_npu_kernels(s) and not model._use_npu_mhc_kernels(s), "unexpected dispatch")
        tensors = (s, out, gate, res)
        before = [digest(t) for t in tensors]
        spread = torch.einsum("tn,tc->tnc", gate.float(), out.float())
        expected = (torch.einsum("tij,tjc->tic", res.float(), s.float()) + spread).to(s.dtype)
        del spread
        op = model.Magi2HyperConnection.post
        chunks = []
        def local_trace(frame, event, arg):
            if event == "line" and frame.f_lineno == 1381:
                part = frame.f_locals["part"]
                chunks.append(min(rows, part.stop) - part.start)
            return local_trace
        def trace(frame, event, arg):
            if frame.f_code is op.__code__ and event == "call":
                return local_trace
        need(sys.gettrace() is None, "unexpected external tracer")
        sys.settrace(trace)
        try:
            actual = op(*tensors)
        finally:
            sys.settrace(None)
        N.synchronize()
        expected_plan = [] if rows < 8192 else [min(rows - start, 256) for start in range(0, rows, 256)]
        need(expected_plan == chunks, "unexpected chunk plan")
        need(actual.device == DEVICE and actual.shape == s.shape and actual.dtype == s.dtype, "output")
        need(before == [digest(t) for t in tensors], "input changed")
        errors = sum(int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item())
                     for a, b in zip(actual.split(512), expected.split(512), strict=True))
        v = dict(rows=rows, chunks=chunks, seed=seed, inputs=before, expected=digest(expected),
                 actual=digest(actual), different_bf16=errors, finite=True)
        record["checks"].append(v)
        save()
        need(errors == 0 and v["expected"] == v["actual"], "output mismatch")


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


def init_weight(r, x, name, seed):
    # Bound allocation and use a single random stream per whole parameter.
    # Neither routed bank is replicated or expanded from a prototype expert.
    t = r.t
    need(x.device == r.d.DEVICE and x.is_contiguous(), "weight layout: " + name)
    r.d.seed(seed)
    norm = name.endswith("norm.weight")
    std = (0.6 / math.sqrt(x.shape[-1])) if x.ndim >= 2 else 0.02
    digest = hashlib.sha256()
    for part in x.view(-1).split(1 << 24):
        if norm:
            part.fill_(1)
        else:
            part.copy_(t.randn(part.numel(), dtype=t.float32, device=r.d.DEVICE).mul_(std))
        raw = part.view(t.uint8).cpu().numpy()
        digest.update(memoryview(raw))
        del raw
    result = dict(shape=list(x.shape), dtype=str(x.dtype), seed=seed,
                  init="unit" if norm else "normal", std=None if norm else std,
                  bytes=x.numel() * x.element_size(), sha256=digest.hexdigest())
    if x.ndim == 3:
        probe = x[:, 0, :32].contiguous().view(t.uint8).cpu().numpy()
        count = len({row.tobytes() for row in probe})
        need(count == x.shape[0], "duplicate expert prefixes")
        result["unique_first_32_words"] = count
    return result


def clean(r):
    gc.collect()
    r.n.synchronize()
    r.n.empty_cache()
    r.n.synchronize()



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


def setup(report):
    current=load_real()
    post=paired(current, report)
    cfgmod=importlib.import_module(PKG+".configuration")
    cfg=cfgmod.Magi2Config()
    cfg.validate()
    need((cfg.num_streams,cfg.hidden_size,cfg.sinkhorn_iterations)==(4,6144,20),"model dimensions")
    d=SimpleNamespace(DEVICE=DEVICE,seed=seed,tensor_hash=tensor_hash)
    r=SimpleNamespace(m=current, t=torch,n=N,d=d,post=post)
    seed(PARAM)
    with torch.device(DEVICE):
        r.hc=current.Magi2HyperConnection(cfg, 3)
    weights=report["weights"]={}
    with torch.inference_mode():
        r.hc.to(DEVICE).eval()
        for name,x in r.hc.named_parameters():
            key="hc."+name
            weights[key]=init_weight(r,x,key,PARAM+len(weights))
    return r


def count_diff(ref,val):
    need(ref.shape==val.shape and ref.dtype==val.dtype==torch.bfloat16 and ref.device==val.device==DEVICE,"output")
    return int(torch.stack([torch.count_nonzero(x.view(torch.int16)!=y.view(torch.int16))
                            for x,y in zip(ref.split(512),val.split(512),strict=True)]).sum().item())


def bench_case(ops,rows):
    # Synthetic post operands only. Timings exclude input prep, hashes and comparisons.
    gc.collect()
    N.synchronize()
    N.empty_cache()
    free,total=(int(x) for x in N.mem_get_info())
    need(free>=8*rows*4*6144*2+(4<<30),"not enough free memory")
    seed(20270101+rows)
    data=dict(device=DEVICE,dtype=torch.bfloat16)
    s=torch.randn(rows,4,6144,**data)
    out=torch.randn(rows,6144,**data)
    gate=(2*torch.rand(rows,4,device=DEVICE)).bfloat16()
    res=torch.randn(rows,4,4,device=DEVICE).softmax(-1).bfloat16()
    args=(s,out,gate,res)
    before=[tensor_hash(t) for t in args]
    result=dict(rows=rows,free=free,total=total,seed=20270101+rows,inputs=before,first={},warm=[],samples=[])
    # Disjoint measures with no extra result held in device memory.
    for key in "AB":
        N.synchronize()
        N.empty_cache()
        N.synchronize()
        live=int(N.memory_allocated())
        N.reset_peak_memory_stats()
        y=ops[key](*args)
        N.synchronize()
        peak=int(N.max_memory_allocated())
        reserved=int(N.max_memory_reserved())
        need(y.dtype==s.dtype and y.shape==s.shape and y.device==DEVICE,"first output")
        result["first"][key]=dict(live=live, peak=peak, extra=peak-live, reserved=reserved, output=digest(y))
        del y
        N.synchronize()
    need(result["first"]["A"]["output"]==result["first"]["B"]["output"],"paired output digests")
    gold=ops["A"](*args)
    N.synchronize()
    start,stop=N.Event(enable_timing=True),N.Event(enable_timing=True)
    for i in range(10):
        calls=[]
        for key in ("ABBA" if i%2==0 else "BAAB"):
            fn=ops[key]
            N.synchronize()
            N.reset_peak_memory_stats()
            t0=time.perf_counter_ns()
            start.record()
            y=fn(*args)
            stop.record()
            N.synchronize()
            t1=time.perf_counter_ns()
            device=float(start.elapsed_time(stop))
            wall=(t1-t0)/1e6
            live,peak,reserved=(int(f()) for f in (N.memory_allocated,N.max_memory_allocated,N.max_memory_reserved))
            need(device>0 and math.isfinite(device) and wall>0,"timer")
            words=count_diff(gold,y)
            calls.append(dict(arm=key,device_ms=device,wall_ms=wall,differing_bf16=words,
                              allocated=live,peak=peak,reserved=reserved))
            need(words==0,"timed bits")
            del y
        result["warm" if i<2 else "samples"].append(calls)
    result["median"]={arm:{m:median(c[m] for group in result["samples"] for c in group if c["arm"]==arm)
                           for m in ("device_ms","wall_ms")} for arm in "AB"}
    need(before==[tensor_hash(t) for t in args],"operand mutation")
    print("PAIR",rows,{k:d["extra"] for k,d in result["first"].items()},result["median"],flush=True)
    return result


def main():
    global N, DEVICE, pytest, torch
    print("Evidence directory", REPORT, flush=True)
    sys.dont_write_bytecode = True
    plain_sources()
    grab_sources()
    idle()
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    for key in ("MAGI2_MHC_FUSION", "MAGI2_DETERMINISTIC", "MAGI2_NORM_ROPE", "PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
        os.environ.pop(key, None)
    visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    need(visible.split(",")[0] == "0", "leave existing device masks intact")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "0"
    import pytest
    import torch
    import torch_npu
    N = torch.npu
    need(N.is_available() and N.device_count() == 1, "one logical chip required")
    N.set_device(0)
    DEVICE = torch.device("npu:0")
    chip = N.get_device_name(N.current_device())
    record.update(chip=chip, torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                  pytest=pytest.__version__, python=sys.version, logical=N.current_device())
    save()
    need(chip.lower().startswith(("ascend910_93", "ascend910c")), "requires a physical A3")
    torch.set_num_threads(4)
    os.chdir(B)
    prepare_imports()
    model = load_real()
    checked_pytest(model)
    for rows in (8191, 8192, 8193, 28420):
        real_boundary(model, rows)
    ops=paired(model, record)
    record["timing"]=[]
    with torch.inference_mode():
        for rows in (8191,8192,8193,28420,132781):
            record["timing"].append(bench_case(ops,rows))
            save()
    record["status"] = "complete"


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        record["status"] = "failed"
        record["reason"] = str(exc)[:360]
        raise
    finally:
        record["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save()
        print(json.dumps(record, separators=(",", ":")), flush=True)
