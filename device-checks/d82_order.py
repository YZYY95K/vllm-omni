# SPDX-License-Identifier: Apache-2.0
"""Re-run the actual d82d17eb MAGI-2 A3 test on an idle, assigned Ascend 910C.

Run as a fresh Python process next to the unmodified source archive. This
test does not download anything, install packages, serve a model or benchmark.
"""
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

HEAD = "d82d17ebdf86aa71375aefdb8079eb07d59964ab"
TREE = "86d3971e92027e15480cef8ee179eca2ee34e4d1"
ARCHIVE = Path(__file__).resolve().parent / "magi2-d82d17eb-a3-raw.zip"
ARCHIVE_SHA256 = "7fdb356bd9aec8c08e626d00cd5522767200bfdb69fd6cd8faad62014bd1f099"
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
        need(len(members) == len({m.filename for m in members}) == 83, "archive inventory")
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
            if event == "line" and frame.f_lineno == 1347:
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


def main():
    global N, DEVICE, pytest, torch
    print("Evidence directory", REPORT, flush=True)
    sys.dont_write_bytecode = True
    plain_sources()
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
