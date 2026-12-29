"""Cloud A3 only: unchanged MAGI-2 modules, real hardware marks, no package install.

Run beside prep7.py and trial_v7.py: python -B direct_magi7.py
This is an import-isolated test, not an installation of the vLLM service.
No pytest conftest, xdist, or --run-level plugin. Only measurement-free checks.
"""
import hashlib
import importlib
import importlib.util
import json
import logging
import os
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace

from prep7 import A, B, BASE, HEAD, TREE, SRC, TEST, V, confirm, git, need

sys.dont_write_bytecode = True
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
for key in ("MAGI2_MHC_FUSION", "MAGI2_DETERMINISTIC", "MAGI2_NORM_ROPE", "PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
    os.environ.pop(key, None)

import pytest
import torch
import torch_npu
from trial_v7 import inputs, digest, DEVICE, DT, PIN, WORKER

N = torch.npu
PKG = "vllm_omni.diffusion.models.magi2"
TEST_CASE = "test_base_a3_mhc_post_chunking"
REPORT = V / "direct"
OUTPUT = REPORT / "result.json"
record = dict(status="started", selected=[], checks=[], adapters=[], source={})


def save():
    OUTPUT.write_text(json.dumps(record, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def load_models():
    model = importlib.import_module(PKG + ".modeling")
    # Keep all identical dependencies shared. Only this production module
    # differs between the trees; load the complete upstream file beside it.
    spec = importlib.util.spec_from_file_location(PKG + "._base_model", A / SRC)
    base = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = base
    spec.loader.exec_module(base)
    for root, m, arm in ((A, base, "baseline"), (B, model, "candidate")):
        path = root / SRC
        need(Path(m.__file__).resolve() == path.resolve() and sha(path) == PIN[arm], arm + " source")
        need(Path(m.Magi2HyperConnection.post.__code__.co_filename).resolve() == path.resolve(), arm + " post")
        record["source"][arm] = sha(path)
    kernels = importlib.import_module(PKG + ".layers.npu.mhc_kernels")
    platform = importlib.import_module("vllm_omni.platforms.npu")
    marks = importlib.import_module("tests.helpers.mark")
    for rel, mod in (("tests/helpers/mark.py", marks), ("vllm_omni/platforms/npu/__init__.py", platform),
                     (str(Path(SRC).parent / "layers/npu/mhc_kernels.py"), kernels)):
        need(Path(mod.__file__).resolve() == (B / rel).resolve(), rel)
        record["source"][rel] = sha(B / rel)
    need(kernels.is_a5 is platform.is_a5 and not platform.is_a5(DEVICE), "unexpected A5")
    record.update(is_a5=False, has_extract_slice=kernels.extract_slice is not None)
    return base, model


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


@torch.no_grad()
def compare(models, rows, seed):
    need(N.mem_get_info()[0] > (20 << 30), "insufficient free memory for paired direct post")
    need("MAGI2_MHC_FUSION" not in os.environ and "MAGI2_DETERMINISTIC" not in os.environ, "env leak")
    x = inputs(rows, seed)
    before = digest(*x)
    rec = dict(rows=rows, seed=seed, inputs=before, outputs={}, guards={})
    record["checks"].append(rec)
    tensors = []
    for arm, m in zip(("baseline", "candidate"), models, strict=True):
        enabled = m._use_npu_kernels(x[0])
        fused = m._use_npu_mhc_kernels(x[0])
        rec["guards"][arm] = dict(npu=enabled, fused=fused)
        need(enabled and not fused and not m._use_mhc_kernels(x[0]), "unexpected dispatch")
        y = m.Magi2HyperConnection.post(*x)
        N.synchronize()
        need(y.device == DEVICE and y.dtype == DT and y.shape == x[0].shape, "output contract")
        need(digest(*x) == before, "input mutation")
        tensors.append(y)
        rec["outputs"][arm] = digest(y)
    diffs = sum(int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item())
                for a, b in zip(tensors[0].split(512), tensors[1].split(512), strict=True))
    rec["different_bf16"] = diffs
    need(diffs == 0 and rec["outputs"]["baseline"] == rec["outputs"]["candidate"], "bit mismatch")
    previous = list((V / "ir").glob("*/validation/result.json"))
    rec["matches_isolated_fixture"] = None
    if previous:
        need(len(previous) == 1, "ambiguous validation run")
        old = json.loads(previous[0].read_bytes())
        sample, = [r for r in old["fresh"] if r["seed"] == seed and r["rows"] == rows and r["variant"] == "plain"]
        rec["matches_isolated_fixture"] = sample["inputs"] == before and all(
            sample[arm] == output for arm, output in rec["outputs"].items())
        need(rec["matches_isolated_fixture"], "direct import vs isolated fixture")
    print("direct", rows, "differences", diffs, "matches prior", rec["matches_isolated_fixture"], flush=True)
    save()


def main():
    REPORT.mkdir(exist_ok=False)
    record["git"] = [confirm(A, BASE), confirm(B, HEAD)]
    need(record["git"][1]["tree"] == TREE, "head tree")
    need(set(git(B, "diff", "--name-only", BASE, HEAD).splitlines()) ==
         {SRC, TEST, ".buildkite/npu/test-npu-ready.yml"}, "unexpected dependencies")
    need(sha(B / TEST) == "ba5397e660009cb1f8f44d8e2a81e2a7ae13dad5c0a4bc4a668c5876c7690007", "test file")
    need(WORKER == "af303ec19bfd498e8ac7c6a0da196a54c476f8237757e1fb7d0fd5453c64b300", "input helper")
    need(N.is_available() and N.device_count() == 1, "require exactly one assigned logical NPU")
    N.set_device(0)
    need(N.get_device_name(0) == "Ascend910_9362", "unexpected chip")
    torch.set_num_threads(4)
    record.update(python=sys.version, torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                  pytest=pytest.__version__, chip=N.get_device_name(0), driver=sha(Path(__file__)))
    record["source"][TEST] = sha(B / TEST)
    record["source"]["pyproject.toml"] = sha(B / "pyproject.toml")
    try:
        prepare_imports()
        models = load_models()
        run_test(models[1])
        for rows, seed in ((8193, 97602), (28420, 97605)):
            compare(models, rows, seed)
        confirm(A, BASE)
        confirm(B, HEAD)
        record["status"] = "complete"
    finally:
        save()
    print("complete", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
