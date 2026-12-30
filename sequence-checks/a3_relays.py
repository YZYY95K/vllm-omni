# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Private paired A3 check, real MAGI-2 inputs from synthetic latents.
Use python3 -B a3_relays.py next to the three source archives in an idle
allocated 910C workspace. No weights, service, downloads or training.
"""
import ast
import gc
import inspect
import math
from statistics import median
from unittest.mock import patch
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
REPORT = Path(tempfile.mkdtemp(prefix="m3-r8-", dir=os.getcwd())).resolve()
B = REPORT / "sources"
OUTPUT = REPORT / "result.json"
HERE = Path(__file__).resolve().parent
record = dict(head=HEAD, tree=TREE, status="started", selected=[], checks=[], adapters=[], source={},
              started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def need(value, message):
    if not value:
        raise RuntimeError(message)


def save():
    temp = OUTPUT.with_suffix(".part")
    temp.write_text(json.dumps(record, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)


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


GIB, SP, ROW, SEED, PARAM = 1 << 30, 8, 4 * 6144 * 2, 421039, 421100
CASES = {"10s": 28420, "30s": 84778, "refs": 132781}
IMAGES = [[1024, 1024]] * 6 + [[1200, 896], [1440, 720], [1248, 832], [1360, 768]]
PRE = "0aad6dd727342a7684e886213724d2076caeef7c10f839fc9bf7e6b4131b9c90"
POST = {"A": "fec7a807ba106b82f3e2d108740eafc9bc36e0a5d1ae5f33127c5a726a35cbdb",
        "B": "1c58b22529353c54b632c395bd37a74e225fac02e7c6bcf12099f7d942a567e4"}
SOURCES = {
    "baseline": "8035a72a1c730c2415927262da84e35b72d36c1714fe45f7f670c3c51de3d236",
    "candidate": "00921bb288cb30b5f3d454aaa218858b5c424c2002d4dde26a589d7bb2390215",
    "configuration.py": "4444a68d6d2be5862295fd69f744852b4891cb53de584bc70078e2b9e1c35b3c",
    "data_proxy.py": "09fcc5989f52a8818992238e49c2a7065368f9de3ea232c48f748dde10583218",
    "references.py": "33419d368d9eac14e60cb387dee6948fb0e209777f4921f3b324deb50ff3598c",
    "parallel.py": "c317ff85d830c41a136b9593cca5793d32910a9b1cab9c00b2f5a4f47a2633ce"
}

GIT_BLOBS = {"A":"78fdd7a217bc7317c4a33110460daa723f099733","B":"6538e26ecdfbfc6434efe6e2028ad273ab1aa48c","C":"e92e5f569c745cc10f68345a3bda7a9eb284ba29","D":"c9f97081aaed36a3472ffe93b6820cf8e8023985"}
BASE = "03fc5b510e571e8d39646fd071e219aad431ffb5"
PEER = "961e25f0ab4d8b7f377c4bcca4a90fa6d1fa32b8"
AUX = {"A": (BASE, "magi2-model-03fc5b51-only.zip", "3ba35a9b085445b646ee8872ba641843eb6ad15913276f6127d6d4647ce44be4"),
       "C": (PEER, "magi2-model-961e25f0-only.zip", "da5793d32f95dc3ef04d2c1d098979eb9b39bcef120f66edfccb49844c1a2d0e")}
JOINT_HASH = "dd57fabfe68cd910416e9d6de39a059e07cbfcd07ec73936d484dea8b4c88e11"
CPUREF = {"x":"fe8cdd4ae20bd10c953a3cecced5213694e49f4dd39ab2c906a3e0a18df9cbdb","text":"787b2818fba55c03b48a34d92f62ea988c7d5362cec22f24d28678ee3e54451e","coords":"481a3a288915c53071b4e131bdd719be181be85da14e395071ea76bc481d3a0d","modality":"0c9807df244e69305d4079d7e37feceddd06750f003730465685bf98632a2c2b","times":"05af6191c307ed8f6ca989be8175894f5e9a79b1729ad1008ceb3bc3f3009ed3"}
def inside(raw, start, end):
    need(raw.count(start) == 1 and raw.count(end) == 1, "ambiguous splice")
    return raw[raw.index(start):raw.index(end, raw.index(start)+len(start))]


def joined(a, b, c):
    x = b"_XPU_MHC_ROWS = 16384\n"
    y = x + b"_A3_MHC_POST_MIN_ROWS = 8192\n_A3_MHC_POST_CHUNK_ROWS = 256\n"
    w = b"_NPU_MHC_CHUNK_ROWS = 1024\n"
    post = b"    @staticmethod\n    def post("
    ca, cb = [inside(t, post, b"\n\nclass Magi2TransformerLayer(") for t in (a, b)]
    pa, pc = [inside(t, b"\n\n\ndef _mhc_slices(", post) for t in (a, c)]
    need(a.replace(x,y).replace(ca,cb)==b and a.replace(x,x+w).replace(pa,pc)==c, "diff reconstruction")
    d = c.replace(x,y).replace(ca,cb)
    need(d == b.replace(y,y+w).replace(pa,pc) and hashlib.sha256(d).hexdigest()==JOINT_HASH, "join order")
    return d


def grab_sources():
    raw = {"B": (B/SRC).read_bytes()}
    for k, (oid, name, expected) in AUX.items():
        path = HERE/name
        need(sha(path)==expected, name)
        with zipfile.ZipFile(path) as z:
            need(z.comment == oid.encode("ascii") and [f.filename for f in z.infolist() if not f.is_dir()] == [SRC], "archive pin")
            raw[k] = z.read(SRC)
    raw["D"] = joined(raw["A"],raw["B"],raw["C"])
    for k, data in raw.items():
        need(hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()==GIT_BLOBS[k], k+" object id")
        if k != "B": (B / SRC).with_name("_factor_"+k+".py").write_bytes(data)
    record.update(base=BASE, neighbor=PEER, objects=GIT_BLOBS,
                  factor_sha={k:hashlib.sha256(data).hexdigest() for k,data in raw.items()})
    record["pair_files"] = {k:sha((B/SRC).parent/k) for k in SOURCES if k.endswith(".py")}
    record["pair_files"].update(baseline=record["factor_sha"]["A"],candidate=record["factor_sha"]["B"])
    need(record["pair_files"] == SOURCES, "sources")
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


def digest(value):
    return re.fullmatch("[0-9a-f]{64}", value) is not None


def geometry(case):
    sec = 10 if case == "10s" else 30
    frames = sec * 25
    grid = [1 + math.ceil((frames - 2) / 4), 45, 80]
    audio = math.ceil(sec * 44100 / 1024)
    # Segment fields are name, modality ID, first text-axis slot, length.
    parts = [["video", 0, 0, math.prod(grid)], ["audio", 1, 1, audio], ["text", 2, 2, 128]]
    refs = {}
    if case == "refs":
        decoded = int(30 * 12.5)
        nt = 1 + math.ceil((decoded - 1) / 4)
        track = 30 * 44100 // 1024
        refs = dict(images_wh=IMAGES, videos_wh=[[896, 512]] * 2, fps=12.5, seconds=30,
                    frames=decoded, padded_frames=1 + 4 * (nt - 1), video_thw=[nt, 32, 56],
                    samples_per_channel=1323000, track_rows=track, audio_parents=[0, 1])
        parts += [[f"track{i}", 1, 141 + i, track] for i in range(2)]
        parts += [[f"image{i}", 0, 131 + i, w * h // 256] for i, (w, h) in enumerate(IMAGES)]
        parts += [[f"clip{i}", 0, 141 + i, nt * 32 * 56] for i in range(2)]
    ref_rows = sum(p[3] for p in parts[3:])
    valid = sum(p[3] for p in parts)
    rows = (valid + SP - 1) // SP
    need(rows == CASES[case] and ref_rows == (384024 if refs else 0), "geometry")
    parts.append(["pad", 2, 0, SP * rows - valid])
    return dict(seconds=sec, wh=[1280, 720], fps=25, frames=frames, grid=grid, audio=audio,
                refs=refs, ref_rows=ref_rows, segments=parts, valid=valid, total=SP * rows,
                sp=SP, rows=rows, cpu_noise_seed=SEED, video_time=1., audio_time=1.)


def shard(g, rank):
    n = g["rows"]
    lo, hi = rank * n, (rank + 1) * n
    cursor = first = 0
    sizes, counts = [0, 0, 0], {}
    for name, kind, _, length in g["segments"]:
        end = cursor + length
        if kind == 2:
            first += max(0, min(lo, end) - cursor)
        overlap = max(0, min(hi, end) - max(lo, cursor))
        if overlap:
            counts[name] = overlap
            sizes[kind] += overlap
        cursor = end
    return dict(rank=rank, rows=[lo, hi], valid=min(n, g["valid"] - lo), sizes=sizes,
                text_slice=[first, first + sizes[2]], segments=counts, global_seed=SEED)




def setup(report):
    import numpy as np
    current = load_real()
    modules = {k: importlib.import_module(PKG + "._factor_"+k) for k in "ACD"}
    modules["B"] = current
    for k in "ACD":
        need(Path(modules[k].__file__).resolve() == (B/SRC).with_name("_factor_"+k+".py"), "module path")
    pc = {k:hashlib.sha256(inspect.getsource(mod.Magi2HyperConnection.post).encode()).hexdigest() for k,mod in modules.items()}
    pre = {k:hashlib.sha256(inspect.getsource(mod.Magi2HyperConnection.pre).encode()).hexdigest() for k,mod in modules.items()}
    report.update(post=pc, pre=pre)
    need(pc==dict(A=POST["A"],B=POST["B"],C=POST["A"],D=POST["B"]), "method hashes")
    need(pre["A"]==pre["B"]==PRE and pre["C"]==pre["D"]!=PRE,"pre hooks")
    if PKG+".references" not in sys.modules:
        namespace(PKG+".references", REFERENCE_VIDEO_FPS=12.5)
    cfgmod=importlib.import_module(PKG+".configuration")
    data=importlib.import_module(PKG+".data_proxy")
    d=SimpleNamespace(DEVICE=DEVICE,seed=seed,tensor_hash=tensor_hash)
    r=SimpleNamespace(m=current, np=np, cfg=cfgmod, data=data, t=torch, n=N, d=d, modules=modules,
                      post={k:mod.Magi2HyperConnection.post for k,mod in modules.items()})
    folder = (B/SRC).parent
    # Check the actual reference constants without importing media dependencies.
    parsed = ast.parse((folder / "references.py").read_text(encoding="utf8"))
    attrs = {n.targets[0].id: ast.literal_eval(n.value) for n in parsed.body
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
             and n.targets[0].id in {"IMAGE_BUCKETS", "REFERENCE_VIDEO_FPS"}}
    need(all(tuple(x) in attrs["IMAGE_BUCKETS"] for x in IMAGES)
         and attrs["REFERENCE_VIDEO_FPS"] == r.data.REFERENCE_VIDEO_FPS == 12.5, "references")
    cfg = r.cfg.Magi2Config()
    cfg.validate()
    need((cfg.num_streams, cfg.hidden_size, cfg.sinkhorn_iterations) == (4, 6144, 20)
         and 0 in cfg.multimodal_layers and r.cfg.MAGI2_SIZES["16:9"] == (1280, 720), "config")
    r.d.seed(PARAM)
    with r.t.device(r.d.DEVICE):
        r.adapter, r.hc = r.m.Magi2PreAdapter(cfg), r.m.Magi2HyperConnection(cfg, 3)
    weights = report["weights"] = {}
    with r.t.inference_mode():
        for tag, mod in (("adapter", r.adapter), ("hc", r.hc)):
            mod.to(r.d.DEVICE).eval()
            for name, x in mod.named_parameters():
                key = tag + "." + name
                weights[key] = init_weight(r, x, key, PARAM + len(weights))
    return r


def pack(r, g, rec):
    t, np, dev = r.t, r.np, r.d.DEVICE
    cfg = r.cfg.MAGI2_GENERATION_CONFIG
    nf, na = cfg.latent_lengths(g["seconds"])
    need((cfg.fps, cfg.video_vae_stride, cfg.audio_sample_rate, cfg.audio_hop_length, cfg.time_channel_dim)
         == (25., (4, 16, 16), 44100, 1024, 64), "generation settings")
    need((nf, na, cfg.output_frames(nf)) == (g["grid"][0], g["audio"], g["frames"]), "lengths")
    rng = t.Generator(device="cpu").manual_seed(SEED)

    def noise(*shape):
        return t.randn(*shape, device="cpu", dtype=t.float32, generator=rng).to(dev)

    text, video, audio = noise(128, 5120), noise(48, *g["grid"]), noise(na, 64)
    refs = r.data.Magi2References()
    spec = g["refs"]
    if spec:
        refs.images = [noise(48, 1, h // 16, w // 16) for w, h in spec["images_wh"]]
        refs.videos = [noise(48, *spec["video_thw"]) for _ in spec["videos_wh"]]
        refs.audios = [noise(spec["track_rows"], 64) for _ in spec["audio_parents"]]
        refs.audio_parents = list(spec["audio_parents"])
    seq = r.data.Magi2Sequence(cfg, grid=tuple(g["grid"]), audio_len=na, text=text,
                               refs=refs, device=dev, world_size=SP)
    need((seq.valid, seq.total, seq.video_rows, seq.audio_rows) ==
         (g["valid"], g["total"], math.prod(g["grid"]), na), "packed rows")
    # Intercept the real packed tensors. Ignore the returned velocity views.
    captured = []

    def capture(x, txt, coords, modality, times, valid):
        need(x is seq.static_x and txt is seq.text and coords is seq.coords and
             modality is seq.modality and valid == seq.valid, "packed tensors")
        captured.append(times)
        return x

    seq.forward(capture, video, t.ones(nf, device=dev), audio, 1.)
    times, = captured
    kinds, axis = seq.modality.cpu().numpy(), seq.coords[:, 0].contiguous().cpu().numpy()
    x = seq.static_x.cpu().numpy()
    need(np.array_equal(x[:seq.video_rows, :48], r.data.tokens(video).cpu().numpy())
         and np.array_equal(x[seq.video_rows:seq.video_rows + na], audio.cpu().numpy())
         and np.array_equal(seq.text[:128].cpu().numpy(), text.cpu().numpy()), "generated rows")
    spans, start = [], 0
    media = refs.audios + [r.data.tokens(z) for z in refs.images + refs.videos]
    for i, (name, kind, slot, n) in enumerate(g["segments"]):
        rows = slice(start, start + n)
        expected = np.arange(2, 130) if name == "text" else slot
        need(np.all(kinds[rows] == kind) and np.all(axis[rows] == expected), name + " slot")
        if name in {"text", "pad"}:
            need(not x[rows].any(), name + " latent zeros")
        elif i >= 3:
            raw = media[i - 3].cpu().numpy()
            need(np.array_equal(x[rows, :raw.shape[1]], raw), name + " packing")
            if kind == 0:
                hw = tuple(reversed([v // 16 for v in IMAGES[i - 5]])) if i < 15 else (95, 32, 56)
                spans.append(dict(start=start, latent_shape=hw))
        start += n
    need(seq.image_spans + seq.ref_video_spans == spans, "media spans")
    need(times.shape == (seq.total, 64) and seq.coords.shape == (seq.total, 10)
         and seq.text.shape == (128 + seq.total - seq.valid, 5120), "global tensor shapes")
    rec["packed"] = {k: r.d.tensor_hash(v) for k, v in dict(
        x=seq.static_x, text=seq.text, coords=seq.coords, modality=seq.modality, times=times).items()}
    rec["target_sha256"] = r.d.tensor_hash(seq.static_x[:seq.video_rows + na])
    return seq, times


def inputs(r, seq, times, local):
    m, np = r.m, r.np
    group = m.Magi2ParallelGroup(None, SP, local["rank"])
    shell = SimpleNamespace(layout=SimpleNamespace(sp=group), pre_adapter=r.adapter)
    ctx, rope, first, last = m.Magi2Transformer.prepare_metadata(
        shell, seq.coords, seq.modality, seq.valid, seq.video_rows)
    ctx.video_grid, ctx.image_spans, ctx.ref_video_spans = seq.grid, seq.image_spans, seq.ref_video_spans
    lo, hi = local["rows"]
    n = hi - lo
    expected = np.argsort(seq.modality[lo:hi].cpu().numpy(), kind="stable")
    need(list(ctx.sizes) == local["sizes"] and ctx.split_sizes == [n] * SP
         and [first, last] == local["text_slice"] and ctx.valid == seq.valid
         and np.array_equal(ctx.perm.cpu().numpy(), expected)
         and np.array_equal(ctx.inv_perm.cpu().numpy()[expected], np.arange(n)), "SP metadata")
    x, features = (m.shard_sequence(z, ctx.split_sizes, group)[0] for z in (seq.static_x, times))
    need(rope.shape == (n, 96), "RoPE")
    for piece, source in ((x, seq.static_x), (features, times)):
        target = source[lo:hi]
        need(piece.shape == target.shape and (piece.data_ptr() == target.data_ptr() or
             np.array_equal(piece.cpu().numpy(), target.cpu().numpy())), "rank-local tensor")
    hidden = r.adapter(x, seq.text[first:last], ctx)
    hidden[:, :features.shape[-1]] = features[ctx.perm].to(hidden.dtype)
    s = hidden.view(n, 4, 6144)
    need(s.is_contiguous() and m._use_npu_kernels(s) and not m._use_npu_mhc_kernels(s)
         and not m._use_mhc_kernels(s), "unfused eager pre")
    hp, hr, mixed = r.hc.pre(s, ctx)
    args = dict(s=s, out=mixed, h_post=hp, h_res=hr)
    for x, shape in zip(args.values(), shapes(n).values(), strict=True):
        need(x.device == r.d.DEVICE and x.dtype == r.t.bfloat16 and list(x.shape) == shape, "post input")
    return args, ctx


def shapes(n):
    return dict(s=[n, 4, 6144], out=[n, 6144], h_post=[n, 4], h_res=[n, 4, 4])


def compare(r, a, b, valid):
    # Includes BF16 signed zeros and padding. Stable modality sort puts pad last.
    np = r.np
    hashes = [hashlib.sha256(), hashlib.sha256()]
    invalid, diff, count, pad_diff = [0, 0], 0, 0, 0
    for start in range(0, len(a), 512):
        pair = []
        for i, z in enumerate((a, b)):
            raw = z[start:start + 512].contiguous().view(r.t.uint8).cpu().numpy()
            hashes[i].update(memoryview(raw).cast("B"))
            invalid[i] += int(np.count_nonzero((raw.view(np.uint16) & 0x7f80) == 0x7f80))
            pair.append(raw)
        delta = pair[0] != pair[1]
        diff += int(np.count_nonzero(delta))
        pad_diff += int(np.count_nonzero(delta[max(0, valid - start):]))
        count += delta.size
    return dict(bytes_compared=count, differing_bytes=diff, pad_differing_bytes=pad_diff,
                nonfinite_words=invalid, sha256=[h.hexdigest() for h in hashes])


def clean(r):
    gc.collect()
    r.n.synchronize()
    r.n.empty_cache()
    r.n.synchronize()


def observed(r, fn, args, trace):
    ops = {"tij,tjc->tic": [], "tn,tc->tnc": []}
    original = r.t.einsum

    def capture(eq, *a, **kw):
        need(eq in ops and len(a) == 2, "unexpected equation")
        need(a[0].dtype == a[1].dtype == r.t.float32 and len(a[0]) == len(a[1]), "operand shape or dtype")
        ops[eq].append(len(a[1]))
        return original(eq, *a, **kw)

    try:
        r.t.einsum = capture
        result = fn(*args.values())
        r.n.synchronize()
    finally:
        r.t.einsum = original
    trace.update(ops)
    return result


def check_output(r, y, args):
    need(y.shape == args["s"].shape and y.device == r.d.DEVICE and y.dtype == r.t.bfloat16
         and y.is_contiguous() and y.data_ptr() != args["s"].data_ptr(), "post output")


def dispatch(rows, arm):
    tiles = [min(256, rows - start) for start in range(0, rows, 256)] if arm == "B" else [rows]
    return {eq: tiles for eq in ("tij,tjc->tic", "tn,tc->tnc")}


def run_rank(r, seq, times, row, save):
    n = r.n
    local = row["layout"]
    rows = sum(local["sizes"])
    size = rows * ROW
    clean(r)
    row["free_before_prefix"] = int(n.mem_get_info()[0])
    need(row["free_before_prefix"] >= 8 * size + 5 * GIB, "prefix headroom")
    args, ctx = inputs(r, seq, times, local)
    row["input_shapes"] = shapes(rows)
    row["inputs"] = {k: r.d.tensor_hash(x) for k, x in args.items()}
    hp = args["h_post"].float().cpu().numpy()
    hr = args["h_res"].float().cpu().numpy()
    need(r.np.isfinite(hp).all() and r.np.isfinite(hr).all(), "nonfinite gate or residual")
    row["pre"] = dict(gate=[float(hp.min()), float(hp.max())], residual=[float(hr.min()), float(hr.max())],
                      max_row_error=float(abs(hr.sum(axis=2) - 1).max()))
    del hp, hr
    pair = []
    row["traces"] = {}
    for arm in "AB":
        clean(r)
        need(n.mem_get_info()[0] >= (6 * size + 4 * GIB if arm == "A" else size + 2 * GIB), "comparison headroom")
        trace = row["traces"][arm] = {}
        y = observed(r, r.post[arm], args, trace)
        check_output(r, y, args)
        pair.append(y)
        need(trace == dispatch(rows, arm), "dispatch " + arm)
    need(pair[0].data_ptr() != pair[1].data_ptr(), "alias")
    row["comparison"] = compare(r, *pair, local["valid"])
    del pair, y
    clean(r)
    row["inputs_after_compare"] = {k: r.d.tensor_hash(x) for k, x in args.items()}
    need(row["inputs_after_compare"] == row["inputs"], "input mutation")
    order = row["order"] = "AB" if local["rank"] % 2 == 0 else "BA"
    save()
    for arm in order:
        clean(r)
        s = row[arm] = dict(free_before=int(n.mem_get_info()[0]), live_before=int(n.memory_allocated()))
        need(s["free_before"] >= (6 * size + 4 * GIB if arm == "A" else size + 2 * GIB), "memory headroom")
        n.reset_peak_memory_stats()
        y = r.post[arm](*args.values())
        n.synchronize()
        s["max_allocated"] = int(n.max_memory_allocated())
        s["live_after"] = int(n.memory_allocated())
        s["peak_bytes"] = s["max_allocated"] - s["live_before"]
        check_output(r, y, args)
        s["output_sha256"] = r.d.tensor_hash(y)
        del y
        clean(r)
        s["live_released"] = int(n.memory_allocated())
        save()
    row["inputs_after"] = {k: r.d.tensor_hash(x) for k, x in args.items()}
    save()
    return args, ctx


def verify_row(g, rank, row):
    n = g["rows"]
    size = n * ROW
    need(row["layout"] == shard(g, rank) and row["input_shapes"] == shapes(n)
         and row["free_before_prefix"] >= 8 * size + 5 * GIB, "shard")
    need(set(row["inputs"]) == set(shapes(n)) and all(map(digest, row["inputs"].values()))
         and row["inputs"] == row["inputs_after"], "inputs")
    p = row["pre"]
    need(0 <= p["gate"][0] < p["gate"][1] <= 2 and 0 <= p["residual"][0] < p["residual"][1] <= 1
         and 0 <= p["max_row_error"] <= 1 / 64, "gate and Sinkhorn ranges")
    need(row["inputs_after_compare"] == row["inputs"], "mutation")
    need(row["order"] == ("AB" if rank % 2 == 0 else "BA"), "memory order")
    need(n == 132781 and divmod(n, 256) == (518, 173), "tail length")
    need(abs(row["A"]["live_before"] - row["B"]["live_before"]) < 8 * 1024**2, "matching live allocation")
    for arm in "AB":
        need(row["traces"][arm] == dispatch(n, arm), "einsum shapes")
        m = row[arm]
        need(m["free_before"] >= (6 * size + 4 * GIB if arm == "A" else size + 2 * GIB)
             and m["max_allocated"] >= m["live_after"] >= size
             and m["peak_bytes"] == m["max_allocated"] - m["live_before"] >= size
             and abs(m["live_released"] - m["live_before"]) < 8 * 1024**2
             and m["output_sha256"] == row["comparison"]["sha256"][0], "separate allocation " + arm)
    need(row["B"]["peak_bytes"] < row["A"]["peak_bytes"], "no lower peak on candidate")
    cmp = row["comparison"]
    a, b = cmp["sha256"]
    need(cmp["bytes_compared"] == size and cmp["nonfinite_words"] == [0, 0]
         and cmp["differing_bytes"] == cmp["pad_differing_bytes"] == 0
         and digest(a) and a == b, "output")




def timed(r, args, expected, rank):
    # Only post, with no instrumentation or cache flush inside the timing loop.
    n = N
    rows = len(args["s"])
    clean(r)
    y0 = r.post["B"](*args.values())
    n.synchronize()
    need(tensor_hash(y0)==expected, "timing reference")
    clean(r)
    timing_start = dict(free=int(n.mem_get_info()[0]), live=int(n.memory_allocated()), reserved=int(n.memory_reserved()))
    need(timing_start["free"] >= 6 * rows * ROW + 4 * GIB, "timing headroom")
    start, stop = n.Event(enable_timing=True), n.Event(enable_timing=True)
    out = {"rows": rows, "start": timing_start, "warmup": [], "measured": []}
    for k in range(10):
        seq = "ABBA" if (k + rank) % 2 == 0 else "BAAB"
        calls = []
        for arm in seq:
            fn = r.post[arm]
            N.synchronize()
            n.reset_peak_memory_stats()
            t0 = time.perf_counter_ns()
            start.record()
            y = fn(*args.values())
            stop.record()
            n.synchronize()
            t1 = time.perf_counter_ns()
            ms = float(start.elapsed_time(stop))
            need(t1 > t0 and ms>0 and math.isfinite(ms), "timers")
            high, reserved = int(n.max_memory_allocated()), int(n.max_memory_reserved())
            check_output(r,y,args)
            bad = torch.stack([torch.count_nonzero(a.view(torch.int16)!=b.view(torch.int16))
                               for a,b in zip(y0.split(512),y.split(512),strict=True)]).sum()
            raw = int(bad.item())
            calls.append(dict(arm=arm, device_ms=ms, wall_ms=(t1-t0)/1e6, differing_bf16=raw, max_allocated=high, max_reserved=reserved))
            need(raw==0, "timed output mismatch")
            del y, bad
        out["warmup" if k<2 else "measured"].append(calls)
    out["median"] = {arm:{metric:median(z[metric] for q in out["measured"] for z in q if z["arm"]==arm)
                          for metric in ("device_ms","wall_ms")} for arm in "AB"}
    return out


def peer_checks(r, args, ctx, expected):
    # Measure the unmodified selectors. Do not pretend an A3 implements A5.
    result = []
    s = args["s"]
    kernels = importlib.import_module(PKG + ".layers.npu.mhc_kernels")
    for label in "CD":
        m = r.modules[label]
        clean(r)
        need(not m._use_npu_mhc_kernels(s) and not kernels.mhc_kernels_supported(s), "A3 selection")
        need(N.mem_get_info()[0] >= 7 * len(s) * ROW + 4 * GIB, "peer prefix headroom")
        layer = m.Magi2HyperConnection(r.cfg.Magi2Config(),3).to(DEVICE).eval()
        layer.load_state_dict(r.hc.state_dict(), strict=True)
        with patch.object(m,"_project_mhc_chunked",side_effect=AssertionError("unexpected A5 projection")), \
             patch.object(kernels,"mhc_pre_mix",side_effect=AssertionError("unexpected A5 mix")):
            hp, hr, mixed = layer.pre(s,ctx)
        got = dict(s=s,out=mixed,h_post=hp,h_res=hr)
        before = {k:tensor_hash(x) for k,x in got.items()}
        need(before==expected["inputs"], "peer pre divergence")
        clean(r)
        need(N.mem_get_info()[0] >= 6 * len(s) * ROW + 4 * GIB, "peer post headroom")
        trace={}
        y = observed(r, layer.post, got, trace)
        check_output(r, y, got)
        z=dict(arm=label, rows=len(s), a5_predicate=False, pre_inputs=before,
               output=tensor_hash(y), operations=trace)
        need(trace==dispatch(len(s),"A" if label=="C" else "B"), "peer post route")
        need(z["output"] == expected["comparison"]["sha256"][0], "peer post mismatch")
        result.append(z)
        del y, got, hp, hr, mixed, layer
    return result

def check_short_peer(r, args, ctx):
    # Select rows inside the same multi-modal shard. These are not new SP sizes.
    need(list(ctx.sizes)==[128779,3874,128], "rank 5 layout")
    aa,bb,cc = args["s"].split(list(ctx.sizes))
    notes = []
    for n, n_audio, n_text in ((8193,8,2),(28420,400,128)):
        sizes = [n-n_audio-n_text,n_audio,n_text]
        sub = torch.cat((aa[-sizes[0]:],bb[:n_audio],cc[:n_text])).contiguous()
        sc = SimpleNamespace(sizes=sizes)
        hp, hr, mixed = r.hc.pre(sub,sc)
        aa0 = dict(s=sub,out=mixed,h_post=hp,h_res=hr)
        expected = {k:tensor_hash(x) for k,x in aa0.items()}
        ref = r.post["A"](*aa0.values())
        other = r.post["B"](*aa0.values())
        cmp = compare(r,ref,other,n)
        need(cmp["nonfinite_words"]==[0,0] and cmp["differing_bytes"]==0, "sample A/B")
        del ref,other
        sides=peer_checks(r,aa0,sc,dict(inputs=expected,comparison=cmp))
        need({k:tensor_hash(x) for k,x in aa0.items()}==expected,"sample mutation")
        notes.append(dict(sizes=sizes,comparison=cmp,peers=sides))
        del aa0, hp, hr, mixed, sub
    return notes


def main():
    global N, DEVICE, pytest, torch
    print("Evidence directory", REPORT, flush=True)
    sys.dont_write_bytecode = True
    plain_sources()
    grab_sources()
    idle()
    os.environ['PYTORCH_NPU_ALLOC_CONF']='expandable_segments:True'
    need(os.getenv('WORLD_SIZE','1')=='1','requires rank-local process')
    record["allocator"] = os.environ["PYTORCH_NPU_ALLOC_CONF"]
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

    r = setup(record)
    g=geometry("refs")
    rowset=record["layout"]={"geometry":g,"ranks":[]}
    save()
    with torch.inference_mode():
        seq, times = pack(r,g,rowset)
        record["packed_cpu_equal"]={k:rowset["packed"][k]==v for k,v in CPUREF.items()}
        save()
        for rank in (5,7,0,1,2,3,4,6):
            record["status"] = "rank "+str(rank)
            row = {"layout":shard(g,rank)}
            rowset["ranks"].append(row)
            print(record["status"],row["layout"]["sizes"],flush=True)
            save()
            args,ctx = run_rank(r,seq,times,row,save)
            verify_row(g,rank,row)
            print("RANK_OK", rank,row["A"]["peak_bytes"],row["B"]["peak_bytes"], flush=True)
            if rank in (5,7,0):
                row["times"] = timed(r,args,row["comparison"]["sha256"][0],rank)
                print("TIMED",rank,row["times"]["median"],flush=True)
                save()
            if rank==5:
                clean(r)
                row["peer_free"] = int(N.mem_get_info()[0])
                row["peer"]=peer_checks(r,args,ctx,row)
                save()
                row["peer_under_65k"]=check_short_peer(r,args,ctx)
                print("PEER_OK",rank,flush=True)
                save()
            if "peer" in row or "times" in row:
                row["after_extra"] = {k:tensor_hash(x) for k,x in args.items()}
                need(row["after_extra"]==row["inputs"], "input mutation after extra probes")
            del args,ctx
            clean(r)
        need(len(rowset["ranks"])==8, "SP coverage")
        del seq,times
        clean(r)
    record["status"]="complete"


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        record.update(status="failed",reason=str(exc)[:360])
        raise
    finally:
        record["ended"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
        save()
        print("REPORT",REPORT,record["status"],sha(OUTPUT),flush=True)
