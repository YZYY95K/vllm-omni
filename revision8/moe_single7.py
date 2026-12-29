#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A3-only, synthetic single MoE layer with the MAGI-2 sequence and both adapters.

Use the pinned v7 lab, with base/, head/, rsi/ and the original helpers in place.
Only run on the verified idle allocation. Examples, from the unpacked lab:

    export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
    python -B moe_single7.py --smoke --out proof/moe-smoke
    python -B moe_single7.py --rows 11738 --out proof/moe-small
    python -B moe_single7.py --rows 28420 --chunks 250000 16384 --out proof/moe-long
    python -B moe_single7.py --verify proof/moe-long

Smoke performs an 8193-row traced pair and checks real CANN routing. It never
contributes timings. The other commands record all attempts with exit 0 for
completed numerical comparisons, including slower runs. Inspect point checks.
250000 is the model default. 16384 is an optional memory stress comparison,
inspired by recipes/models/sand-ai/MAGI-2.yaml (910B / 950PR, not an A3 default).
Token budgets use compact synthetic grids. No checkpoint, VAE, service or DLO.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
BASE = "03fc5b510e571e8d39646fd071e219aad431ffb5"
HEAD = "be787c7feb76b5a502dd6f97bb8d8e5548d9ad37"
TREE = "baad07b25239ad4b940f5c01d9dcde66256eaed2"
FIXTURES = {
    "prep7.py": "61ce0a14632ef16a5e865f8bd851bcabdb8a3e4ee95fb7dac1248f9ed957cda9",
    "direct_magi7.py": "98a6e8afdd9c964e9f164cc7f4e98ad660c58838da28c1a44f6263fac2df964e",
    "trial_v7.py": "af303ec19bfd498e8ac7c6a0da196a54c476f8237757e1fb7d0fd5453c64b300",
    "native_long7.py": "0a6d2479da86c76a8401e6544e85008e30512e3b42156d0a0b54bb273f0d71e0",
}
NPU_MOE_BLOB = "1510462563d9f9f37ea24fcfbd51eaa6f7b783a2"
OPS = ("npu_fused_infer_attention_score_v2", "npu_moe_init_routing_v2",
       "npu_grouped_matmul", "npu_clipped_swiglu", "npu_moe_token_unpermute")
GIB = 1 << 30
CONTROL, WEIGHT, FIRST = 438880, 438800, 438900
CASES = (8193, 11738, 28420, 32068)
LIMITS = (250000, 16384, 32768)


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare(report):
    sys.dont_write_bytecode = True
    need(Path.cwd().resolve() == ROOT, "run from the unpacked v7 directory")
    for name, expected in FIXTURES.items():
        need(sha((ROOT / name).read_bytes()) == expected, "helper changed: " + name)
    import prep7 as p
    need((p.BASE, p.HEAD, p.TREE) == (BASE, HEAD, TREE), "v7 pins")
    report["git"] = [p.confirm(p.A, BASE), p.confirm(p.B, HEAD), p.confirm(p.I, p.IR)]
    need(report["git"][1]["tree"] == TREE, "unexpected candidate tree")
    need(set(p.git(p.B, "diff", "--name-only", BASE, HEAD).splitlines()) ==
         {p.SRC, p.TEST, ".buildkite/npu/test-npu-ready.yml"}, "unexpected source differences")
    need(os.getenv("ASCEND_RT_VISIBLE_DEVICES") == "0", "one assigned logical device required")
    need("WORLD_SIZE" not in os.environ or os.environ["WORLD_SIZE"] == "1", "rank-local only")
    sys.path.insert(0, str(p.I / "src"))
    from inferrsi.apps.host.platforms import ascend
    smi = subprocess.check_output(["npu-smi", "info"], text=True, timeout=30)
    mapping = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=30)
    driver = ascend._parse_npu_smi_driver_version(smi)
    cards = ascend._parse_npu_smi_phy_devices(smi, driver_version=driver)
    jobs, seen = ascend._parse_npu_smi_processes(smi)
    visible = os.environ.get("ASCEND_VISIBLE_DEVICES", "").split(",")
    need(all(i.isdigit() for i in visible) and len(set(visible)) == len(visible), "allocation IDs")
    need(seen and not jobs and len(cards) == len(visible), "occupancy or allocation changed")
    need({str(c["phy_id"]) for c in cards} == set(visible)
         and all(c["health"].casefold() == "ok" for c in cards), "chip health")
    chosen, = [c for c in cards if str(c["phy_id"]) == visible[0]]
    indices = [str(chosen[k]) for k in ("npu_id", "chip_id")] + ["0", visible[0]]
    need(all(i.isdigit() for i in indices) and
         re.search(r"(?m)^\s*" + r"\s+".join(indices) + r"(?:\s|$)", mapping), "physical chip mapping")
    report.update(physical=indices, smi_sha256=sha(smi.encode()), idle=True, driver=driver, fixtures=FIXTURES)
    sys.path.pop(0)
    os.environ["MAGI2_NATIVE_T"] = "8193"

    import native_long7 as d
    import direct_magi7 as i
    import numpy as np
    import torch_npu

    t, n = d.torch, d.torch.npu
    t.set_num_threads(2)
    need(not d.dist.is_initialized() and n.is_available() and n.device_count() == 1, "single chip")
    n.set_device(0)
    d.NPU, d.DEVICE, d.torch_npu = n, t.device("npu:0"), torch_npu
    need(n.get_device_name(0) == "Ascend910_9362" and n.current_device() == 0, "expected A3 910C")
    need(not t.is_autocast_enabled("npu") and not t.are_deterministic_algorithms_enabled(), "execution mode")
    report.update(chip=n.get_device_name(0), torch=str(t.__version__), torch_npu=str(torch_npu.__version__),
                  python=sys.version, numpy=np.__version__, cann=str(getattr(t.version, "cann", None)),
                  initial_free_total=list(n.mem_get_info()), ops={k: callable(getattr(torch_npu, k, None)) for k in OPS})
    need(all(report["ops"].values()), "required CANN operators missing: " +
         ", ".join(k for k, v in report["ops"].items() if not v))
    need(n.mem_get_info()[0] >= 49 * GIB, "insufficient free memory before model allocation")
    i.prepare_imports()
    sys.modules["vllm_omni.diffusion.attention.layer"].Attention = d.Attention
    sys.modules["vllm_omni.diffusion.attention.backends.abstract"].AttentionMetadata = d.AttentionMetadata
    a, b = i.load_models()
    # Only the FPS constant is imported by data_proxy. No pixel/media I/O.
    if i.PKG + ".references" not in sys.modules:
        i.namespace(i.PKG + ".references", REFERENCE_VIDEO_FPS=d.REFERENCE_VIDEO_FPS)
    need(sys.modules[i.PKG + ".references"].REFERENCE_VIDEO_FPS == 12.5, "reference fps")
    modules = {k: importlib.import_module(i.PKG + "." + k) for k in
               ("configuration", "data_proxy", "layers.npu.mh_moe", "layers.npu.attention_ops")}
    report["imports"] = i.record
    report["module_blobs"] = {}
    for name, module in modules.items():
        path = Path(p.SRC).parent / (name.replace(".", "/") + ".py")
        need(Path(module.__file__).resolve() == (p.B / path).resolve(), name)
        expected = NPU_MOE_BLOB if name.endswith(".mh_moe") else d.BLOBS[name.replace(".", "/") + ".py"]
        need(p.git(p.B, "hash-object", path.as_posix()) == expected, "wrong module " + name)
        report["module_blobs"][name] = expected
    post = {"A": a.Magi2HyperConnection.post, "B": b.Magi2HyperConnection.post}
    report["post_sha256"] = {k: sha(inspect.getsource(v).encode()) for k, v in post.items()}
    need(report["post_sha256"] == d.METHOD_SHA256, "wrong post implementation")
    need((b._A3_MHC_POST_MIN_ROWS, b._A3_MHC_POST_CHUNK_ROWS) == (8192, 256), "tile constants")
    need(all(os.getenv(k) is None for k in ("MAGI2_MHC_FUSION", "MAGI2_DETERMINISTIC", "MAGI2_NORM_ROPE")),
         "unexpected flags")
    probe = t.zeros(1, 4, 6144, dtype=t.bfloat16, device=d.DEVICE)
    for m in (a, b):
        need(m._use_npu_kernels(probe) and not m._use_npu_mhc_kernels(probe) and
             not m._use_mhc_kernels(probe), "default fallback dispatch")
    return SimpleNamespace(d=d, m=b, post=post, t=t, n=n, np=np, backend=torch_npu, p=p,
                           cfg=modules["configuration"], data=modules["data_proxy"],
                           expert=modules["layers.npu.mh_moe"])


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


def model(r, report):
    full = r.cfg.Magi2Config()
    full.validate()
    need(full.num_layers == 40 and 2 in full.moe.layers and 2 not in full.multimodal_layers, "layer 2")
    need((full.num_heads_q, full.num_heads_kv, full.head_dim, full.hidden_size,
          full.num_streams, full.sinkhorn_iterations, full.moe.chunk_rows) ==
         (64, 8, 128, 6144, 4, 20, 250000), "model dimensions")
    # Construct the stock wrapper with no blocks. Append precisely the
    # non-multimodal MoE at released layer index 2. No other blocks are loaded.
    shell = replace(full, num_layers=0, multimodal_layers=(), moe=replace(full.moe, layers=()))
    r.d.seed(WEIGHT - 1)
    with r.t.device(r.d.DEVICE):
        net = r.m.Magi2Transformer(shell)
        net.layers.append(r.m.Magi2TransformerLayer(full, 2, net.layout))
    net.to(device=r.d.DEVICE).eval()
    need(len(net.layers) == 1 and net.layout.tp.world_size == net.layout.sp.world_size == 1, "layout")
    block = net.layers[0]
    bank = block.mlp.moe_mlp
    need(isinstance(block.mlp, r.m.Magi2MoELayer) and bank.supports_npu_experts(), "no NPU MoE")
    need(bank.ep_group.world_size == 1 and bank.local_heads == 16 and bank.d_head == 512 and
         bank.d_expert == 2048 and bank.top_k == 8 and bank.num_experts == 256, "expert dimensions")
    need(block.mhc_attn.proj.num_modality == block.mhc_mlp.proj.num_modality == 1, "shared mHC")
    need(tuple(bank.W_gate_up.shape) == (4096, 4096, 512) and tuple(bank.W_down.shape) == (4096, 512, 2048)
         and bank.W_gate_up.dtype == bank.W_down.dtype == r.t.bfloat16, "expert weights")
    r.expert.enable_mhmoe_if_available(net)
    need(not block.mlp.use_mhmoe and bank.flashinfer is None, "expected native NPU experts")
    report.update(layer_index=2, executed_layers=1, source_config=asdict(full), seed_start=WEIGHT,
                  parameter_count=sum(x.numel() for x in net.parameters()), parameters={})
    for i, (name, weight) in enumerate(net.named_parameters()):
        report["parameters"][name] = init_weight(r, weight, name, WEIGHT + i)
    bias = bank.router.expert_bias
    report["router_bias"] = init_weight(r, bias, "router.expert_bias", WEIGHT + 500)
    report["parameter_bytes"] = sum(x["bytes"] for x in report["parameters"].values())
    report["expert_bytes"] = sum(x["bytes"] for k, x in report["parameters"].items()
                                 if k.endswith(("W_gate_up", "W_down")))
    need(report["expert_bytes"] == 24 * GIB, "expected full 24 GiB of BF16 expert parameters")
    r.d.sync()
    r.n.empty_cache()
    report["after_weight_load_free_total"] = list(r.n.mem_get_info())
    return net


def sample_factory(r, net, row):
    d, data = r.d, r.data
    n = row["rows"]
    grid, audio_len, text_len = d.GRIDS[n]
    ref_rows = 3648 if n == 32068 else 0
    need(math.prod(grid) + audio_len + text_len + ref_rows == n, "wrong grid budget")
    d.seed(WEIGHT + 600)

    def rand(*shape):
        return r.t.randn(*shape, device=d.DEVICE, dtype=r.t.float32)

    text = rand(text_len, 5120)
    refs = data.Magi2References()
    if ref_rows:
        refs.images.append(rand(48, 1, 16, 32))
        refs.videos.append(rand(48, 14, 8, 28))
    seq = data.Magi2Sequence(r.cfg.Magi2GenerationConfig(), grid=grid, audio_len=audio_len,
                             text=text, refs=refs, device=d.DEVICE, world_size=1)
    need(seq.valid == seq.total == n, "unplanned padding")
    times = r.t.tensor([0.] + [0.625] * (grid[0] - 1), device=d.DEVICE, dtype=r.t.float32)
    row.update(latent_grid=list(grid), audio_hops=audio_len, text_rows=text_len, ref_rows=ref_rows,
               static_input_seed=WEIGHT + 600, text_sha256=d.tensor_hash(seq.text),
               ref_sha256=[d.tensor_hash(x) for x in refs.images + refs.videos],
               modality_sha256=d.tensor_hash(seq.modality), coords_sha256=d.tensor_hash(seq.coords),
               times_sha256=d.tensor_hash(times), image_spans=seq.image_spans, video_spans=seq.ref_video_spans)

    def sample(seed, record):
        d.seed(seed)
        video, audio = rand(48, *grid), rand(audio_len, 64)

        def fingerprint():
            return [d.tensor_hash(z) for z in (video, audio, times, seq.text, seq.coords, seq.modality)]

        record.update(seed=seed, input_hashes=fingerprint())
        return (lambda: seq.forward(net, video, times, audio, 0.375)), fingerprint

    return sample


def chunks(n, limit):
    count = math.ceil(n / limit)
    return [n // count + int(i < n % count) for i in range(count)]


def tiles(n, arm):
    return [min(256, n - k) for k in range(0, n, 256)] if arm == "B" else [n]


def routes(r, probs, ids):
    np = r.np
    p = probs.float().contiguous().cpu().numpy()
    ix = ids.contiguous().cpu().numpy()
    need(ix.shape == p.shape and ix.ndim == 3 and ix.shape[0] == 16 and ix.shape[2] == 8, "top8")
    need(ix.dtype.kind == "i" and ix.min() >= 0 and ix.max() < 256, "head-local expert indices")
    need(not (np.diff(np.sort(ix, axis=-1), axis=-1) == 0).any(), "repeated IDs within top8")
    mass_error = float(np.abs(p.sum(axis=-1) - 5.16).max())
    need(np.isfinite(p).all() and (p > 0).all() and mass_error < 1e-4, "router mass")
    counts = [len(np.unique(actual)) for actual in ix]
    need(min(counts) > 1, "degenerate routing")
    return dict(rows=ix.shape[1], distinct_per_head=counts, routes=int(ix.size),
                max_mass_error=mass_error, id_sha256=sha(ix.tobytes()), probability_sha256=sha(p.tobytes()))


@contextmanager
def install_post(r, method):
    cls = r.m.Magi2HyperConnection
    original = cls.post
    need(original is r.post["B"], "unrestored post")
    try:
        cls.post = staticmethod(method)
        yield
    finally:
        cls.post = staticmethod(original)


def before(r):
    r.d.sync()
    r.n.reset_peak_memory_stats()
    return dict(live_bytes=r.n.memory_allocated(), reserved_bytes=r.n.memory_reserved())


def after(r, stat):
    r.d.sync()
    stat.update(max_allocated_bytes=r.n.max_memory_allocated(), max_reserved_bytes=r.n.max_memory_reserved())
    stat["peak"] = stat["max_allocated_bytes"] - stat["live_bytes"]
    stat["additional_reserved"] = stat["max_reserved_bytes"] - stat["reserved_bytes"]
    need(stat["peak"] > 0 and stat["additional_reserved"] >= 0, "invalid peak")


def trace(r, row, arm, call):
    """Instrument one untimed pass. The clocked path has none of these hooks."""
    t, n, cls = r.t, row["rows"], r.m.Magi2HyperConnection
    hit, posts, path, route_data = Counter(), [], [], []
    sizes = []
    moe = r.m.Magi2MultiHeadMoE
    monitored = {cls.pre.__code__: "pre", cls._sinkhorn.__code__: "sinkhorn",
                 r.m.Magi2MoELayer.forward.__code__: "moe", r.m.Magi2TransformerLayer.forward.__code__: "block",
                 r.expert.routed_experts.__code__: "routed", moe._route.__code__: "router",
                 moe._experts_reference.__code__: "reference", r.m._torch_attention_with_lse.__code__: "slow"}
    prior = sys.getprofile()
    original = {k: getattr(r.backend, k) for k in OPS}
    einsum = t.einsum

    def profile(frame, event, arg):
        if event == "call":
            key = monitored.get(frame.f_code)
            if key is not None:
                hit[key] += 1
        elif event == "return" and frame.f_code is moe._route.__code__ and arg is not None:
            route_data.append(routes(r, *arg))

    def wrap(name):
        def op(*args, **kwargs):
            hit[name] += 1
            if name == OPS[0]:
                need(kwargs["num_query_heads"] == 64 and kwargs["num_key_value_heads"] == 8 and
                     kwargs["input_layout"] == "TND" and kwargs["return_softmax_lse"], "score_v2 config")
                need(tuple(args[0].shape) == (n, 64, 128) and tuple(args[1].shape) == (n, 8, 128), "QK shape")
            if name == OPS[1]:
                path.append(dict(group_rows=len(args[0]), expert_num=int(kwargs["expert_num"]),
                                 active_num=int(kwargs["active_num"])))
            return original[name](*args, **kwargs)
        return op

    def contraction(eq, *args, **kwargs):
        if eq == "tij,tjc->tic":
            sizes.append(len(args[1]))
        return einsum(eq, *args, **kwargs)

    def hooked(s, out, hp, hr):
        tensors = (s, out, hp, hr)
        need([tuple(x.shape) for x in tensors] == [(n, 4, 6144), (n, 6144), (n, 4), (n, 4, 4)], "post X")
        need(all(x.device == r.d.DEVICE and x.dtype == t.bfloat16 for x in tensors) and s.is_contiguous(),
             "post input contract")
        sizes.clear()
        stat = before(r)
        y = r.post[arm](*tensors)
        after(r, stat)
        need(sizes == tiles(n, arm) and y.shape == s.shape and y.dtype == s.dtype, "post dispatch")
        posts.append(dict(tiles=list(sizes), memory=stat,
                          sha256=[r.d.tensor_hash(z) for z in (*tensors, y)]))
        return y

    try:
        for name in OPS:
            setattr(r.backend, name, wrap(name))
        t.einsum = contraction
        with install_post(r, hooked):
            sys.setprofile(profile)
            outputs = call()
    finally:
        sys.setprofile(prior)
        t.einsum = einsum
        for name in OPS:
            setattr(r.backend, name, original[name])
    parts = chunks(n, row["chunk_rows"])
    groups = 4 * len(parts)
    expected = Counter(dict(pre=2, sinkhorn=2, moe=1, block=1, routed=1, router=len(parts)))
    expected.update(dict(zip(OPS, (1, groups, 2 * groups, groups, groups), strict=True)))
    need(hit == expected, f"missing native ops: {hit} expected {expected}")
    need([v["rows"] for v in route_data] == parts, "MoE dispatch chunks")
    need(len(posts) == 2 and sum(v["routes"] for v in route_data) == n * 16 * 8, "top8 count")
    need(path == [dict(group_rows=k * 4, expert_num=1024, active_num=k * 32)
                  for k in parts for _ in range(4)], "GMM grouping")
    return outputs, dict(calls=dict(hit), post=posts, routes=route_data, groups=path)


def run(r, arm, call, timed=False):
    with install_post(r, r.post[arm]):
        if not timed:
            ans = call()
            r.d.sync()
            return ans
        start, stop = r.n.Event(enable_timing=True), r.n.Event(enable_timing=True)
        stats = before(r)
        t0 = time.perf_counter()
        start.record()
        value = call()
        stop.record()
        r.d.sync()
        stats.update(wall_ms=(time.perf_counter() - t0) * 1000, ms=float(start.elapsed_time(stop)))
        after(r, stats)
        need(min(stats["ms"], stats["wall_ms"]) > 0, "clock")
        return value, stats


def capture(r, row, out):
    import numpy as np
    outputs = {}
    for name, x, shape in zip(("video", "audio"), out, ((48, *row["latent_grid"]), (row["audio_hops"], 64)),
                              strict=True):
        need(x.device == r.d.DEVICE and x.dtype == r.t.float32 and tuple(x.shape) == shape, "velocity layout")
        a = x.contiguous().cpu().numpy().copy()
        need(np.isfinite(a).all() and np.ptp(a) > 0, "nonfinite or degenerate output")
        outputs[name] = a
    return outputs


def fingerprints(outputs):
    return {k: dict(shape=list(v.shape), bytes=int(v.nbytes), sha256=sha(memoryview(v).cast("B")))
            for k, v in outputs.items()}


def compare(outputs, pair):
    import numpy as np
    a, b = outputs["A"], outputs["B"]
    pair["bit_differences"] = {k: int(np.count_nonzero(a[k].view(np.uint32) != b[k].view(np.uint32)))
                               for k in ("video", "audio")}
    pair["fingerprints"] = {k: fingerprints(outputs[k]) for k in "AB"}
    pair["exact"] = not any(pair["bit_differences"].values()) and \
        pair["fingerprints"]["A"] == pair["fingerprints"]["B"]
    need(pair["exact"], "velocity mismatch")


def preserve(dest, outputs, pair):
    import numpy as np
    dest.mkdir()
    pair["files"] = {}
    for arm, data in outputs.items():
        for name, x in data.items():
            file = dest / (arm + "-" + name + ".npy")
            with file.open("xb") as f:
                np.save(f, x, allow_pickle=False)
            raw = np.load(file, allow_pickle=False)
            need(np.array_equal(raw.view(np.uint32), x.view(np.uint32)), "saved velocity")
            pair["files"][file.name] = sha(file.read_bytes())


def summary(pairs):
    result = {}
    for field in ("ms", "wall_ms", "peak", "max_allocated_bytes", "max_reserved_bytes", "additional_reserved"):
        a, b = [[p[k][field] for p in pairs] for k in "AB"]
        x, y = median(a), median(b)
        result[field] = dict(A=x, B=y, delta=y-x, percent=(y/x-1)*100 if x else None,
                             range_A=[min(a), max(a)], range_B=[min(b), max(b)],
                             B_lower=sum(m > n for m, n in zip(a, b)), B_not_higher=y <= x,
                             order={o: {k: median(p[k][field] for p in pairs if p["order"] == o)
                                        for k in "AB"} for o in ("AB", "BA")})
    return result


def test_case(r, net, row, target, smoke, save):
    n = row["rows"]
    limit = row["chunk_rows"]
    expected = chunks(n, limit)
    r.d.sync()
    r.n.empty_cache()
    free = r.n.mem_get_info()[0]
    row.update(phase="preflight", free_bytes_before_shape=free, expert_chunks=expected)
    save()
    # Guard before every case. A single MoE GMM processes four heads times eight
    # routes per row. Gate/up and clipped activations alone occupy 393216 B per
    # chunk row. Allow for both shuffled and retained states, weight conversion
    # and additional workspaces. Never reduce heads or silently change chunks.
    reserve = 12 * GIB + n * 160 * 1024 + max(expected) * 512 * 1024
    row["required_free"] = reserve
    need(free >= reserve, f"free {free} below conservative floor {reserve}")
    net.layers[0].mlp.moe_mlp.chunk_rows = limit
    sample = sample_factory(r, net, row)
    row["phase"] = "trace"
    ctrl = row["control"] = {}
    save()
    call, inputs = sample(CONTROL, ctrl)
    fresh = {}
    for arm in "AB":
        output, ctrl[arm] = trace(r, row, arm, call)
        fresh[arm] = capture(r, row, output)
        del output
        save()
    compare(fresh, ctrl)
    for name in ("routes", "groups", "calls"):
        need(ctrl["A"][name] == ctrl["B"][name], name + " differs")
    need([v["sha256"] for v in ctrl["A"]["post"]] == [v["sha256"] for v in ctrl["B"]["post"]],
         "post input or residual mismatch")
    need(inputs() == ctrl["input_hashes"], "trace input modified")
    ctrl["same_intermediates"] = True
    if smoke:
        preserve(target, fresh, ctrl)
        row["phase"] = "smoke_only"
        save()
        return

    row["phase"] = "controls"
    ctrl["repeats"] = {}
    for arm in "AB":
        ctrl["repeats"][arm] = []
        for _ in range(2):
            unwrapped = capture(r, row, run(r, arm, call))
            ctrl["repeats"][arm].append(fingerprints(unwrapped))
            need(all(r.np.array_equal(unwrapped[k].view(r.np.uint32), reference.view(r.np.uint32))
                     for k, reference in fresh[arm].items()), "repeat control mismatch")
    need(inputs() == ctrl["input_hashes"], "control input modified")
    row["phase"] = "warmup"
    row["warmup_order"] = "ABBA"
    save()
    for arm in row["warmup_order"]:
        run(r, arm, call)
    del call, inputs, fresh, unwrapped

    row["phase"] = "paired"
    pairs = row["pairs"] = []
    for i in range(12):
        pair = dict(order="BA" if i % 2 else "AB")
        call, inputs = sample(FIRST + i, pair)
        pairs.append(pair)
        outputs = {}
        for arm in pair["order"]:
            output, pair[arm] = run(r, arm, call, timed=True)
            outputs[arm] = capture(r, row, output)
            del output
            need(inputs() == pair["input_hashes"], "timed input modified")
        del call, inputs
        if i == 0:
            preserve(target, outputs, pair)
        compare(outputs, pair)
        need(pair["A"]["live_bytes"] == pair["B"]["live_bytes"], "baseline allocation differs within pair")
        save()
    row["summary"] = summary(pairs)
    row["both_time_medians_not_higher"] = all(row["summary"][k]["B_not_higher"] for k in ("ms", "wall_ms"))
    row["incremental_allocated_median_lower"] = row["summary"]["peak"]["delta"] < 0
    row["phase"] = "complete"
    save()


def verify(out):
    import numpy as np
    report = json.loads((out / "result.json").read_bytes())
    smoke = report["smoke"]
    need(report["driver_sha256"] == sha(Path(__file__).read_bytes()) and report["fixtures"] == FIXTURES, "script")
    need((report["base"], report["head"], report["tree"]) == (BASE, HEAD, TREE), "pins")
    need(report["git"][0]["commit"] == BASE and report["git"][1]["commit"] == HEAD and
         report["git"][1]["tree"] == TREE and report["module_blobs"]["layers.npu.mh_moe"] == NPU_MOE_BLOB, "git")
    need(report["expert_bytes"] == 24 * GIB and report["chip"] == "Ascend910_9362" and
         report["layer_index"] == 2 and report["executed_layers"] == 1 and all(report["ops"].values()), "layer")
    need(report["status"] == ("smoke_only" if smoke else "complete"), "incomplete")
    need([(r["rows"], r["chunk_rows"]) for r in report["cases"]] ==
         [(n, lim) for n in report["planned_rows"] for lim in report["planned_limits"]], "case coverage")
    for row in report["cases"]:
        n, limit = row["rows"], row["chunk_rows"]
        parts = chunks(n, limit)
        ctrl = row["control"]
        need(row["phase"] == report["status"] and parts == row["expert_chunks"], "case")
        need(ctrl["exact"] and ctrl["same_intermediates"] and ctrl["seed"] == CONTROL, "trace")
        for arm in "AB":
            c = ctrl[arm]
            need(len(c["post"]) == 2 and all(item["tiles"] == tiles(n, arm) for item in c["post"]), "tiles")
            need([i["rows"] for i in c["routes"]] == parts and sum(i["routes"] for i in c["routes"]) == n*128,
                 "routing")
            need(c["calls"]["npu_fused_infer_attention_score_v2"] == 1 and
                 c["calls"]["npu_grouped_matmul"] == 8 * len(parts), "CANN")
            if not smoke:
                need(ctrl["repeats"][arm] == [ctrl["fingerprints"][arm]] * 2, "repeats")
        need(ctrl["A"]["routes"] == ctrl["B"]["routes"], "route mismatch")
        need([v["sha256"] for v in ctrl["A"]["post"]] == [v["sha256"] for v in ctrl["B"]["post"]], "traces")
        if smoke:
            need("pairs" not in row, "smoke polluted timings")
            first = ctrl
        else:
            pairs = row["pairs"]
            need(len(pairs) == 12 and row["warmup_order"] == "ABBA", "repetitions")
            for index, p in enumerate(pairs):
                need(p["order"] == ("BA" if index % 2 else "AB") and p["seed"] == FIRST + index, "order")
                need(p["exact"] and p["fingerprints"]["A"] == p["fingerprints"]["B"] and
                     p["bit_differences"] == {"video": 0, "audio": 0}, "exactness")
                need(p["A"]["live_bytes"] == p["B"]["live_bytes"], "live allocation")
                for arm in "AB":
                    v = p[arm]
                    need(v["peak"] == v["max_allocated_bytes"] - v["live_bytes"] > 0 and
                         min(v["ms"], v["wall_ms"]) > 0, "measurements")
            need(summary(pairs) == row["summary"], "statistics")
            need(row["both_time_medians_not_higher"] == all(row["summary"][k]["B_not_higher"]
                                                            for k in ("ms", "wall_ms")), "time verdict")
            need(row["incremental_allocated_median_lower"] == (row["summary"]["peak"]["delta"] < 0), "peak verdict")
            first = pairs[0]
        src = out / f"t{n}-c{limit}"
        saved = {}
        for arm in "AB":
            saved[arm] = {}
            for name, shape in (("video", (48, *row["latent_grid"])), ("audio", (row["audio_hops"], 64))):
                f = src / (arm + "-" + name + ".npy")
                need(sha(f.read_bytes()) == first["files"][f.name], "saved file")
                v = np.load(f, allow_pickle=False)
                need(v.shape == shape and v.dtype == np.float32 and np.isfinite(v).all(), "velocity")
                saved[arm][name] = v
            need(fingerprints(saved[arm]) == first["fingerprints"][arm], "output digest")
        compare(saved, {})
        print("Verified", row["phase"], n, limit, "per-post extra allocated bytes",
              [[x["memory"]["peak"] for x in ctrl[k]["post"]] for k in "AB"], flush=True)
        if not smoke:
            print("12 exact pairs", {k: [round(row["summary"][k][a], 6) for a in "AB"]
                                     for k in ("ms", "wall_ms", "peak")},
                  "both clocks not higher", row["both_time_medians_not_higher"],
                  "peak lower", row["incremental_allocated_median_lower"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rows", type=int, nargs="+", choices=CASES)
    parser.add_argument("--chunks", type=int, nargs="+", choices=LIMITS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        need(not any((args.rows, args.chunks, args.smoke, args.out)), "standalone --verify")
        verify(args.verify)
        return
    need(args.out, "set a new output path")
    need(not args.smoke or not (args.rows or args.chunks), "smoke uses its own fixed profile")
    rows = [8193] if args.smoke else (args.rows or [11738])
    limits = args.chunks or [250000]
    need(len(rows) == len(set(rows)) and len(limits) == len(set(limits)), "duplicate cases")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(base=BASE, head=HEAD, tree=TREE, smoke=args.smoke, cases=[], status="starting", started=now(),
                  driver_sha256=sha(Path(__file__).read_bytes()), argv=sys.argv, planned_rows=rows,
                  planned_limits=limits, rank_layout="TP1 SP1 EP1",
                  scope="Untrained layer 2 plus both adapters on compact latent grids. No checkpoint, VAE or serving.",
                  substitutions=["Standalone platform, logging and import adapters from direct_magi7",
                                 "Custom-attention wrapper and metadata from native_long7",
                                 "Only the references FPS constant, no media loading",
                                 "Stock transformer shell populated with one real layer, no other layers",
                                 "Timing boundaries include sequence packing and velocity projection"])

    def save():
        report["elapsed_seconds"] = round(time.monotonic() - start, 3)
        tmp = out / "result.partial"
        tmp.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        tmp.replace(out / "result.json")

    try:
        save()
        r = prepare(report)
        report["status"] = "materializing one full layer"
        save()
        with r.t.inference_mode():
            net = model(r, report)
            print("model", report["parameter_count"], report["parameter_bytes"],
                  "remaining", report["after_weight_load_free_total"], flush=True)
            save()
            for n in rows:
                for limit in limits:
                    row = dict(rows=n, chunk_rows=limit)
                    report["cases"].append(row)
                    report["status"] = f"t{n}-c{limit}"
                    print("begin", report["status"], now(), flush=True)
                    save()
                    test_case(r, net, row, out / report["status"], args.smoke, save)
                    print("finish", report["status"], now(), flush=True)
        r.p.confirm(r.p.A, BASE)
        r.p.confirm(r.p.B, HEAD)
        report["status"] = "smoke_only" if args.smoke else "complete"
        report["finished"] = now()
        save()
        verify(out)
    except Exception:
        report["failed_stage"] = report["status"]
        report["error"] = traceback.format_exc()
        report["status"] = "interrupted"
        save()
        raise


if __name__ == "__main__":
    main()
