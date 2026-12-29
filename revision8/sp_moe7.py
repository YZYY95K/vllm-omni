#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A3 x2. One full-width, untrained MAGI-2 MoE block (index 2) with both adapters.

Use the unpacked v7 kit with the pinned workers and clean base/ and head/ trees.
Run jobs serially on the idle allocation, with a new destination each time.

    export ASCEND_RT_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2
    torchrun --standalone --nproc-per-node=2 --max-restarts=0 sp_moe7.py --smoke --out proof/smoke
    torchrun --standalone --nproc-per-node=2 --max-restarts=0 sp_moe7.py --rows 74543 --chunks 16384 --out proof/small
    torchrun --standalone --nproc-per-node=2 --max-restarts=0 sp_moe7.py --rows 74543 --out proof/default

A and B differ only in mHC post. Never pair outputs or compare gains across
MoE limits. The default routes up to 250000 rows at once. 16384 is an optional
memory experiment. 65535 and 57903 are separate requests if 74543 cannot run.
The synthetic text and reference latents are already encoded. No checkpoint,
other transformer blocks, full denoising, VAE, service, quality or SP8 run.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
PINS = {
    "ulysses2_7.py": "e5f5d159f7d144650819ff8a0180065c453416b2f0fcaf065e6d2beba7762a72",
    "moe_single7.py": "8c105ee2357be167e5a457d78553e0de2da9d00da109f41d38dba33a1c48f79a",
}
GIB = 1 << 30
# Width, height and frame count after decoding a silent 12.5 fps reference.
REFS = {74543: (896, 512, 25), 65535: (272, 256, 49)}
CASES = (16383, 57903, 63536, *REFS)


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def requests(sp):
    """Use the validated SP2 sampler, adding two native 10 s requests with references."""
    plan = SimpleNamespace(CASES=sp.CASES, schedule=sp.schedule)

    def geometry(d, n):
        sp.TEXT_ROWS = plan.TEXT_ROWS
        if n not in REFS:
            return sp.geometry(d, n)
        cfg, grid, _, request = sp.geometry(d, 57903)
        width, height, frames = REFS[n]
        stride, sy, sx = cfg.video_vae_stride
        fps = d.REFERENCE_VIDEO_FPS
        seconds = frames / fps
        # The reference video area_resize fast path preserves an aligned
        # source within the area limit. Both clips already have 4k+1 frames.
        require(width % sx == height % sy == 0 and width * height <= 896 * 512, "reference size")
        require(fps == 12.5 and 2 <= seconds <= 30 and (frames - 1) % stride == 0, "reference clock")
        shapes = [(48, 1, 1024 // sy, 1024 // sx),
                  (48, 1 + (frames - 1) // stride, height // sy, width // sx)]
        require((grid, request["audio_hops"], sp.TEXT_ROWS) == ((32, 32, 56), 431, 128), "target shape")
        require(math.prod(grid) + 431 + 128 + sum(math.prod(s[1:]) for s in shapes) == n, "reference budget")
        if n == 74543:
            require(shapes == sp.geometry(d, 63536)[2], "different media shapes from 63536")
        request.update(reference_groups=[{"image": 0}, {"video": 0}], image_pixels=[1024, 1024],
                       reference_video=dict(width=width, height=height, seconds=seconds, fps=fps,
                                            audio=False, assumed_frames=frames, padded_frames=frames),
                       reference_latents=[list(s) for s in shapes])
        return cfg, grid, shapes, request

    def check(d, seq, refs, n):
        if n not in REFS:
            return sp.check_packing(d, seq, refs, n)
        t, cfg = d.torch, seq.cfg
        require(seq.valid == seq.total == n and seq.static_x.shape == (n, 64), "SP1 reference layout")
        require(len(refs.images) == len(refs.videos) == 1 and not refs.audios and not refs.audio_parents,
                "expected one still and one silent video")
        prefix = d.Magi2Sequence(cfg, grid=seq.grid, audio_len=seq.audio_rows, text=seq.text,
                                 refs=d.Magi2References(), device=d.DEVICE, world_size=1)
        duration = sp.check_packing(d, prefix, d.Magi2References(), 57903)
        for key in ("coords", "modality", "static_x", "text"):
            plain = getattr(prefix, key)
            require(t.equal(getattr(seq, key)[:len(plain)], plain), "reference changed " + key)
        width, height, frames = REFS[n]
        video = ((frames - 1) // 4 + 1, height // 16, width // 16)
        require(seq.image_spans == [dict(start=57903, latent_shape=(64, 64))] and
                seq.ref_video_spans == [dict(start=61999, latent_shape=video)], "reference spans")
        for group, start, data in ((131, 57903, refs.images[0]), (132, 61999, refs.videos[0])):
            count, h, w = data.shape[1:]
            part = slice(start, start + count * h * w)
            require(t.equal(seq.static_x[part, :48].contiguous(), data.flatten(1).T.contiguous()),
                    "reference values")
            require(bool((seq.modality[part] == d.VIDEO).all()), "reference modality")
            c = seq.coords[part].cpu().view(count, h, w, 10)
            require(bool((c[..., 0] == group).all()) and
                    bool((c[..., 4:] == t.tensor([count, h, w] * 2)).all()), "reference coordinates")
            require(bool((c[..., 2] == t.arange(h)[:, None]).all()) and
                    bool((c[..., 3] == t.arange(w)).all()), "reference space")
            offsets = [0.] + [(1 + 4 * (i + .5)) / d.REFERENCE_VIDEO_FPS for i in range(count - 1)]
            times = t.tensor([(duration + group - 130 + offset) * cfg.time_pos_fps for offset in offsets],
                             dtype=t.float32)
            require(t.allclose(c[..., 1], times[:, None, None].expand_as(c[..., 1]),
                               atol=1e-5, rtol=1e-6), "reference time")
        return duration

    plan.geometry, plan.check_packing = geometry, check
    return plan


def memory_gate(d, moe, args, report, before):
    """Refuse an undersized allocation on either rank before starting the next stage."""
    d.sync()
    d.NPU.empty_cache()
    free, total = map(int, d.NPU.mem_get_info())
    padded = args.rows[0] + args.rows[0] % 2
    parts = moe.chunks(padded, args.chunks)
    # 4 local heads per grouped matmul, 8 routes per head, BF16. The packed
    # gate/up and clipped SwiGLU output overlap. Also allow 96 KiB per padded
    # row plus 8 GiB for the other activations, communication and workspace.
    overlap = max(parts) * 4 * 8 * (4096 + 2048) * 2
    after_load = max(28 * GIB, overlap + padded * 96 * 1024 + 8 * GIB)
    need = after_load + (15 * GIB if before else 0)
    stage = "before_model" if before else "after_model"
    report.setdefault("memory_gates", {})[stage] = dict(free=free, total=total, lower_limit=need,
                                                         gate_and_swiglu_bytes=overlap, route_rows=parts)
    ok = d.torch.tensor([int(free >= need)], device=d.DEVICE, dtype=d.torch.int32)
    d.dist.all_reduce(ok, group=d.dist.group.WORLD)
    d.sync()
    require(ok.item() == 2, f"insufficient free memory {stage}: rank-local {free} bytes, need {need}")


def build(tp, d, mods, moe, args, rank, report):
    t, m = d.torch, mods.model
    # The injected framework platform descriptor otherwise only advertises
    # is_npu(). Official SP-wide MoE backend selection also needs device_type.
    platform = mods.exchange.current_omni_platform
    require(platform.is_npu() and d.DEVICE.type == "npu" and
            t.accelerator.current_device_index() == d.NPU.current_device() == rank, "NPU rank")
    platform.device_type = d.DEVICE.type
    report["platform_device_type"] = platform.device_type
    full = m.Magi2Config()
    full.validate()
    require(full.num_layers == 40 and 2 in full.moe.layers and 2 not in full.multimodal_layers,
            "expected shared MoE block 2")
    require((full.hidden_size, full.num_streams, full.sinkhorn_iterations, full.text_in_channels,
             full.moe.chunk_rows) == (6144, 4, 20, 5120, 250000), "model config")
    cfg = replace(full, moe=replace(full.moe, chunk_rows=args.chunks))
    cfg.validate()
    layout = SimpleNamespace(sequence_parallel_size=2, tensor_parallel_size=1, ulysses_degree=2,
                             ring_degree=1, allgather_degree=1, ulysses_mode="strict",
                             ulysses_a2a_backend="auto", ulysses_overlap_chunks=0)
    require(mods.exchange.validate_parallel(layout, cfg) == 2, "unsupported SP layout")
    direct = mods.direct
    expert = importlib.import_module(direct.PKG + ".layers.npu.mh_moe")
    file = direct.B / Path(direct.SRC).parent / "layers/npu/mh_moe.py"
    require(Path(expert.__file__).resolve() == file.resolve() and
            direct.git(direct.B, "hash-object", str(file)) == moe.NPU_MOE_BLOB, "expert module")
    report["direct_sources"]["layers/npu/mh_moe.py"] = digest(file)
    require(all(callable(getattr(d.torch_npu, k, None)) for k in moe.OPS), "CANN kernel unavailable")
    require(expert.torch_npu is mods.npu.torch_npu is d.torch_npu, "CANN namespace")
    # Adapters use the released shapes. Only block 2 is instantiated.
    shell = replace(cfg, num_layers=0, multimodal_layers=(), moe=replace(cfg.moe, layers=()))
    d.seed(moe.WEIGHT - 1)
    with t.device(d.DEVICE):
        net = m.Magi2Transformer(shell, parallel_config=layout)
        net.layers.append(m.Magi2TransformerLayer(cfg, 2, net.layout))
    net.to(device=d.DEVICE).eval()
    topo = net.layout
    require(len(net.layers) == 1 and topo.tp.world_size == topo.outer.world_size == 1 and
            topo.ulysses.group is topo.sp.group is d.dist.group.WORLD and
            topo.ulysses.world_size == topo.sp.world_size == 2 and topo.ulysses.rank == topo.sp.rank == rank and
            not (topo.ring or topo.advanced or topo.copy_engine or topo.overlap), "not TP1/SP2 Ulysses")
    block = net.layers[0]
    attn, bank = block.attention, block.mlp.moe_mlp
    require((attn.num_heads_q, attn.num_heads_kv, attn.head_dim) == (64, 8, 128), "attention shape")
    require(block.mhc_attn.proj.num_modality == block.mhc_mlp.proj.num_modality == 1, "shared mHC")
    require(isinstance(block.mlp, m.Magi2MoELayer) and bank.supports_npu_experts() and
            bank.ep_group is topo.sp and not bank.copy_engine and bank.chunk_rows == args.chunks, "expert path")
    require((bank.num_heads, bank.local_heads, bank.head_start, bank.head_stop, bank.num_experts, bank.top_k,
             bank.d_head, bank.d_expert) == (16, 8, 8 * rank, 16, 256, 8, 512, 2048), "expert dimensions")
    require(bank.W_gate_up.shape == (2048, 4096, 512) and bank.W_down.shape == (2048, 512, 2048) and
            bank.W_gate_up.dtype == bank.W_down.dtype == t.bfloat16, "expert shard")
    expert.enable_mhmoe_if_available(net)
    require(not block.mlp.use_mhmoe and bank.flashinfer is None, "expected native A3 routing")
    # This symbol is only used as a profiler watchpoint by the driver's trace_call.
    d.Magi2MLP = m.Magi2MoELayer
    init = SimpleNamespace(d=d, t=t)
    count = size = expert_count = 0
    shared = report["parameters"] = {}
    shards = report["expert_banks"] = {}
    for i, (name, param) in enumerate(net.named_parameters()):
        seed, x = moe.WEIGHT + i, param.detach()
        require(x.device == d.DEVICE and x.is_contiguous(), "wrong parameter: " + name)
        if param is bank.W_gate_up or param is bank.W_down:
            key = name.rsplit(".", 1)[1]
            span = bank.checkpoint_rows(key)
            require(span == (rank * 2048, (rank + 1) * 2048), "noncontiguous head partition")
            shards[key] = moe.init_weight(init, x, name, seed + 10000 * rank)
            shards[key].update(rows=list(span), name=name)
            expert_count += x.numel()
        else:
            if rank == 0:
                moe.init_weight(init, x, name, seed)
            tp.broadcast(d, x)
            shared[name] = dict(shape=list(x.shape), dtype=str(x.dtype), seed=seed, sha256=d.tensor_hash(x))
        count += x.numel()
        size += x.numel() * x.element_size()
    require(set(shards) == {"W_gate_up", "W_down"} and expert_count * 2 == 12 * GIB, "expert inventory")
    bias = bank.router.expert_bias
    if rank == 0:
        moe.init_weight(init, bias, "router.expert_bias", moe.WEIGHT + 500)
    tp.broadcast(d, bias)
    report.update(config=asdict(cfg), weight_bytes=size, weight_seed=moe.WEIGHT,
                  local_count=count, global_count=count + expert_count, local_expert_bytes=expert_count * 2,
                  buffers={k: d.tensor_hash(v.detach().reshape(-1)) for k, v in net.named_buffers()})
    d.sync()
    return net


def route_summary(probs, ids, rows):
    import numpy as np
    p = probs.float().contiguous().cpu().numpy()
    ix = ids.contiguous().cpu().numpy()
    require(p.shape == ix.shape == (8, rows, 8) and ix.dtype.kind == "i", "local router output")
    require(ix.min() >= 0 and ix.max() < 256 and not (np.diff(np.sort(ix, axis=-1), axis=-1) == 0).any(),
            "top8 indices")
    mass_error = float(np.abs(p.sum(axis=-1) - 5.16).max())
    require(np.isfinite(p).all() and (p > 0).all() and mass_error < 1e-4, "top8 probabilities")
    counts = [np.bincount(head.ravel(), minlength=256) for head in ix]
    active = [int(np.count_nonzero(c)) for c in counts]
    require(min(active) > 1, "degenerate routing")
    return dict(rows=rows, routes=int(ix.size), distinct_per_head=active,
                max_mass_error=mass_error, id_sha256=hashlib.sha256(ix.tobytes()).hexdigest(),
                probability_sha256=hashlib.sha256(p.tobytes()).hexdigest(),
                counts_sha256=hashlib.sha256(np.stack(counts).tobytes()).hexdigest())


@contextmanager
def observe(d, mods, moe, net, row):
    """Add expert observers only during the two untimed traced forwards.

    Keep the pinned Ulysses observer for both 3-D exchanges and the final
    gather. The two flattened expert exchanges go through the original HCCL
    primitive with the same group, buffers and split arguments.
    """
    base_trace = d.trace_call
    dist, t, backend = d.dist, d.torch, d.torch_npu
    raw_a2a = dist.all_to_all_single
    cls = mods.model.Magi2MultiHeadMoE
    block = net.layers[0].mlp
    bank = block.moe_mlp
    raw_route = cls._route
    raw_ops = {k: getattr(backend, k) for k in moe.OPS}

    def trace(local_trace, arm, call):
        n, total, local = row["valid"], row["total"], row["local_rows"]
        parts = moe.chunks(total, row["chunk_rows"])
        attention_a2a = dist.all_to_all_single
        require(attention_a2a is not raw_a2a and bank.chunk_rows == row["chunk_rows"], "missing SP observer")
        events, wires, routes, groups, gemms, branches = [], [], [], [], [], []
        hit = Counter()

        def payloads(x):
            return [d.tensor_hash(piece) for piece in x.view(total, 8, 512).split(local)]

        def exchange(out, x, **kwargs):
            if x.ndim == 3:
                events.append("qkv" if not events else "attention_output")
                return attention_a2a(out, x, **kwargs)
            require(len(wires) < 2 and x.shape == out.shape == (total * 8 * 512,) and
                    x.device == out.device == d.DEVICE and x.dtype == out.dtype == t.bfloat16, "MoE exchange")
            split = [local * 8 * 512] * 2
            require(kwargs["group"] is dist.group.WORLD and not kwargs.get("async_op") and
                    kwargs["input_split_sizes"] == kwargs["output_split_sizes"] == split, "MoE HCCL group")
            op = "dispatch" if not wires else "undispatch"
            events.append(op)
            sent = payloads(x)
            work = raw_a2a(out, x, **kwargs)
            d.sync()
            wires.append(dict(op=op, split=split, bytes=x.numel() * x.element_size(),
                              dtype=str(x.dtype), send=sent, recv=payloads(out)))
            return work

        def route(self, x):
            require(self is bank and x.shape == (parts[len(routes)], 8, 512) and
                    x.dtype == t.bfloat16 and x.device == d.DEVICE, "MoE router input")
            events.append("route")
            probabilities, indices = raw_route(self, x)
            routes.append(route_summary(probabilities, indices, len(x)))
            return probabilities, indices

        def wrap(name):
            def forward(*args, **kwargs):
                hit[name] += 1
                if name == moe.OPS[0]:
                    events.append("score_v2")
                    require(kwargs["actual_seq_qlen"] == kwargs["actual_seq_kvlen"] == [n] and
                            kwargs["num_query_heads"] == 32 and kwargs["num_key_value_heads"] == 4 and
                            kwargs["input_layout"] == "TND" and kwargs["return_softmax_lse"] and
                            kwargs["sparse_mode"] == 0, "score_v2 configuration")
                elif name == moe.OPS[1]:
                    groups.append([len(args[0]), int(kwargs["expert_num"]), int(kwargs["active_num"])])
                elif name == moe.OPS[2]:
                    x, = kwargs["x"]
                    w, = kwargs["weight"]
                    require(x.dtype == w.dtype == t.bfloat16 and x.device == w.device == d.DEVICE,
                            "MoE matmul layout")
                    gemms.append([list(x.shape), list(w.shape)])
                return raw_ops[name](*args, **kwargs)
            return forward

        def branch(name):
            def record(module, inputs, output):
                require(output.shape == (local, 6144) and output.device == d.DEVICE, "missing expert branch")
                branches.append(dict(name=name, dtype=str(output.dtype), digest=d.tensor_hash(output)))
            return record

        handles = []
        try:
            for key in ("merge_linear", "shared_down_proj", "modality_down_proj"):
                handles.append(getattr(block, key).register_forward_hook(branch(key)))
            dist.all_to_all_single = exchange
            cls._route = route
            for name in raw_ops:
                setattr(backend, name, wrap(name))
            outputs, posts = base_trace(local_trace, arm, call)
        finally:
            dist.all_to_all_single = attention_a2a
            cls._route = raw_route
            for name, fn in raw_ops.items():
                setattr(backend, name, fn)
            for hook in handles:
                hook.remove()
        require(events == ["qkv", "score_v2", "attention_output", "dispatch"] +
                ["route"] * len(parts) + ["undispatch"], "unexpected call order: " + repr(events))
        require([b["name"] for b in branches] == ["merge_linear", "shared_down_proj", "modality_down_proj"],
                "incomplete MoE branches")
        count = len(parts) * 2
        require(hit == dict(zip(moe.OPS, (1, count, count * 2, count, count), strict=True)),
                "operator counts: " + repr(hit))
        require(groups == [[k * 4, 1024, k * 32] for k in parts for _ in range(2)], "GMM batches")
        require(gemms == [[[k * 32, a], [1024, a, b]] for k in parts for _ in range(2)
                          for a, b in ((512, 4096), (2048, 512))], "grouped matmul dimensions")
        require(sum(p["routes"] for p in routes) == total * 8 * 8, "route coverage")
        row.setdefault("expert_trace", {})[arm] = dict(events=events, wires=wires, routes=routes,
                                                       groups=groups, gemms=gemms, branches=branches, ops=dict(hit))
        if arm == "B":
            require(row["expert_trace"]["A"] == row["expert_trace"]["B"], "expert intermediates changed")
        return outputs, posts

    d.trace_call = trace
    try:
        yield
    finally:
        d.trace_call = base_trace
    require(dist.all_to_all_single is raw_a2a and cls._route is raw_route and
            all(getattr(backend, k) is v for k, v in raw_ops.items()), "observers not removed")


def verify_experts(reports, args, moe):
    """Check both directions of each MoE collective across the two process logs."""
    left, right = reports
    n = args.rows[0]
    parts = moe.chunks(n + n % 2, args.chunks)
    if (n, args.chunks) == (74543, 32768):
        require(parts == [24848] * 3, "expected three balanced MoE chunks")
    require(left["config"] == right["config"] and left["config"]["moe"]["chunk_rows"] == args.chunks,
            "different block configs")
    require(left["local_expert_bytes"] == right["local_expert_bytes"] == 12 * GIB, "local expert bytes")
    for name in ("W_gate_up", "W_down"):
        a, b = [r["expert_banks"][name] for r in reports]
        require(a["rows"] == [0, 2048] and b["rows"] == [2048, 4096] and
                a["unique_first_32_words"] == b["unique_first_32_words"] == 2048 and
                a["seed"] != b["seed"] and a["sha256"] != b["sha256"], "expert shards")
    rows = [r["rows"][0] for r in reports]
    for row in rows:
        require(row["t"] == n and row["chunk_rows"] == args.chunks and
                row["expert_trace"]["A"] == row["expert_trace"]["B"], "cross-arm MoE mismatch")
        require(len({p["input_sha256"]["video"] for p in row["pairs"]}) == args.pairs and
                len({p["input_sha256"]["audio"] for p in row["pairs"]}) == args.pairs,
                "duplicate input")
        for out_idx in range(2):
            require(len({p["outputs"][out_idx]["first_hash"] for p in row["pairs"]}) == args.pairs,
                    "repeated velocity")
    for arm in "AB":
        traces = [r["expert_trace"][arm] for r in rows]
        for trace in traces:
            require([p["rows"] for p in trace["routes"]] == parts and
                    [v["op"] for v in trace["wires"]] == ["dispatch", "undispatch"], "MoE plan")
        for a, b in zip(traces[0]["routes"], traces[1]["routes"], strict=True):
            require(a["id_sha256"] != b["id_sha256"], "duplicated head routes")
        for step in (0, 1):
            for src in (0, 1):
                for dst in (0, 1):
                    require(traces[src]["wires"][step]["send"][dst] ==
                            traces[dst]["wires"][step]["recv"][src], "MoE wire digest")
    return dict(parts=parts, limit=args.chunks, default_limit=args.chunks == 250000,
                local_head_ranges=[[0, 8], [8, 16]], local_expert_bytes=12 * GIB,
                expert_shard_checks=True, expert_payloads_verified=True,
                per_rank_ops=[row["expert_trace"]["A"]["ops"] for row in rows],
                routes_per_arm_both_ranks=sum(parts) * 16 * 8,
                sp8_geometry_only=dict(local_rows=math.ceil(n / 8), padded_rows=math.ceil(n / 8) * 8,
                                       would_cross_post_threshold=math.ceil(n / 8) >= 8192, measured=False))


def aggregate(tp, u, moe, args):
    from statistics import median

    reports = [json.loads((args.out / f"rank{i}.json").read_bytes()) for i in (0, 1)]
    checked = verify_experts(reports, args, moe)

    def write(path, result):
        # The original verifier checks matching replicated parameters and
        # buffers. Partitioned expert weights were checked separately above.
        result["expert_shards"] = [r["expert_banks"] for r in reports]
        result["memory_gates"] = [r["memory_gates"] for r in reports]
        case, = result["rows"]
        case["moe"] = checked
        case["rank_sha256"] = [digest(args.out / f"rank{i}.json") for i in (0, 1)]
        case["post_bytes_saved"] = [
            [a["peak"] - b["peak"] for a, b in zip(r["A"], r["B"], strict=True)]
            for r in case["traced_post_peak"]
        ]
        if not args.smoke:
            pairs = case["per_pair_max"]
            case["paired_changes"] = {}
            for name in tp.FIELDS:
                delta = [p["B"][name] - p["A"][name] for p in pairs]
                case["paired_changes"][name] = dict(
                    B_minus_A=delta, median=median(delta), lower=sum(v < 0 for v in delta),
                    equal=sum(v == 0 for v in delta), higher=sum(v > 0 for v in delta),
                    by_order={order: median(v for v, p in zip(delta, pairs, strict=True) if p["order"] == order)
                              for order in ("AB", "BA")})
        tp.dump(path, result)

    u.aggregate(SimpleNamespace(dump=write, FIELDS=tp.FIELDS, stats=tp.stats), args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rows", type=int, choices=CASES, help="one valid length per independent job")
    p.add_argument("--chunks", "--chunk-rows", type=int, choices=(250000, 16384, 32768), default=250000)
    p.add_argument("--smoke", action="store_true", help="two timed pairs, no performance verdict")
    p.add_argument("--local-rank", "--local_rank", type=int)
    args = p.parse_args()
    args.rows = [args.rows or (16383 if args.smoke else 74543)]
    args.pairs = 2 if args.smoke else 12
    args.out = args.out.resolve()
    rank = int(os.environ["RANK"])
    require(args.local_rank in (None, rank), "local rank")
    require(Path.cwd().resolve() == ROOT and (ROOT / "base").is_dir() and (ROOT / "head").is_dir(),
            "run from the unpacked v7 lab")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    for name, pin in PINS.items():
        require(digest(ROOT / name) == pin, "changed worker " + name)
    import ulysses2_7 as u
    import moe_single7 as moe

    for name, pin in u.PINS.items():
        require(digest(ROOT / name) == pin, "changed source " + name)
    import sp1_shapes7 as sp

    require((sp.BASE, sp.HEAD) == (moe.BASE, moe.HEAD) and args.chunks in moe.LIMITS, "mismatched workers")
    tp = sp.load_tp()
    args.driver, args.driver_sha256 = sp.DRIVER, sp.DRIVER_SHA
    tp.preflight(args, rank)
    report = dict(
        rank=rank, status="setup", backend="hccl", candidate=sp.HEAD, sources={**PINS, **u.PINS},
        driver_sha256=args.driver_sha256, script_sha256=digest(Path(__file__)), planned=args.rows, rows=[],
        scope="MAGI-2 synthetic untrained MoE block 2 of 40 with I/O adapters at one Euler clock",
        protocol=dict(
            PYTORCH_NPU_ALLOC_CONF=os.environ["PYTORCH_NPU_ALLOC_CONF"],
            allocation=json.loads((args.out / "idle.json").read_bytes()),
            probe_manifest_sha256=digest(ROOT / "manifest_moe32768.json"),
            tp=1, sp=2, ulysses=2, ep=2, split="contiguous tokens padded to even length, padding counts in MoE",
            attention="Q64 KV8 D128, Q32 KV4 after SP exchange, dense score_v2 on valid tokens only",
            moe="16 heads, 8 per chip, 256 experts per head, top8, shared and modality paths",
            moe_chunk_rows=args.chunks, layer_index=2, mHC="6144 x 4, Sinkhorn 20, two post calls per rank",
            comparison="A base vs B candidate post only, results specific to this MoE limit and geometry",
            mode="torch.no_grad, BF16, MAGI2_DETERMINISTIC=0, MAGI2_MHC_FUSION=0",
            pairs=args.pairs, smoke=args.smoke, order=["AB", "BA"], warmup="ABBA after traces and A/A B/B",
            input="rank 0 host synthetic prompt, media latents and independent video/audio noise streams",
            weights="raw bit broadcast of replicas, independent per-rank seeded BF16 expert banks",
            communication="two Ulysses all-to-alls, EP dispatch/undispatch via HCCL and final all_gather",
            timing="per arm max across ranks then median, event and synchronized wall, paired changes also saved",
            memory="allocated increment above live bytes, second arm holds first output, peak reserved separately",
            tracing="untimed send/receive, routing and expert branch hashes, both local mHC post traces",
            limits="adapter imports, no real media, training, checkpoint, other blocks, VAE, service or SP8 run",
            driver_import_plan_only=8193,
        ))
    path = args.out / f"rank{rank}.json"

    def save():
        tp.dump(path, report)

    d = None
    try:
        save()
        d = tp.setup(argparse.Namespace(driver=args.driver, rows=[8193]), rank, report)
        report["status"] = "loading_modules"
        save()
        mods = u.modules(d, sp, report)
        with d.torch.no_grad(), d.attention_mode("native"):
            tp.rendezvous(d)
            memory_gate(d, moe, args, report, True)
            report["status"] = "building"
            save()
            net = build(tp, d, mods, moe, args, rank, report)
            tp.rendezvous(d)
            memory_gate(d, moe, args, report, False)
            row = dict(t=args.rows[0], chunk_rows=args.chunks)
            report["rows"].append(row)
            report["status"] = "running"
            save()
            print("Ulysses2 MoE", rank, args.rows, args.chunks, report["memory_gates"], flush=True)
            with observe(d, mods, moe, net, row):
                u.measure(tp, d, requests(sp), mods, net, args, row, save)
            require([mods.direct.confirm(mods.direct.A, sp.BASE), mods.direct.confirm(mods.direct.B, sp.HEAD)]
                    == report["git"], "worktree change")
            require(all(digest(ROOT / name) == value for name, value in report["sources"].items()) and
                    digest(Path(__file__)) == report["script_sha256"], "worker changed")
            report["status"] = "measured"
            save()
            tp.rendezvous(d)
            if rank == 0:
                aggregate(tp, u, moe, args)
            tp.rendezvous(d)
    except Exception:
        report.update(status="failed", failure=traceback.format_exc()[-5000:])
        save()
        raise
    finally:
        if d is not None and d.dist.is_initialized():
            d.dist.destroy_process_group()


if __name__ == "__main__":
    main()
