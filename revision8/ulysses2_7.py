#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 dense layer on two local A3 chips, official strict Ulysses2, TP1, SP2.

Run in the prepared v7 kit, including base/ and head/. No installation or downloads.
Use a fresh output directory. Synthetic latents, one untrained layer, one Euler clock.
No VAE, full checkpoint, prior denoising, decoding, quality test or serving process.

ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 --max-restarts=0 \
    ulysses2_7.py --rows 16382 16383 16384 57903 63536 --out proof/ulysses2

--smoke uses two timed pairs per length for functional checks only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
PINS = {
    "native_long7.py": "0a6d2479da86c76a8401e6544e85008e30512e3b42156d0a0b54bb273f0d71e0",
    "tp2_layer.py": "70f70032c3dd443f89ba757e560bbbd6bd82f390203142fb57f40c6357635990",
    "sp1_shapes7.py": "0ec39e8b84f315a94a20ee1c74c3701f701954e052217a7608d97a950f23d671",
    "direct_magi7.py": "98a6e8afdd9c964e9f164cc7f4e98ad660c58838da28c1a44f6263fac2df964e",
    "trial_v7.py": "af303ec19bfd498e8ac7c6a0da196a54c476f8237757e1fb7d0fd5453c64b300",
    "prep7.py": "61ce0a14632ef16a5e865f8bd851bcabdb8a3e4ee95fb7dac1248f9ed957cda9",
}
# 540p, 896x512, 33 output frames at 12.5 fps, 114 audio hops, 140/141/142 prompt rows.
BOUNDARY = (16382, 16383, 16384)
LONG = (57903, 63536)


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def modules(d, sp, report):
    """Load both complete modeling.py files, sharing the identical production dependencies."""
    import direct_magi7 as direct

    os.environ.update(MAGI2_DETERMINISTIC="0", MAGI2_MHC_FUSION="0")
    require(d.UPSTREAM == direct.BASE == sp.BASE and direct.HEAD == sp.HEAD, "revision mismatch")
    require(d.EXPERIMENT_PATCH == sp.PATCH and direct.WORKER == PINS["trial_v7.py"], "fixture mismatch")
    versions = [direct.confirm(direct.A, sp.BASE), direct.confirm(direct.B, sp.HEAD)]
    require(versions[1]["tree"] == direct.TREE, "candidate tree")
    changed = set(direct.git(direct.B, "diff", "--name-only", sp.BASE, sp.HEAD).splitlines())
    require(changed == {direct.SRC, direct.TEST, ".buildkite/npu/test-npu-ready.yml"}, "dependency changes")
    direct.DEVICE = d.DEVICE
    direct.prepare_imports()
    # The driver's framework adapter calls the production custom attention kernel directly.
    sys.modules["vllm_omni.diffusion.attention.layer"].Attention = d.Attention
    sys.modules["vllm_omni.diffusion.attention.backends.abstract"].AttentionMetadata = d.AttentionMetadata
    world = d.dist.group.WORLD
    rank = d.dist.get_rank()
    group = SimpleNamespace(ulysses_group=world, ulysses_world_size=2, ulysses_rank=rank,
                            device_group=world, world_size=2, rank_in_group=rank)
    single = SimpleNamespace(device_group=None, world_size=1, rank_in_group=0)
    direct.namespace("vllm.distributed", True)
    direct.namespace("vllm.distributed.parallel_state", get_tp_group=lambda: single)
    direct.namespace("vllm_omni.diffusion.distributed", True)
    direct.namespace("vllm_omni.diffusion.distributed.parallel_state", get_sp_group=lambda: group)
    base, m = direct.load_models()

    def official(name):
        mod = importlib.import_module(direct.PKG + "." + name)
        rel = name.replace(".", "/") + ".py"
        file = direct.B / Path(direct.SRC).parent / rel
        require(Path(mod.__file__).resolve() == file.resolve(), "wrong module " + rel)
        require(direct.git(direct.B, "hash-object", str(file)) == d.BLOBS[rel], "wrong blob " + rel)
        direct.record["source"][rel] = sha(file)
        return mod

    config = official("configuration")
    parallel = official("parallel")
    d.get_magi2_tp_group = parallel.get_magi2_tp_group
    d.get_magi2_ulysses_group = parallel.get_magi2_ulysses_group
    exchange = official("attention_parallel")
    npu = official("layers.npu.attention_ops")
    # No file media here. data_proxy.py needs only the verified reference FPS constant.
    direct.namespace(direct.PKG + ".references", REFERENCE_VIDEO_FPS=d.REFERENCE_VIDEO_FPS)
    data = official("data_proxy")
    require(exchange.scatter_heads_gather_seqlen is parallel.scatter_heads_gather_seqlen and
            exchange.scatter_seqlen_gather_heads is parallel.scatter_seqlen_gather_heads and
            m.gather_sequence is parallel.gather_sequence and m.distributed_attention is exchange.distributed_attention,
            "model communication path")
    require((m._A3_MHC_POST_MIN_ROWS, m._A3_MHC_POST_CHUNK_ROWS) ==
            (d._A3_MHC_POST_MIN_ROWS, d._A3_MHC_POST_CHUNK_ROWS) == (8192, 256), "post policy")
    # Bind the pinned timer and untimed trace to the exact complete classes actually used.
    d.POST = {"A": base.Magi2HyperConnection.post, "B": m.Magi2HyperConnection.post}
    require({arm: hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
             for arm, fn in d.POST.items()} == d.METHOD_SHA256, "post method mismatch")
    d.Magi2HyperConnection = m.Magi2HyperConnection
    d.Magi2MLP = m.Magi2MLP
    d._use_npu_kernels = m._use_npu_kernels
    d._fused_attention = npu._fused_attention
    d._torch_attention_with_lse = m._torch_attention_with_lse
    m._torch_attention_with_lse = direct.unsupported
    d.Magi2GenerationConfig = config.Magi2GenerationConfig
    d.Magi2References, d.Magi2Sequence = data.Magi2References, data.Magi2Sequence
    d.sinusoidal_embedding_1d = data.sinusoidal_embedding_1d
    require((d.VIDEO, d.AUDIO, d.TEXT) == (m.VIDEO, m.AUDIO, m.TEXT), "modality order")
    report.update(git=versions, direct_sources=direct.record["source"], import_adapters=direct.record["adapters"])
    return SimpleNamespace(model=m, exchange=exchange, config=config, npu=npu, direct=direct)


def build(tp, d, mods, rank, report):
    t, m = d.torch, mods.model
    cfg = m.Magi2Config(num_layers=1, multimodal_layers=(0,), moe=m.Magi2MoEConfig(layers=()))
    cfg.validate()
    layout = SimpleNamespace(sequence_parallel_size=2, tensor_parallel_size=1, ulysses_degree=2,
                             ring_degree=1, allgather_degree=1, ulysses_mode="strict",
                             ulysses_a2a_backend="auto", ulysses_overlap_chunks=0)
    require(mods.exchange.validate_parallel(layout, cfg) == 2, "invalid topology")
    with t.device(d.DEVICE):
        model = m.Magi2Transformer(cfg, parallel_config=layout)
    model.to(device=d.DEVICE).eval()
    topo = model.layout
    require(topo.ulysses.group is topo.sp.group is d.dist.group.WORLD and
            topo.ulysses.rank == topo.sp.rank == rank and topo.ulysses.world_size == topo.sp.world_size == 2 and
            topo.tp.world_size == topo.outer.world_size == 1 and not (topo.ring or topo.advanced or
            topo.copy_engine or topo.overlap), "not pure Ulysses2")
    layer = model.layers[0]
    attn = layer.attention
    require((attn.num_heads_q, attn.num_heads_kv, attn.head_dim) == (64, 8, 128), "attention dimensions")
    require((cfg.hidden_size, cfg.intermediate_size, cfg.num_streams, cfg.sinkhorn_iterations,
             cfg.text_in_channels) == (6144, 16384, 4, 20, 5120), "layer dimensions")
    for op in (attn.linear_qkv, attn.linear_g, attn.linear_proj, layer.mlp.gate_up_proj, layer.mlp.down_proj):
        require(op.tp_group.world_size == 1 and op.local_in_features == op.in_features and
                op.local_out_features == op.out_features and op.num_experts == 3, "TP sharding enabled")
    # Same parameter order, global shapes and per-tensor seeds as the full source tensors of TP2.
    count = size = 0
    weights = report["parameters"] = {}
    for i, (name, p) in enumerate(model.named_parameters()):
        require(p.device == d.DEVICE and p.is_contiguous(), "parameter placement")
        if rank == 0:
            d.NPU.manual_seed(d.WEIGHT_SEED + i)
            if p.ndim == 2:
                p.normal_(0, 0.6 / math.sqrt(p.shape[-1]))
            elif name.endswith("norm.weight"):
                p.fill_(1)
            else:
                p.normal_(0, 0.02)
        tp.broadcast(d, p.detach())
        weights[name] = dict(shape=list(p.shape), dtype=str(p.dtype), mode="replicated",
                             seed=d.WEIGHT_SEED + i, full=d.tensor_hash(p.detach()))
        count += p.numel()
        size += p.numel() * p.element_size()
    require((count, size) == (1381872496, 3036073408), "unexpected parameter inventory")
    report.update(global_count=count, local_count=count, weight_bytes=size, weight_seed=d.WEIGHT_SEED,
                  buffers={k: d.tensor_hash(v.detach().reshape(-1)) for k, v in model.named_buffers()})
    d.sync()
    return model


def samples(tp, d, sp, mods, row):
    n, t = row["t"], d.torch
    rank = d.dist.get_rank()
    text_rows = n - 9 * 32 * 56 - 114 if n in BOUNDARY else 128
    if n in BOUNDARY:
        sp.CASES[n] = (2.64, 12.5, (9, 32, 56), 114, 33, 33)
    sp.TEXT_ROWS = text_rows
    cfg, grid, ref_shapes, request = sp.geometry(d, n)
    require(mods.config.resolve_base_fps(cfg.fps) == cfg.fps and
            mods.config.resolve_base_size(resolution="540p", aspect_ratio="16:9") == ("16:9", 896, 512),
            "unsupported output shape")
    a = request["audio_hops"]
    require(1 <= text_rows <= 16384, "prompt rows")

    def shared(shape, seed, stream, dtype):
        if rank == 0:
            key = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
            rng = t.Generator("cpu").manual_seed(int.from_bytes(key[:8], "little") & ((1 << 63) - 1))
            x = t.randn(shape, generator=rng, device="cpu", dtype=t.float32).to(device=d.DEVICE, dtype=dtype)
        else:
            x = t.empty(shape, device=d.DEVICE, dtype=dtype)
        return tp.broadcast(d, x)

    seed = d.WEIGHT_SEED + 1
    text = shared((text_rows, 5120), seed, "prompt", t.bfloat16)
    refs = d.Magi2References()
    if ref_shapes:
        refs.images.append(shared(ref_shapes[0], seed, "image", t.float32))
        refs.videos.append(shared(ref_shapes[1], seed, "video", t.float32))
    fields = dict(grid=grid, audio_len=a, text=text, refs=refs, device=d.DEVICE)
    reference = d.Magi2Sequence(cfg, **fields, world_size=1)
    request["rope_clip_seconds"] = sp.check_packing(d, reference, refs, n)
    seq = d.Magi2Sequence(cfg, **fields, world_size=2)
    pad, total = n % 2, n + n % 2
    local = total // 2
    start, stop = rank * local, (rank + 1) * local
    require(seq.valid == n and seq.total == total and seq.text.shape == (text_rows + pad, 5120), "SP padding")
    require(seq.image_spans == reference.image_spans and seq.ref_video_spans == reference.ref_video_spans,
            "reference ordering")
    for key in ("coords", "modality", "static_x", "text"):
        plain, packed = getattr(reference, key), getattr(seq, key)
        require(len(packed) == len(plain) + pad and t.equal(plain, packed[:len(plain)]), "packing mismatch " + key)
    if pad:
        require(seq.modality[-1].item() == d.TEXT and not bool(seq.text[-1].any()) and
                not bool(seq.static_x[-1].any()) and seq.coords[-1].tolist() == [0] * 4 + [1] * 6,
                "bad padding row")
    del reference
    times, audio_t, clocks = sp.schedule(t, cfg, grid[0])
    raw = t.zeros(total, dtype=t.float32, device=d.DEVICE)
    raw[:seq.video_rows] = clocks["video"]
    raw[seq.video_rows:seq.video_rows + a] = audio_t
    features = d.sinusoidal_embedding_1d(cfg.time_channel_dim, raw)
    features[n:] = 0
    observed = seq.modality.cpu()
    sizes = t.bincount(observed[start:stop], minlength=3).tolist()
    first = int((observed[:start] == d.TEXT).sum())
    extra = n - seq.video_rows - a - text_rows
    row.update(case="native", kind="dit", width=6144, layers=1, attention="score_v2",
               latent_grid=list(grid), audio_hops=a, text_rows=text_rows, ref_rows=extra, reference_seed=seed,
               request=request, schedule=clocks, valid=n, total=total, padding=pad, local_rows=local,
               local_valid=min(stop, n) - start, span=[start, stop], text_range=[first, first + sizes[d.TEXT]],
               local_sizes=sizes, sequence_sizes=[seq.video_rows + extra, a, text_rows + pad],
               expected_chunked=local >= d._A3_MHC_POST_MIN_ROWS,
               image_spans=seq.image_spans, video_spans=seq.ref_video_spans,
               fixed_inputs=dict(text=d.tensor_hash(text), padded_text=d.tensor_hash(seq.text),
                                 coords=d.tensor_hash(seq.coords), modality=d.tensor_hash(seq.modality),
                                 times=d.tensor_hash(times), refs=[d.tensor_hash(x) for x in refs.images + refs.videos],
                                 expected_time_features=d.tensor_hash(features)))

    def sample(model, noise_seed):
        video = shared((1, 48, *grid), noise_seed, "base_video", t.float32)[0]
        audio = shared((1, a, 64), noise_seed, "base_audio", t.float32)[0]
        ids = dict(video=d.tensor_hash(video), audio=d.tensor_hash(audio))
        return (lambda: seq.forward(model, video, times, audio, audio_t)), ids

    return sample


def traced(tp, d, mods, model, row, arm, call):
    """Observe real HCCL payloads, actual score lengths and both local posts outside timing."""
    dist, t = d.dist, d.torch
    n, total, local = row["valid"], row["total"], row["local_rows"]
    world = dist.group.WORLD
    events = []
    original_a2a, original_gather, original_reduce = dist.all_to_all_single, dist.all_gather, dist.all_reduce
    original_score = mods.npu._fused_attention
    local_trace = dict(t=local, width=row["width"], kind=row["kind"], attention=row["attention"])

    def at_model(module, inputs, kwargs):
        x, text, coords, modality, features, valid = inputs
        ctx, rope, first, last = kwargs["packed_metadata"]
        require(n == valid == ctx.valid and list(ctx.sizes) == row["local_sizes"], "model rows")
        require(ctx.split_sizes == [local, local] and [first, last] == row["text_range"], "model shard")
        start, stop = row["span"]
        require(t.equal(ctx.modality, modality[start:stop]) and rope.shape[0] == local, "local modality or RoPE")
        require(tuple(ctx.video_grid) == tuple(row["latent_grid"]) and
                kwargs["video_rows"] == math.prod(ctx.video_grid), "video geometry")
        require(ctx.image_spans == row["image_spans"] and ctx.ref_video_spans == row["video_spans"], "references")
        require(x.shape == (total, 64) and text.shape == (row["text_rows"] + row["padding"], 5120) and
                coords.shape == (total, 10) and modality.shape == (total,) and features.shape == (total, 64),
                "model input shape")
        require(all(z.device == d.DEVICE for z in (x, text, coords, modality, features)), "input placement")
        times = d.tensor_hash(features)
        require(times == row["fixed_inputs"]["expected_time_features"], "Euler times")
        events.append(dict(op="model", times=times, packed_x=d.tensor_hash(x),
                           local_x=d.tensor_hash(x[start:stop]), local_rope=d.tensor_hash(rope)))

    def hashes(x):
        return [d.tensor_hash(part) for part in x.split(local, dim=0)]

    def all_to_all(out, x, **kw):
        role, heads = {1: ("qkv", 40), 3: ("output", 32)}[len(events)]
        require(kw["group"] is world and kw["input_split_sizes"] == kw["output_split_sizes"] ==
                [local, local] and not kw.get("async_op"), "A2A topology")
        require(x.shape == out.shape == (total, heads, 128) and x.dtype == out.dtype == t.bfloat16 and
                x.device == out.device == d.DEVICE, "A2A payload")
        if role == "output" and row["padding"]:
            require(not bool(x[n:].any()), "attention did not zero its padding")
        sent = hashes(x)
        work = original_a2a(out, x, **kw)
        d.sync()
        events.append(dict(op=role, shape=list(x.shape), dtype=str(x.dtype), splits=[local, local],
                           buffer_bytes=x.numel() * x.element_size(), send=sent, recv=hashes(out)))
        return work

    def score(q, k, v, actual_q, actual_kv, **kw):
        require(actual_q == actual_kv == [n] and kw.get("return_lse") is True, "score padding or LSE")
        require(q.shape == (n, 32, 128) and k.shape == v.shape == (n, 4, 128), "wrong attention heads")
        require(all(x.device == d.DEVICE and x.dtype == t.bfloat16 for x in (q, k, v)), "score dtype")
        events.append(dict(op="score_v2", q=list(q.shape), k=list(k.shape), v=list(v.shape), valid=n))
        return original_score(q, k, v, actual_q, actual_kv, **kw)

    def gather(chunks, x, **kw):
        require(kw["group"] is world and len(chunks) == 2 and not kw.get("async_op"), "gather topology")
        require(all(z.shape == (local, 64) and z.device == d.DEVICE and z.dtype == t.float32
                    for z in [x, *chunks]), "gather payload")
        sent = d.tensor_hash(x)
        work = original_gather(chunks, x, **kw)
        d.sync()
        if row["padding"]:
            require(not bool(chunks[1][-1].any()), "nonzero velocity in padding")
        events.append(dict(op="gather", shape=list(x.shape), dtype=str(x.dtype), send=sent,
                           recv=[d.tensor_hash(y) for y in chunks]))
        return work

    def reject(*args, **kwargs):
        raise RuntimeError("unexpected all-reduce inside Ulysses TP1 forward")

    handle = model.register_forward_pre_hook(at_model, with_kwargs=True)
    try:
        dist.all_to_all_single, dist.all_gather, dist.all_reduce = all_to_all, gather, reject
        mods.npu._fused_attention = score
        outputs, posts = d.trace_call(local_trace, arm, call)
    finally:
        mods.npu._fused_attention = original_score
        dist.all_to_all_single, dist.all_gather, dist.all_reduce = original_a2a, original_gather, original_reduce
        handle.remove()
    require([v["op"] for v in events] == ["model", "qkv", "score_v2", "output", "gather"], "SP trace")
    require(len(posts) == 2 and local_trace["observed_calls"][arm]["score_v2"] == 1, "native path")
    tile = d._A3_MHC_POST_CHUNK_ROWS if arm == "B" and row["expected_chunked"] else local
    expected = [min(local - start, tile) for start in range(0, local, tile)]
    require(all(post["chunks"] == expected for post in posts), "local dispatch")
    for key in ("post_peaks", "observed_calls"):
        row.setdefault(key, {})[arm] = local_trace[key][arm]
    row.setdefault("sp_trace", {})[arm] = events
    tp.cross_rank_outputs(d, outputs)
    return outputs, posts


def controls(tp, d, mods, model, row, call):
    left, a = traced(tp, d, mods, model, row, "A", call)
    right, b = traced(tp, d, mods, model, row, "B", call)
    matched = d.compare(left, right, row, True)
    del left, right
    row["trace"] = dict(A=a, B=b, outputs=matched, seed=d.TRACE_SEED)
    require(d.valid(matched), "trace A/B")
    require(row["sp_trace"]["A"] == row["sp_trace"]["B"], "HCCL or packed inputs changed")
    for x, y in zip(a, b, strict=True):
        require(all(x[k] == y[k] for k in ("write_gates_sha256", "mixer_sha256",
                                           "residual_sha256", "branch_sha256")), "local intermediate mismatch")
    for arm in "AB":
        left, right = d.launch(arm, call, False), d.launch(arm, call, False)
        same = d.compare(left, right, row, True)
        del left, right
        row["repeat_" + arm] = same
        require(d.valid(same) and all(x["first_hash"] == y["first_hash"]
                                      for x, y in zip(same, matched, strict=True)), "repeat mismatch")
    row["same_intermediates"] = True
    for arm in "ABBA":
        d.launch(arm, call, False)


def measure(tp, d, sp, mods, model, args, row, save):
    row["phase"] = "prepare"
    save()
    d.NPU.empty_cache()
    row["free_before_inputs"] = int(d.NPU.mem_get_info()[0])
    require(row["free_before_inputs"] >= 28 << 30, "insufficient memory")
    sample = samples(tp, d, sp, mods, row)
    call, row["control_inputs"] = sample(model, d.TRACE_SEED)
    row["phase"] = "controls"
    save()
    controls(tp, d, mods, model, row, call)
    del call
    row.update(phase="measuring", pairs=[])
    save()
    for i in range(args.pairs):
        seed = d.PAIR_SEED + i
        call, ids = sample(model, seed)
        pair = dict(seed=seed, input_sha256=ids, order="AB" if i % 2 == 0 else "BA")
        results = {}
        for arm in pair["order"]:
            tp.rendezvous(d)
            results[arm], pair[arm] = d.launch(arm, call, True)
        pair["outputs"] = d.compare(results["A"], results["B"], row, True)
        pair["equal"] = d.valid(pair["outputs"])
        row["pairs"].append(pair)
        require(pair["equal"], "A/B velocity mismatch")
        for arm in "AB":
            tp.cross_rank_outputs(d, results[arm])
        pair["cross_rank_exact"] = True
        if i == 0 and d.dist.get_rank() == 0:
            tp.raw_files(args.out, row, results, pair)
        del results, call
        save()
    row["phase"] = "complete"
    save()


def validate_wires(left, right):
    """Match each send and receive by source and destination, including the self copy."""
    for arm in "AB":
        traces = [r["sp_trace"][arm] for r in (left, right)]
        require(traces[0][0]["packed_x"] == traces[1][0]["packed_x"], "different global inputs")
        require(traces[0][0]["local_x"] != traces[1][0]["local_x"], "duplicated local inputs")
        require(traces[0][2] == traces[1][2], "different attention plans")
        for source in (0, 1):
            for dest in (0, 1):
                for index in (1, 3):
                    require(traces[source][index]["send"][dest] == traces[dest][index]["recv"][source],
                            "HCCL all-to-all data mismatch")
                require(traces[source][4]["send"] == traces[dest][4]["recv"][source], "HCCL gather mismatch")
        for step in (0, 1):
            require(left["trace"][arm][step]["residual_sha256"] != right["trace"][arm][step]["residual_sha256"],
                    "unexpected identical local post outputs")


def aggregate(tp, args):
    ranks = [json.loads((args.out / f"rank{i}.json").read_bytes()) for i in (0, 1)]
    require([r["rank"] for r in ranks] == [0, 1] and all(r["status"] == "measured" for r in ranks), "ranks")
    keys = ("backend", "protocol", "planned", "scope", "git", "candidate", "base", "patch", "base_blob",
            "blobs", "driver_sha256", "script_sha256", "sources", "direct_sources", "post_sha256",
            "global_count", "local_count", "weight_bytes", "weight_seed", "min_rows", "tile",
            "chip", "torch", "torch_npu", "cann")
    for key in (*keys, "parameters", "buffers"):
        require(ranks[0][key] == ranks[1][key], "rank disagreement for " + key)
    result = {key: ranks[0][key] for key in keys}
    result.update(identical_replicated_weights=True, rows=[], smoke=args.smoke)
    for n, x, y in zip(args.rows, ranks[0]["rows"], ranks[1]["rows"], strict=True):
        require(x["t"] == y["t"] == n and x["phase"] == y["phase"] == "complete", "incomplete")
        for key in ("fixed_inputs", "control_inputs", "observed_calls", "repeat_A", "repeat_B", "request",
                    "schedule", "valid", "total", "padding", "sequence_sizes", "local_rows",
                    "expected_chunked", "image_spans", "video_spans"):
            require(x[key] == y[key], f"rank disagreement at {n} for {key}")
        require(x["trace"]["outputs"] == y["trace"]["outputs"], "different gathered outputs")
        total, local = x["total"], x["local_rows"]
        require(x["span"] == [0, local] and y["span"] == [local, total] and
                x["local_valid"] + y["local_valid"] == n and total == 2 * local == n + n % 2, "coverage")
        require([sum(v) for v in zip(x["local_sizes"], y["local_sizes"], strict=True)] == x["sequence_sizes"],
                "coverage of modalities")
        validate_wires(x, y)
        require(len(x["pairs"]) == len(y["pairs"]) == args.pairs and len(x["first_pair_npy"]) == 4,
                "wrong repetitions or artifacts")
        slow = []
        for i, (p, q) in enumerate(zip(x["pairs"], y["pairs"], strict=True)):
            for key in ("order", "seed", "input_sha256", "outputs", "equal", "cross_rank_exact"):
                require(p[key] == q[key], "rank pair mismatch: " + key)
            require(p["equal"] and p["cross_rank_exact"] and p["order"] == ("AB" if i % 2 == 0 else "BA"),
                    "invalid measured pair")
            maxes = {arm: {k: max(p[arm][k], q[arm][k]) for k in tp.FIELDS} for arm in "AB"}
            slow.append(dict(seed=p["seed"], order=p["order"], **maxes))
        require(len({p["seed"] for p in slow}) == args.pairs, "duplicate seeds")
        summary = tp.stats(slow)
        case = dict(t=n, total=total, padding=total - n, local_rows=local, valid=n,
                    local_valid=[r["local_valid"] for r in (x, y)], local_sizes=[r["local_sizes"] for r in (x, y)],
                    expected_chunked=x["expected_chunked"], request=x["request"], schedule=x["schedule"],
                    post_chunk_lengths={arm: x["trace"][arm][0]["chunks"] for arm in "AB"},
                    hccl_payloads_verified=True, paired_exact=args.pairs, per_pair_max=slow,
                    slowest_rank_or_largest_peak=summary, per_rank=[tp.stats(r["pairs"]) for r in (x, y)],
                    traced_post_peak=[r["post_peaks"] for r in (x, y)], first_pair_npy=x["first_pair_npy"])
        if not args.smoke:
            case["timing_medians_nonregressing"] = all(summary[k]["B_not_higher"] for k in ("ms", "wall_ms"))
            case["allocated_increment_lower"] = summary["peak"]["change_pct"] < 0
        result["rows"].append(case)
        print("Verified", n, "local", local, "chunks", len(case["post_chunk_lengths"]["B"]),
              "peak/event/wall change (%)", [round(summary[k]["change_pct"], 4)
                                              for k in ("peak", "ms", "wall_ms")], flush=True)
    result["status"] = "smoke_verified" if args.smoke else "measured_and_verified"
    if not args.smoke:
        result["all_cases_timing_nonregressing"] = all(r["timing_medians_nonregressing"] for r in result["rows"])
        result["all_cases_peak_lower"] = all(r["allocated_increment_lower"] for r in result["rows"])
    tp.dump(args.out / "result.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rows", nargs="+", type=int, choices=BOUNDARY + LONG)
    p.add_argument("--smoke", action="store_true", help="two paired measurements, no performance verdict")
    p.add_argument("--local-rank", "--local_rank", type=int)
    args = p.parse_args()
    args.rows = args.rows or ([16383] if args.smoke else list(LONG))
    args.out = args.out.resolve()
    args.pairs = 2 if args.smoke else 12
    rank = int(os.environ["RANK"])
    require(args.local_rank in (None, rank) and len(args.rows) == len(set(args.rows)), "rank or duplicate case")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    for name, pin in PINS.items():
        require(sha(ROOT / name) == pin, "unreviewed fixture " + name)
    require((ROOT / "base").is_dir() and (ROOT / "head").is_dir(), "use the prepared v7 kit")
    import sp1_shapes7 as sp

    tp = sp.load_tp()
    args.driver, args.driver_sha256 = sp.DRIVER, sp.DRIVER_SHA
    tp.preflight(args, rank)
    report = dict(
        rank=rank, status="setup", backend="hccl", candidate=sp.HEAD, sources=PINS,
        driver_sha256=args.driver_sha256, script_sha256=sha(Path(__file__)), planned=args.rows, rows=[],
        scope="MAGI-2 untrained full-width dense layer and both adapters at one synthetic Euler clock",
        protocol=dict(
            tp=1, sp=2, ulysses=2, split="contiguous rows with text padding to the next even total",
            attention="Q64 KV8 D128, Q32 KV4 after exchange, dense score_v2 over valid rows",
            ffn=16384, mHC="4 streams, width 6144, 20 Sinkhorn iterations, two post calls",
            mode="torch.no_grad, eager BF16, MAGI2_DETERMINISTIC=0, MAGI2_MHC_FUSION=0",
            pairs=args.pairs, smoke=args.smoke, order=["AB", "BA"], warmup="ABBA after trace and A/A B/B",
            input="rank 0 host synthetic prompt, media latents and independent video/audio noise streams",
            weights="rank 0 per-tensor seeds, raw bit broadcast, unsharded copies on both ranks",
            communication="official parallel.py all_to_all_single twice and final all_gather",
            timing="per arm max over ranks, then median, synchronized wall and device event",
            memory="per rank incremental allocated peak including output, second arm retains first",
            tracing="SHA256 of both send and receive halves, outputs and both local posts in untimed pass",
            limits="framework import adapters, no checkpoint, prior Euler steps, service, VAE or quality evaluation",
            driver_import_plan_only=8193,
        ))
    path = args.out / f"rank{rank}.json"

    def save():
        tp.dump(path, report)

    d = None
    try:
        save()
        # The pinned native timer validates its own CLI plan on import. Only the
        # timer and adapter use that module. The official model receives actual SP groups.
        d = tp.setup(argparse.Namespace(driver=args.driver, rows=[8193]), rank, report)
        report["status"] = "loading_official_modules"
        save()
        mods = modules(d, sp, report)
        report["status"] = "building"
        save()
        with d.torch.no_grad(), d.attention_mode("native"):
            tp.rendezvous(d)
            model = build(tp, d, mods, rank, report)
            report["status"] = "running"
            save()
            tp.rendezvous(d)
            for n in args.rows:
                row = dict(t=n)
                report["rows"].append(row)
                print("Starting Ulysses2", rank, n, flush=True)
                measure(tp, d, sp, mods, model, args, row, save)
                print("Measured Ulysses2", rank, n, flush=True)
            require([mods.direct.confirm(mods.direct.A, sp.BASE), mods.direct.confirm(mods.direct.B, sp.HEAD)]
                    == report["git"], "worktrees changed during study")
            report["status"] = "measured"
            save()
            tp.rendezvous(d)
            if rank == 0:
                aggregate(tp, args)
            tp.rendezvous(d)
    except Exception:
        report.update(status="failed", failure=traceback.format_exc()[-4000:])
        save()
        raise
    finally:
        if d is not None and d.dist.is_initialized():
            d.dist.destroy_process_group()


if __name__ == "__main__":
    main()
