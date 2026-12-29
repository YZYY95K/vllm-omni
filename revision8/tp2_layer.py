#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""MAGI-2, one untrained dense layer, two local 910C chips, real HCCL TP2, SP1.

Run on the reserved idle package only. No checkpoint, decoder, service or model download.
The pinned driver supplies both post methods, original model/TP math and the timer.
This adapter supplies rank discovery, replicated synthetic inputs and full weights.
Use a new output path on the filesystem shared by the two local ranks.

ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 tp2_layer.py \
  --driver "$DRIVER" --driver-sha256 "$REVIEWED_SHA256" \
  --rows 11738 28420 32068 --out proof/tp2
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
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


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def preflight(args, rank):
    require(int(os.environ["WORLD_SIZE"]) == int(os.environ["LOCAL_WORLD_SIZE"]) == 2, "one host, TP2")
    require(rank in (0, 1) and rank == int(os.environ["LOCAL_RANK"]), "rank mismatch")
    assigned = os.environ.get("ASCEND_VISIBLE_DEVICES", "")
    require(re.fullmatch(r"[0-9]+,[0-9]+", assigned), "expected two assigned physical IDs")
    physical = tuple(map(int, assigned.split(",")))
    require(len(set(physical)) == 2, "duplicate physical ID")
    allocator = os.environ.get("PYTORCH_NPU_ALLOC_CONF")
    require(allocator == "expandable_segments:True", "unexpected allocator environment")
    require(os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == "0,1", "require logical chips 0 and 1")
    require(sha(args.driver.read_bytes()) == args.driver_sha256, "unreviewed driver")
    job = os.environ["TORCHELASTIC_RUN_ID"]
    require(job not in ("", "none"), "use torchrun --standalone")
    # Do not initialize torch on either rank while the idle check is in progress.
    ready = args.out / "idle.json"
    identity = sha(repr((job, args.driver_sha256, args.rows, physical, allocator, getattr(args, "chunks", None), sha(Path(__file__).read_bytes()))).encode())
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
        smi = subprocess.check_output(["npu-smi", "info"], text=True, timeout=30)
        mapping = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=30)
        # npu-smi info -m columns: package, chip, logical ID, physical ID, name.
        rows = re.findall(r"(?m)^[ \t]*(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]+Ascend910\b", mapping)
        chips = sorted((tuple(map(int, v)) for v in rows if int(v[3]) in physical), key=lambda v: v[2])
        require(len(chips) == 2 and [v[2] for v in chips] == [0, 1] and
                {v[1] for v in chips} == {0, 1} and {v[3] for v in chips} == set(physical),
                "allocated logical/physical chip map mismatch")
        package = chips[0][0]
        require(chips[1][0] == package, "expected both chips of one package")
        health = re.findall(rf"\|\s*{package}\s+Ascend910\s*\|\s*([^|\s]+)\s*\|", smi)
        require(health == ["OK", "OK"], "package health missing or degraded")
        require(re.search(rf"No running processes found in NPU\s+{package}\b", smi), "package busy or unreadable")
        dump(ready, dict(identity=identity, checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                         package=package, physical=[v[3] for v in chips], assigned=assigned, chip_map=chips,
                         health="OK", idle=True, PYTORCH_NPU_ALLOC_CONF=allocator,
                         smi_sha256=sha(smi.encode()), mapping_sha256=sha(mapping.encode())))
    else:
        limit = time.monotonic() + 90
        while not ready.is_file():
            require(time.monotonic() < limit, "rank zero did not confirm an idle package")
            time.sleep(0.2)
        require(json.loads(ready.read_bytes())["identity"] == identity, "stale or mismatched output")


def setup(args, rank, report):
    os.environ.update(MAGI2_NATIVE_T=str(args.rows[0]), MAGI2_DETERMINISTIC="0", MAGI2_MHC_FUSION="0")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("_pinned_tp2_driver", args.driver.resolve())
    d = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = d
    spec.loader.exec_module(d)
    import torch_npu

    t, dist = d.torch, d.dist
    d.torch_npu = torch_npu
    n = d.NPU = t.npu
    t.set_num_threads(2)
    require(n.is_available() and n.device_count() == 2, "expected the two granted chips")
    n.set_device(rank)
    d.DEVICE = t.device("npu", rank)
    require(n.current_device() == rank and n.get_device_name(rank) == "Ascend910_9362", "wrong chip")
    require(not d.is_a5(d.DEVICE) and hasattr(torch_npu, "npu_fused_infer_attention_score_v2"), "need A3 v2")
    require(not t.is_autocast_enabled("npu") and not t.are_deterministic_algorithms_enabled(), "wrong mode")
    free, total = n.mem_get_info()
    require(free >= 32 << 30, "insufficient free memory")
    hashes = {arm: sha(inspect.getsource(method).encode()) for arm, method in d.POST.items()}
    require(hashes == d.METHOD_SHA256, "post method digest")
    require(d.POST["B"] is d.Magi2HyperConnection.post, "unexpected production method")
    report.update(chip=n.get_device_name(rank), free=int(free), total=int(total), device=str(d.DEVICE),
                  torch=str(t.__version__), torch_npu=str(torch_npu.__version__), python=sys.version,
                  cann=str(getattr(t.version, "cann", None)), base=d.UPSTREAM, patch=d.EXPERIMENT_PATCH,
                  base_blob=d.UPSTREAM_MODEL_BLOB, blobs=d.BLOBS, post_sha256=hashes,
                  min_rows=d._A3_MHC_POST_MIN_ROWS, tile=d._A3_MHC_POST_CHUNK_ROWS)
    dist.init_process_group("hccl", init_method="env://", timeout=datetime.timedelta(minutes=5))
    require(dist.get_backend() == "hccl" and dist.get_rank() == rank and dist.get_world_size() == 2, "HCCL")
    tp = d.Magi2ParallelGroup(dist.group.WORLD, 2, rank, replicated_sequence=True)
    d.get_magi2_tp_group = lambda: tp
    d.get_magi2_ulysses_group = lambda: d.Magi2ParallelGroup(None, 1, 0)
    return d


def rendezvous(d):
    # This extra synchronization is outside the unmodified per-arm timer.
    token = d.torch.ones(1, dtype=d.torch.int32, device=d.DEVICE)
    d.dist.all_reduce(token, group=d.dist.group.WORLD)
    d.sync()
    require(token.item() == 2, "missing rank")


def broadcast(d, x):
    # Use integer payloads to preserve every floating-point bit.
    require(x.is_contiguous() and (x.numel() * x.element_size()) % 4 == 0, "unaligned broadcast")
    for part in x.view(-1).view(d.torch.int32).split(8 << 20):
        d.dist.broadcast(part, src=0, group=d.dist.group.WORLD)
    return x


def model_and_weights(d, rank, report):
    cfg = d.Magi2Config(num_layers=1, multimodal_layers=(0,), moe=d.Magi2MoEConfig(layers=()))
    layout = SimpleNamespace(sequence_parallel_size=1, tensor_parallel_size=2, ulysses_degree=1,
                             ring_degree=1, allgather_degree=1, ulysses_mode="standard", ulysses_overlap_chunks=0)
    t = d.torch
    with t.device(d.DEVICE):
        model = d.Magi2Transformer(cfg, parallel_config=layout)
    model.to(device=d.DEVICE).eval()
    require(model.layout.tp.group is d.dist.group.WORLD and model.layout.sp.world_size == 1, "wrong groups")
    a = model.layers[0].attention
    require((a.num_heads_q, a.num_heads_kv, a.head_dim) == (32, 4, 128), "wrong local attention")
    modes = {
        "attention.linear_qkv": ("column", (8192, 1024, 1024)),
        "attention.linear_g": ("column", (64,)),
        "attention.linear_proj": ("row", ()),
        "mlp.gate_up_proj": ("column", (16384, 16384)),
        "mlp.down_proj": ("row", ()),
    }
    sharded = {"block.layers.0." + k + ".weight": v for k, v in modes.items()}
    mods = dict(model.named_modules())
    report.update(parameters={}, weight_seed=d.WEIGHT_SEED, global_count=0, local_count=0,
                  weight_source="seeded per full tensor on rank 0, broadcast bitwise before checkpoint transform")
    found = set()
    for i, (name, p) in enumerate(model.named_parameters()):
        mode, segments = sharded.get(name, ("replicated", ()))
        shape = tuple(p.shape)
        require(p.device == d.DEVICE, "misplaced parameter")
        if mode != "replicated":
            found.add(name)
            m = mods[name.rsplit(".", 1)[0]]
            require(m.tp_group.group is d.dist.group.WORLD and m.tp_group.rank == rank, "wrong weight group")
            require(m.parallel_mode == mode and m.num_experts == 3, "wrong projection")
            shape = (m.num_experts * m.out_features, m.in_features)
        full = t.empty(shape, device=d.DEVICE, dtype=p.dtype)
        if rank == 0:
            d.NPU.manual_seed(d.WEIGHT_SEED + i)
            if p.ndim == 2:
                full.normal_(0, 0.6 / math.sqrt(shape[-1]))
            elif name.endswith("norm.weight"):
                full.fill_(1)
            else:
                full.normal_(0, 0.02)
        broadcast(d, full)
        if mode == "replicated":
            p.copy_(full)
        else:
            # The real checkpoint transform is checked against independent segment slices.
            transform = getattr(p, "checkpoint_weight_transform", m.shard_checkpoint_weight)
            require(transform == m.shard_checkpoint_weight, "unexpected loader")
            p.copy_(transform(full))
            global_view = full.view(3, m.out_features, m.in_features)
            local_view = p.view(3, m.local_out_features, m.local_in_features)
            if mode == "column":
                require(sum(segments) == m.out_features, "wrong global projection")
                for all_ranks, own in zip(global_view.split(segments, 1),
                                          local_view.split([s // 2 for s in segments], 1), strict=True):
                    require(t.equal(own.contiguous(), all_ranks.chunk(2, 1)[rank].contiguous()), name)
                del own, all_ranks
            else:
                require(t.equal(local_view, global_view.chunk(2, 2)[rank].contiguous()), name)
            del global_view, local_view
        report["parameters"][name] = dict(mode=mode, segments=segments, dtype=str(p.dtype), seed=d.WEIGHT_SEED + i,
                                          shape=list(shape), local_shape=list(p.shape), full=d.tensor_hash(full),
                                          local=d.tensor_hash(p))
        report["global_count"] += full.numel()
        report["local_count"] += p.numel()
        del full
    require(found == sharded.keys() and report["global_count"] == 1381872496, "missing weights")
    d.sync()
    return model


def sample_factory(d, model, rows, row):
    t = d.torch
    grid, audio_rows, text_rows = d.GRIDS[rows]
    extra = 3648 if rows == 32068 else 0
    require(math.prod(grid) + audio_rows + text_rows + extra == rows, "grid")
    require(rows >= d._A3_MHC_POST_MIN_ROWS and rows >= d._A3_MHC_POST_CHUNK_ROWS, "not a long case")

    def rand(*shape):
        x = t.empty(*shape, dtype=t.float32, device=d.DEVICE)
        if d.dist.get_rank() == 0:
            x.normal_()
        return broadcast(d, x)

    d.NPU.manual_seed(d.WEIGHT_SEED + 1)
    text = rand(text_rows, model.config.text_in_channels)
    refs = d.Magi2References()
    if extra:
        refs.images.append(rand(48, 1, 16, 32))
        refs.videos.append(rand(48, 14, 8, 28))
    seq = d.Magi2Sequence(d.Magi2GenerationConfig(), grid=grid, audio_len=audio_rows,
                          text=text, refs=refs, device=d.DEVICE, world_size=1)
    require(seq.total == seq.valid == rows, "packing")
    if extra:
        require(seq.image_spans[0]["start"] == 28420 and seq.ref_video_spans[0]["start"] == 28932, "references")
    times = t.tensor([0.0] + [0.625] * (grid[0] - 1), device=d.DEVICE, dtype=t.float32)
    row.update(case="native", kind="dit", t=rows, width=6144, layers=1, attention="score_v2",
               latent_grid=list(grid), audio_hops=audio_rows, text_rows=text_rows, ref_rows=extra,
               sequence_sizes=[math.prod(grid) + extra, audio_rows, text_rows],
               local_q=32, local_kv=4, head_dim=128, local_ffn=8192, sinkhorn_iterations=20,
               image_spans=seq.image_spans, video_spans=seq.ref_video_spans,
               fixed_inputs=dict(text=d.tensor_hash(seq.text), coords=d.tensor_hash(seq.coords),
                                 modality=d.tensor_hash(seq.modality), times=d.tensor_hash(times),
                                 refs=[d.tensor_hash(x) for x in refs.images + refs.videos]),
               reference_seed=d.WEIGHT_SEED + 1, video_time_after_first=0.625, audio_time=0.375)

    def sample(seed):
        d.NPU.manual_seed(seed)
        video = rand(48, *grid)
        audio = rand(audio_rows, 64)
        ids = dict(video=d.tensor_hash(video), audio=d.tensor_hash(audio))
        return (lambda: seq.forward(model, video, times, audio, 0.375)), ids

    return sample


def cross_rank_outputs(d, outputs):
    # Compare all raw local FP32 words against rank 0, outside of timing.
    t = d.torch
    for y in outputs:
        require(y.dtype == t.float32 and y.device == d.DEVICE, "unexpected velocity")
        words = y.contiguous().view(t.int32)
        received = broadcast(d, words.clone())
        require(t.equal(words, received), "TP outputs differ across ranks")


def traced(d, row, arm, call):
    original = d.dist.all_reduce
    records = []

    def observed(out, *args, **kw):
        require(kw.get("group") is d.dist.group.WORLD and out.shape == (row["t"], 6144), "TP group/shape")
        require(out.dtype == d.torch.float32 and out.device == d.DEVICE, "TP accumulation")
        before = d.tensor_hash(out)
        work = original(out, *args, **kw)
        d.sync()
        records.append(dict(shape=list(out.shape), dtype=str(out.dtype), partial=before, total=d.tensor_hash(out)))
        return work

    try:
        d.dist.all_reduce = observed
        result, posts = d.trace_call(row, arm, call)
    finally:
        d.dist.all_reduce = original
    require(len(records) == len(posts) == 2 and row["observed_calls"][arm]["score_v2"] == 1, "trace")
    expected = row["t"]
    tile = d._A3_MHC_POST_CHUNK_ROWS if arm == "B" else expected
    chunks = [min(tile, expected - i) for i in range(0, expected, tile)]
    require(all(p["chunks"] == chunks for p in posts), "unexpected dispatch")
    row.setdefault("reductions", {})[arm] = records
    cross_rank_outputs(d, result)
    return result, posts


def controls(d, row, call):
    left, a = traced(d, row, "A", call)
    right, b = traced(d, row, "B", call)
    comparison = d.compare(left, right, row, True)
    row["trace"] = dict(A=a, B=b, outputs=comparison, seed=d.TRACE_SEED)
    del left, right
    require(d.valid(comparison), "traced numerical mismatch")
    require(row["reductions"]["A"] == row["reductions"]["B"], "TP reductions changed across arms")
    for old, new in zip(a, b, strict=True):
        require(all(old[k] == new[k] for k in ("write_gates_sha256", "mixer_sha256",
                                                "residual_sha256", "branch_sha256")), "intermediate mismatch")
    for arm in "AB":
        left = d.launch(arm, call, False)
        right = d.launch(arm, call, False)
        matched = d.compare(left, right, row, True)
        del left, right
        row["repeat_" + arm] = matched
        require(d.valid(matched) and all(p["first_hash"] == q["first_hash"]
                                        for p, q in zip(matched, comparison, strict=True)), "repeat mismatch")
    row["same_intermediates"] = True
    for arm in "ABBA":
        d.launch(arm, call, False)


def raw_files(root, row, outputs, pair):
    import numpy as np

    folder = root / ("velocity-" + str(row["t"]))
    folder.mkdir()
    stamps = {}
    for arm in "AB":
        for item, tensor in zip(pair["outputs"], outputs[arm], strict=True):
            name = arm + "-" + item["output"] + ".npy"
            path = folder / name
            np.save(path, tensor.contiguous().cpu().numpy(), allow_pickle=False)
            actual = np.load(path, allow_pickle=False)
            require(list(actual.shape) == item["shape"] and actual.dtype == np.float32, "file shape/dtype")
            fingerprint = sha(actual.tobytes(order="C"))
            require(np.isfinite(actual).all() and fingerprint == item["first_hash"] == item["second_hash"],
                    "NPY bytes disagree with timed output")
            stamps[name] = dict(payload_sha256=fingerprint, file_sha256=sha(path.read_bytes()), shape=item["shape"])
    dump(folder / "manifest.json", dict(seed=pair["seed"], rows=row["t"], rank=0, files=stamps))
    row["first_pair_npy"] = stamps


def measure(d, root, model, n, row, save):
    row["phase"] = "prepare"
    save()
    d.NPU.empty_cache()
    require(d.NPU.mem_get_info()[0] >= 28 << 30, "insufficient space after weight load")
    sample = sample_factory(d, model, n, row)
    call, row["control_inputs"] = sample(d.TRACE_SEED)
    row["phase"] = "controls"
    save()
    controls(d, row, call)
    del call
    row.update(phase="measuring", pairs=[])
    save()
    for i in range(12):
        seed = d.PAIR_SEED + i
        call, ids = sample(seed)
        pair = dict(seed=seed, input_sha256=ids, order="AB" if i % 2 == 0 else "BA")
        results = {}
        for arm in pair["order"]:
            rendezvous(d)
            results[arm], pair[arm] = d.launch(arm, call, True)
        pair["outputs"] = d.compare(results["A"], results["B"], row, True)
        pair["equal"] = d.valid(pair["outputs"])
        row["pairs"].append(pair)
        require(pair["equal"], "A/B velocity mismatch")
        for arm in "AB":
            cross_rank_outputs(d, results[arm])
        pair["cross_rank_exact"] = True
        if i == 0 and d.dist.get_rank() == 0:
            raw_files(root, row, results, pair)
        del call, results
        save()
    row["phase"] = "complete"
    save()


FIELDS = ("ms", "wall_ms", "peak", "max_allocated_bytes", "max_reserved_bytes")


def stats(pairs):
    def describe(v):
        return dict(median=median(v), minimum=min(v), maximum=max(v))

    summary = {}
    for metric in FIELDS:
        av = [p["A"][metric] for p in pairs]
        bv = [p["B"][metric] for p in pairs]
        a, b = median(av), median(bv)
        summary[metric] = dict(A=describe(av), B=describe(bv), change_pct=100 * (b / a - 1) if a else None,
                               B_not_higher=b <= a, B_lower_pairs=sum(y < x for x, y in zip(av, bv)),
                               order_medians={order: {arm: median(p[arm][metric] for p in pairs if p["order"] == order)
                                                      for arm in "AB"} for order in ("AB", "BA")})
    return summary


def aggregate(args, report):
    both = [json.loads((args.out / f"rank{i}.json").read_bytes()) for i in range(2)]
    for key in ("post_sha256", "base", "patch", "blobs", "driver_sha256", "script_sha256", "global_count",
                "local_count", "min_rows", "tile", "chip", "torch", "torch_npu", "cann"):
        require(both[0][key] == both[1][key], "rank metadata mismatch: " + key)
    weights = [r["parameters"] for r in both]
    require(weights[0].keys() == weights[1].keys(), "weight keys")
    for k, w in weights[0].items():
        other = weights[1][k]
        require(w["full"] == other["full"] and w["mode"] == other["mode"], "different full weight: " + k)
        if w["mode"] == "replicated":
            require(w["full"] == w["local"] == other["local"], "replicated weight differs: " + k)
        else:
            require(w["local"] != other["local"], "duplicated shard: " + k)

    final = {k: report[k] for k in ("base", "base_blob", "patch", "blobs", "driver_sha256", "script_sha256",
                                    "post_sha256", "torch", "torch_npu", "cann", "chip", "min_rows", "tile",
                                    "scope", "protocol", "global_count", "local_count")}
    final["rows"] = []
    require([r["rank"] for r in both] == [0, 1] and all(r["status"] == "measured" for r in both), "ranks")
    for n, x, y in zip(args.rows, both[0]["rows"], both[1]["rows"], strict=True):
        require(x["t"] == y["t"] == n and x["phase"] == y["phase"] == "complete", "incomplete case")
        for key in ("fixed_inputs", "control_inputs", "trace", "observed_calls", "repeat_A", "repeat_B"):
            require(x[key] == y[key], "rank trace mismatch: " + key)
        for arm in "AB":
            for a, b in zip(x["reductions"][arm], y["reductions"][arm], strict=True):
                require(a["partial"] != b["partial"] and a["total"] == b["total"], "invalid TP reduction")
        require(len(x["pairs"]) == len(y["pairs"]) == 12, "wrong repetitions")
        slow = []
        for p, q in zip(x["pairs"], y["pairs"], strict=True):
            for key in ("order", "seed", "input_sha256", "outputs", "equal", "cross_rank_exact"):
                require(p[key] == q[key], "rank pair mismatch: " + key)
            require(p["equal"] and p["cross_rank_exact"], "invalid outputs")
            maxes = {arm: {k: max(p[arm][k], q[arm][k]) for k in FIELDS} for arm in "AB"}
            slow.append(dict(seed=p["seed"], order=p["order"], **maxes))
        summary = stats(slow)
        result = dict(t=n, paired_exact=12, slowest_rank_or_largest_peak=summary, per_pair_max=slow,
                      per_rank=[stats(v["pairs"]) for v in (x, y)],
                      traced_post_peak=[v["post_peaks"] for v in (x, y)],
                      timing_medians_nonregressing=all(summary[k]["B_not_higher"] for k in ("ms", "wall_ms")),
                      allocated_increment_lower=summary["peak"]["change_pct"] < 0,
                      first_pair_npy=x["first_pair_npy"])
        final["rows"].append(result)
        print(n, "peak/device/wall delta (%)",
              [round(summary[k]["change_pct"], 4) for k in ("peak", "ms", "wall_ms")], flush=True)
    final["status"] = "measured_and_verified"
    final["all_cases_timing_nonregressing"] = all(r["timing_medians_nonregressing"] for r in final["rows"])
    final["all_cases_peak_lower"] = all(r["allocated_increment_lower"] for r in final["rows"])
    dump(args.out / "result.json", final)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--driver", required=True, type=Path)
    p.add_argument("--driver-sha256", required=True, type=str.lower)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--rows", nargs="+", choices=(11738, 28420, 32068), type=int, default=[11738, 28420, 32068])
    p.add_argument("--local-rank", "--local_rank", type=int)
    args = p.parse_args()
    rank = int(os.environ["RANK"])
    require(args.local_rank in (None, rank), "wrong local rank")
    require(len(args.rows) == len(set(args.rows)), "duplicate length")
    preflight(args, rank)
    report = dict(status="setup", rank=rank, backend="hccl", driver_sha256=args.driver_sha256,
                  script_sha256=sha(Path(__file__).read_bytes()), planned=args.rows, rows=[],
                  scope="Synthetic compact grids, one untrained dense layer with adapters, real TP2 SP1; no decoder",
                  protocol=dict(pairs=12, orders=["AB", "BA"], warmup="ABBA after trace and A/A, B/B",
                                timing="per arm, maximum across ranks taken before medians, event and sync wall",
                                memory="per-rank incremental allocated peak including returned outputs, second arm holds first",
                                input="rank 0 broadcasts exact inputs; references at 32068 only",
                                mode="torch.no_grad, eager BF16, MAGI2_DETERMINISTIC=0, MAGI2_MHC_FUSION=0",
                                instrumentation="extra hash and all_reduce observations in the untimed trace only",
                                forward="driver native dense MAGI-2 and score_v2; no vLLM engine or vLLM process groups"))
    path = args.out / f"rank{rank}.json"

    def save():
        dump(path, report)

    d = None
    try:
        save()
        d = setup(args, rank, report)
        report["status"] = "building"
        save()
        with d.torch.no_grad(), d.attention_mode("native"):
            rendezvous(d)
            model = model_and_weights(d, rank, report)
            report["status"] = "running"
            save()
            for n in args.rows:
                row = dict(t=n)
                report["rows"].append(row)
                print("Starting", rank, n, flush=True)
                measure(d, args.out, model, n, row, save)
                print("Measured", rank, n, flush=True)
            report["status"] = "measured"
            save()
            rendezvous(d)
            if rank == 0:
                aggregate(args, report)
            rendezvous(d)
    except Exception:
        report.update(status="failed", failure=traceback.format_exc()[-2500:])
        save()
        raise
    finally:
        if d is not None and d.dist.is_initialized():
            d.dist.destroy_process_group()


if __name__ == "__main__":
    main()
