#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute MAGI-2 v7 layer records from the extracted proof directory.

python -B check_layers7.py proof [--add moesp-74543-16384 moesp-74543-default]

Python 3.11 and NumPy only. Reads no smoke cases or worker code. Each case
stands alone. Only timed pair 0 has saved raw velocity arrays. Other pairs,
weights and untimed collectives can be checked for recorded digest consistency
only. This is an evidence audit, not an independent rerun of the kernels.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

import numpy as np


BASE = "03fc5b510e571e8d39646fd071e219aad431ffb5"
HEAD = "d7772b0b182ecf1b31dea7aac290d1748bb3d6fa"
PATCH = "97f2a0e95f92cdc412c4403fabf58ff058252cc36ccb2b02c96e022c255e47e8"
NATIVE = "0a6d2479da86c76a8401e6544e85008e30512e3b42156d0a0b54bb273f0d71e0"
POST = {"A": "fec7a807ba106b82f3e2d108740eafc9bc36e0a5d1ae5f33127c5a726a35cbdb",
        "B": "1c58b22529353c54b632c395bd37a74e225fac02e7c6bcf12099f7d942a567e4"}
WORKER = {
    "tp2": "fefc69e42e44b8a7edabed187f002e888fa6ce76791d5b48cae43431ca271d30",
    "tp2-shapes7": "01fee07baaf061ffabb238ff5be648a10adc13976f22ef3fc77f81d1121a1b46",
    "sp2": "7b80e7f457aa97cb8d2c1ae5881442760ffc910bb0383d71c9e92b86ff4e7e8d",
    "moe": "a5f1999bb995846e4ebcdfe9896418c76450886c17eea165f86fdc9c9191fba2",
    "moesp": "8ab1cd82d7863ec5af46e706585f0154371d54393c6b620a7ecaeef4e181851e",
}
DUAL = {"tp2": [11738, 28420, 32068], "tp2-shapes7": [57903, 63536],
        "sp2": [16382, 16383, 16384, 57903, 63536]}
SINGLE = {"moe-small": (11738, [250000]), "moe-long": (28420, [250000, 16384])}
EXTRA = {"moesp-74543-16384": 16384, "moesp-74543-default": 250000}
# T, H, W, audio hops, prompt rows, reference rows
GEOMETRY = {
    11738: (26, 15, 30, 22, 16, 0), 28420: (63, 15, 30, 54, 16, 0),
    32068: (63, 15, 30, 54, 16, 3648), 57903: (32, 32, 56, 431, 128, 0),
    63536: (26, 32, 56, 176, 128, 16640), 74543: (32, 32, 56, 431, 128, 16640),
    **{n: (9, 32, 56, 114, n - 16242, 0) for n in (16382, 16383, 16384)},
}
FIELDS = ("ms", "wall_ms", "peak", "max_allocated_bytes", "max_reserved_bytes")
OPS = ("npu_fused_infer_attention_score_v2", "npu_moe_init_routing_v2", "npu_grouped_matmul",
       "npu_clipped_swiglu", "npu_moe_token_unpermute")
TYPES = {"torch.float32": 4, "torch.bfloat16": 2}
ARMS = "AB"
ORDER = ["AB", "BA"] * 6
MEDIA = ("video", "audio")


def need(ok, what):
    if not ok:
        raise ValueError(what)


def fields(obj, **expected):
    for k, v in expected.items():
        need(obj[k] == v and type(obj[k]) is type(v), f"mismatch in {k}")


def load(path):
    def unique(pairs):
        data = dict(pairs)
        need(len(data) == len(pairs), f"duplicate keys in {path}")
        return data

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digests(*values):
    need(all(re.fullmatch("[0-9a-f]{64}", x) for x in values), "invalid SHA-256")


def geometry(row, n):
    t, h, w, a, text, refs = GEOMETRY[n]
    fields(row, phase="complete", latent_grid=[t, h, w], audio_hops=a, text_rows=text, ref_rows=refs)
    need(t*h*w + a + text + refs == n, "row budget")
    return {"video": [48, t, h, w], "audio": [a, 64]}


def outputs(p, shapes, single):
    if single:
        fields(p, exact=True, bit_differences={"video": 0, "audio": 0})
        a, b = (p["fingerprints"][k] for k in ARMS)
        need(a == b and set(a) == set(MEDIA), "A/B fingerprint")
        for name, shape in shapes.items():
            fields(a[name], shape=shape, bytes=4*math.prod(shape))
        result = [a[k]["sha256"] for k in MEDIA]
    else:
        result = []
        for x, (name, shape) in zip(p["outputs"], shapes.items(), strict=True):
            fields(x, output=name, shape=shape, dtype="torch.float32", elements=math.prod(shape),
                   bytes=4*math.prod(shape), bit_mismatches=0, finite=True, torch_equal=True,
                   second_hash=x["first_hash"], second_md5=x["first_md5"])
            need(re.fullmatch("[0-9a-f]{32}", x["first_md5"]), "invalid MD5")
            result.append(x["first_hash"])
    digests(*result)
    return tuple(result)


def arrays(folder, first, shapes, stamps=None):
    """Tie all four raw arrays to the first timed pair, including the sign of zero."""
    if stamps is not None:
        manifest = load(folder / "manifest.json")
        fields(manifest, rank=0, rows=int(folder.name.split("-")[1]), seed=first["seed"], files=stamps)
    files = stamps if stamps is not None else first["files"]
    expected = {f"{a}-{m}.npy" for a in ARMS for m in MEDIA}
    need(set(files) == {f.name for f in folder.glob("*.npy")} == expected, f"velocity file set {folder}")
    for i, (name, shape) in enumerate(shapes.items()):
        payloads = []
        for arm in ARMS:
            file = folder / f"{arm}-{name}.npy"
            x = np.load(file, allow_pickle=False)
            need(list(x.shape) == shape and x.dtype == np.dtype("<f4") and np.isfinite(x).all(), str(file))
            raw = x.tobytes(order="C")
            payloads.append(raw)
            fp, entry = sha(raw), files[file.name]
            if stamps is None:
                need(sha(file.read_bytes()) == entry and fp == first["fingerprints"][arm][name]["sha256"],
                     f"timed output mismatch {file}")
            else:
                fields(entry, file_sha256=sha(file.read_bytes()), payload_sha256=fp, shape=shape)
                prefix = "first" if arm == "A" else "second"
                out = first["outputs"][i]
                need(fp == out[prefix + "_hash"] and
                     hashlib.md5(raw, usedforsecurity=False).hexdigest() == out[prefix + "_md5"],
                     f"timed output mismatch {file}")
        need(payloads[0] == payloads[1], f"A/B bytes differ for {folder}/{name}")


def measurements(row, shapes, single=False):
    pairs = row["pairs"]
    need(len(pairs) == 12, "expected exactly twelve pairs")
    unique = [set() for _ in range(4)]
    for i, p in enumerate(pairs):
        try:
            fields(p, seed=(438900 if single else 298200) + i, order=ORDER[i])
            if single:
                v, a, *fixed = p["input_hashes"]
                need(fixed == [row[k + "_sha256"] for k in ("times", "text", "coords", "modality")],
                     "static inputs")
                need(p["A"]["live_bytes"] == p["B"]["live_bytes"], "unequal live bytes")
            else:
                fields(p, equal=True, cross_rank_exact=True)
                v, a = [p["input_sha256"][m] for m in MEDIA]
            digests(v, a)
            for seen, value in zip(unique, (v, a, *outputs(p, shapes, single)), strict=True):
                need(value not in seen, "duplicate input or output")
                seen.add(value)
            for arm in ARMS:
                x = p[arm]
                need(all(math.isfinite(x[k]) and x[k] > 0 for k in ("ms", "wall_ms")), "invalid clock")
                need(x["peak"] == x["max_allocated_bytes"] - x["live_bytes"] > 0 and
                     x["max_reserved_bytes"] >= x["reserved_bytes"] >= 0, "invalid allocation")
                if single:
                    fields(x, additional_reserved=x["max_reserved_bytes"] - x["reserved_bytes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"pair {i}: {exc}") from exc
    return pairs


def statistics(pairs, single=False):
    result = {}
    for k in FIELDS + (("additional_reserved",) if single else ()):
        a, b = [[p[arm][k] for p in pairs] for arm in ARMS]
        x, y = median(a), median(b)
        pct = (y/x - 1)*100 if x else None
        below = sum(v < u for u, v in zip(a, b))
        order = {o: {arm: median(p[arm][k] for p in pairs if p["order"] == o)
                     for arm in ARMS} for o in ("AB", "BA")}
        if single:
            result[k] = dict(A=x, B=y, delta=y-x, percent=pct, range_A=[min(a), max(a)],
                             range_B=[min(b), max(b)], B_lower=below, B_not_higher=y <= x, order=order)
        else:
            spans = {arm: dict(median=median(v), minimum=min(v), maximum=max(v))
                     for arm, v in zip(ARMS, (a, b))}
            result[k] = dict(**spans, change_pct=pct, B_not_higher=y <= x, B_lower_pairs=below,
                             order_medians=order)
    return result


def line(label, pairs):
    items = []
    for key, unit in (("ms", "event ms"), ("wall_ms", "wall ms"), ("peak", "peak MiB")):
        a, b = [median(p[k][key] for p in pairs) / ((1 << 20) if key == "peak" else 1) for k in ARMS]
        items.append(f"{unit} {a:.3f} -> {b:.3f} ({(b/a-1)*100:+.3f}%)")
    return f"{label} | 12/12 | " + " | ".join(items)


def parts(n, limit):
    count = math.ceil(n/limit)
    return [n//count + int(i < n % count) for i in range(count)]


def tiles(n, arm):
    return [min(256, n-i) for i in range(0, n, 256)] if arm == "B" and n >= 8192 else [n]


def routing(trace, splits, heads):
    groups = heads // 4
    count = groups * len(splits)
    calls = dict(zip(OPS, (1, count, 2*count, count, count)))
    if heads == 16:
        calls.update(block=1, pre=2, sinkhorn=2, moe=1, routed=1, router=len(splits))
        fields(trace, calls=calls, groups=[dict(group_rows=4*k, expert_num=1024, active_num=32*k)
                                          for k in splits for _ in range(groups)])
    else:
        fields(trace, ops=calls, groups=[[4*k, 1024, 32*k] for k in splits for _ in range(groups)],
               gemms=[[[32*k, a], [1024, a, b]] for k in splits for _ in range(groups)
                      for a, b in ((512, 4096), (2048, 512))],
               events=["qkv", "score_v2", "attention_output", "dispatch"] + ["route"]*len(splits) + ["undispatch"])
        need([x["name"] for x in trace["branches"]] == ["merge_linear", "shared_down_proj", "modality_down_proj"],
             "missing MoE branches")
        digests(*(x["digest"] for x in trace["branches"]))
    for x, k in zip(trace["routes"], splits, strict=True):
        fields(x, rows=k, routes=k*heads*8)
        active = x["distinct_per_head"]
        need(len(active) == heads and 1 < min(active) <= max(active) <= 256 and
             0 <= x["max_mass_error"] < 1e-4, "router coverage")
        digests(x["id_sha256"], x["probability_sha256"])
        if heads == 8:
            digests(x["counts_sha256"])


def single_case(folder, doc):
    n, limits = SINGLE[folder.name]
    fields(doc, head=HEAD, driver_sha256=WORKER["moe"], smoke=False, status="complete",
           planned_rows=[n], planned_limits=limits, rank_layout="TP1 SP1 EP1", layer_index=2, executed_layers=1,
           parameter_count=13384909168, parameter_bytes=27040024000, expert_bytes=24 << 30)
    weights = doc["parameters"]
    need(sum(x["bytes"] for x in weights.values()) == doc["parameter_bytes"] and
         sum(math.prod(x["shape"]) for x in weights.values()) == doc["parameter_count"], "parameter inventory")
    for name, dims in (("W_gate_up", [4096, 4096, 512]), ("W_down", [4096, 512, 2048])):
        bank = weights["block.layers.0.mlp.moe_mlp." + name]
        fields(bank, shape=dims, dtype="torch.bfloat16", unique_first_32_words=4096, bytes=2*math.prod(dims))
        digests(bank["sha256"])
    for row, limit in zip(doc["cases"], limits, strict=True):
        splits = parts(n, limit)
        fields(row, rows=n, chunk_rows=limit, warmup_order="ABBA", expert_chunks=splits)
        shapes = geometry(row, n)
        ctrl = row["control"]
        fields(ctrl, same_intermediates=True, seed=438880)
        outputs(ctrl, shapes, True)
        routing(ctrl["A"], splits, 16)
        for k in ("routes", "calls", "groups"):
            need(ctrl["A"][k] == ctrl["B"][k], "MoE " + k)
        for arm in ARMS:
            need(ctrl["repeats"][arm] == [ctrl["fingerprints"][arm]]*2, "MoE repeats")
            need(len(ctrl[arm]["post"]) == 2, "MoE post count")
            for i, post in enumerate(ctrl[arm]["post"]):
                fields(post, tiles=tiles(n, arm), sha256=ctrl["A"]["post"][i]["sha256"])
                need(len(post["sha256"]) == 5, "MoE intermediate count")
                digests(*post["sha256"])
                x = post["memory"]
                fields(x, peak=x["max_allocated_bytes"] - x["live_bytes"])
        pairs = measurements(row, shapes, True)
        arrays(folder / f"t{n}-c{limit}", pairs[0], shapes)
        stats = statistics(pairs, True)
        fields(row, summary=stats, incremental_allocated_median_lower=stats["peak"]["delta"] < 0,
               both_time_medians_not_higher=all(stats[k]["B_not_higher"] for k in ("ms", "wall_ms")))
        yield line(f"{folder.name} T={n} expert limit={limit}", pairs)


def weights(ranks, sp, limit):
    a, b = ranks
    p, q = a["parameters"], b["parameters"]
    need(p.keys() == q.keys() and len(p) > 0, "parameter keys")
    if sp:
        need(p == q and a["buffers"] == b["buffers"], "SP replicas")
        for x in p.values():
            digests(x["sha256" if limit else "full"])
        count = sum(math.prod(x["shape"]) for x in p.values())
        size = sum(math.prod(x["shape"])*TYPES[x["dtype"]] for x in p.values())
        if limit:
            need(a["config"] == b["config"] and a["config"]["moe"]["chunk_rows"] == limit, "expert limit")
            for key, tail in (("W_gate_up", [4096, 512]), ("W_down", [512, 2048])):
                banks = [r["expert_banks"][key] for r in ranks]
                for rank, x in enumerate(banks):
                    fields(x, rows=[2048*rank, 2048*(rank+1)], shape=[2048, *tail], dtype="torch.bfloat16",
                           unique_first_32_words=2048, bytes=4096*math.prod(tail))
                    digests(x["sha256"])
                need(all(banks[0][k] != banks[1][k] for k in ("seed", "sha256")), "duplicated experts")
            for r in ranks:
                fields(r, local_expert_bytes=12 << 30, local_count=count+(6 << 30),
                       global_count=count+(12 << 30), weight_bytes=size+(12 << 30))
        else:
            need(count == 1381872496 and size == 3036073408, "SP dense parameter inventory")
            for r in ranks:
                fields(r, global_count=count, local_count=count, weight_bytes=size)
        return
    shards = {"attention.linear_g": ("column", [64]), "attention.linear_qkv": ("column", [8192, 1024, 1024]),
              "attention.linear_proj": ("row", []), "mlp.gate_up_proj": ("column", [16384, 16384]),
              "mlp.down_proj": ("row", [])}
    expected = {"block.layers.0." + k + ".weight": value for k, value in shards.items()}
    need(expected.keys() <= p.keys(), "missing TP projections")
    for k, x in p.items():
        y = q[k]
        digests(x["full"], x["local"], y["local"])
        mode, segments = expected.get(k, ("replicated", []))
        local = list(x["shape"])
        if mode != "replicated":
            local[int(mode == "row")] //= 2
            need(x["local"] != y["local"], "duplicated shard " + k)
        else:
            need(x["full"] == x["local"] == y["local"], "replica mismatch " + k)
        fields(x, mode=mode, segments=segments, local_shape=local)
        need(dict(x, local=y["local"]) == y, "different full weights " + k)
    for r in ranks:
        fields(r, global_count=1381872496, local_count=758428528)
    for field, total in (("shape", a["global_count"]), ("local_shape", a["local_count"])):
        need(sum(math.prod(x[field]) for x in p.values()) == total, "TP inventory")


def exchange(wires, gather=False):
    for src, w in enumerate(wires):
        need(len(w["recv"]) == 2 and (gather or len(w["send"]) == 2), "payload count")
        for dst in range(2):
            value = w["send"] if gather else w["send"][dst]
            digests(value)
            need(value == wires[dst]["recv"][src], f"{w['op']} {src}->{dst}")


def sp_trace(rows, n, limit):
    total, local = n+n%2, (n+1)//2
    x, y = rows
    for i, row in enumerate(rows):
        fields(row, valid=n, total=total, padding=n%2, local_rows=local, local_valid=local-i*(n%2),
               span=[i*local, (i+1)*local], expected_chunked=local >= 8192)
        trace = row["sp_trace"]["A"]
        need(trace == row["sp_trace"]["B"] and [v["op"] for v in trace] ==
             ["model", "qkv", "score_v2", "output", "gather"], "SP trace order or A/B mismatch")
        for j, heads in ((1, 40), (3, 32)):
            fields(trace[j], shape=[total, heads, 128], splits=[local]*2, dtype="torch.bfloat16",
                   buffer_bytes=total*heads*256)
        fields(trace[2], valid=n, q=[n, 32, 128], k=[n, 4, 128], v=[n, 4, 128])
        fields(trace[4], shape=[local, 64], dtype="torch.float32")
        need(trace[0]["times"] == row["fixed_inputs"]["expected_time_features"], "time features")
    need(x["local_sizes"] == [local, 0, 0] and
         [a+b for a, b in zip(x["local_sizes"], y["local_sizes"], strict=True)] ==
         x["sequence_sizes"] == y["sequence_sizes"], "SP modality partition")
    for j in (1, 3, 4):
        exchange([row["sp_trace"]["A"][j] for row in rows], j == 4)
    left, right = [r["sp_trace"]["A"][0] for r in rows]
    need(left["local_x"] != right["local_x"] and left["packed_x"] == right["packed_x"], "SP shard inputs")
    if limit:
        traces = [row["expert_trace"]["A"] for row in rows]
        for row, trace in zip(rows, traces):
            fields(row, chunk_rows=limit)
            need(row["expert_trace"]["B"] == trace, "expert trace mismatch")
            routing(trace, parts(total, limit), 8)
            for wire, op in zip(trace["wires"], ("dispatch", "undispatch"), strict=True):
                fields(wire, op=op, split=[local*4096]*2, bytes=total*8192, dtype="torch.bfloat16")
        for j in (0, 1):
            exchange([v["wires"][j] for v in traces])
        for a, b in zip(*(v["routes"] for v in traces), strict=True):
            need(a["id_sha256"] != b["id_sha256"], "duplicated expert routes")


def layer_trace(rows, n, shapes, sp):
    x, y = rows
    for k in ("fixed_inputs", "control_inputs", "repeat_A", "repeat_B"):
        need(x[k] == y[k], "rank " + k)
    local = (n+1)//2 if sp else n
    for row in rows:
        fields(row, same_intermediates=True, width=6144, layers=1, attention="score_v2")
        trace = row["trace"]
        fields(trace, seed=298140, outputs=x["trace"]["outputs"])
        outputs(trace, shapes, False)
        for arm in ARMS:
            need(row["repeat_" + arm] == trace["outputs"], "repeat control")
            fields(row["observed_calls"][arm], pre=2, sinkhorn=2, mlp=1, score_v2=1, upstream_torch=0)
            need(len(trace[arm]) == len(row["post_peaks"][arm]) == 2, "missing post trace")
            for i, post in enumerate(trace[arm]):
                expected = dict(trace["A"][i], chunks=tiles(local, arm))
                need(post == expected and post["shapes"] ==
                     [[local, 4, 6144], [local, 6144], [local, 4], [local, 4, 4]], "post dispatch or intermediates")
                digests(*(post[k + "_sha256"] for k in ("mixer", "branch", "residual", "write_gates")))
    if sp:
        for a, b in zip(x["trace"]["A"], y["trace"]["A"]):
            need(a["residual_sha256"] != b["residual_sha256"], "duplicate SP residual")
    else:
        need(x["trace"] == y["trace"], "TP post mismatch")
        for row in rows:
            a, b = [row["reductions"][arm] for arm in ARMS]
            need(len(a) == 2 and a == b, "TP reduction trace")
            for r in a:
                fields(r, shape=[n, 6144], dtype="torch.float32")
                digests(r["partial"], r["total"])
        for a, b in zip(x["reductions"]["A"], y["reductions"]["A"]):
            need(a["partial"] != b["partial"] and a["total"] == b["total"], "TP local or reduced values")


def paired_changes(pairs):
    result = {}
    for name in FIELDS:
        delta = [p["B"][name] - p["A"][name] for p in pairs]
        result[name] = dict(B_minus_A=delta, median=median(delta), lower=sum(v < 0 for v in delta),
                            equal=delta.count(0), higher=sum(v > 0 for v in delta),
                            by_order={"AB": median(delta[::2]), "BA": median(delta[1::2])})
    return result


def distributed(folder, doc):
    limit = EXTRA.get(folder.name)
    plan = DUAL.get(folder.name, [74543])
    sp = folder.name == "sp2" or limit is not None
    worker = WORKER["moesp" if limit else folder.name]
    paths = [folder / f"rank{i}.json" for i in range(2)]
    ranks = [load(f) for f in paths]
    fields(doc, status="measured_and_verified", driver_sha256=NATIVE, script_sha256=worker,
           patch=PATCH, min_rows=8192, tile=256)
    fields(doc["protocol"], pairs=12)
    if sp:
        fields(doc, smoke=False, candidate=HEAD, planned=plan)
        fields(doc["protocol"], tp=1, sp=2, ulysses=2, smoke=False)
    if limit:
        fields(doc["protocol"], ep=2, layer_index=2, moe_chunk_rows=limit)
        fields(doc, expert_shards=[r["expert_banks"] for r in ranks])
    for rank, r in enumerate(ranks):
        fields(r, status="measured", rank=rank, backend="hccl", device=f"npu:{rank}", planned=plan)
        for k in ("driver_sha256", "script_sha256", "post_sha256", "base", "patch", "chip", "protocol",
                  "min_rows", "tile", "local_count", "global_count", "blobs", "torch", "torch_npu", "cann"):
            need(r[k] == doc[k], "rank metadata " + k)
    weights(ranks, sp, limit)
    times, peaks = [], []
    for n, case, x, y in zip(plan, doc["rows"], ranks[0]["rows"], ranks[1]["rows"], strict=True):
        rows = [x, y]
        for row in rows:
            fields(row, t=n)
            shapes = geometry(row, n)
        layer_trace(rows, n, shapes, sp)
        if sp:
            sp_trace(rows, n, limit)
            fields(case, local_rows=x["local_rows"], total=x["total"], padding=x["padding"],
                   hccl_payloads_verified=True, expected_chunked=x["local_rows"] >= 8192,
                   post_chunk_lengths={k: tiles(x["local_rows"], k) for k in ARMS})
        pairs = [measurements(row, shapes) for row in rows]
        worst = []
        for a, b in zip(*pairs, strict=True):
            need(all(a[k] == b[k] for k in ("input_sha256", "seed", "order", "outputs")), "rank disagreement")
            # Each statistic takes its own maximum over ranks BEFORE reduction across pairs.
            maxima = {arm: {k: max(a[arm][k], b[arm][k]) for k in FIELDS} for arm in ARMS}
            worst.append(dict(seed=a["seed"], order=a["order"], **maxima))
        arrays(folder / f"velocity-{n}", pairs[0][0], shapes, x["first_pair_npy"])
        stats = statistics(worst)
        times.append(all(stats[k]["B_not_higher"] for k in ("ms", "wall_ms")))
        peaks.append(stats["peak"]["B"]["median"] < stats["peak"]["A"]["median"])
        fields(case, t=n, paired_exact=12, first_pair_npy=x["first_pair_npy"], per_pair_max=worst,
               per_rank=[statistics(p) for p in pairs], slowest_rank_or_largest_peak=stats,
               timing_medians_nonregressing=times[-1], allocated_increment_lower=peaks[-1],
               traced_post_peak=[r["post_peaks"] for r in rows])
        if limit:
            fields(case, rank_sha256=[sha(p.read_bytes()) for p in paths], paired_changes=paired_changes(worst),
                   post_bytes_saved=[[a["peak"]-b["peak"] for a, b in zip(r["post_peaks"]["A"],
                                      r["post_peaks"]["B"])] for r in rows])
            fields(case["moe"], limit=limit, parts=parts(x["total"], limit), default_limit=limit == 250000,
                   local_head_ranges=[[0, 8], [8, 16]], local_expert_bytes=12 << 30, expert_shard_checks=True,
                   expert_payloads_verified=True, routes_per_arm_both_ranks=x["total"]*128,
                   per_rank_ops=[r["expert_trace"]["A"]["ops"] for r in rows])
        yield line(f"{folder.name} T={n}" + (f" expert limit={limit}" if limit else ""), worst)
    fields(doc, all_cases_timing_nonregressing=all(times), all_cases_peak_lower=all(peaks))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("proof", type=Path)
    p.add_argument("--add", nargs="+", choices=tuple(EXTRA), default=[])
    args = p.parse_args()
    if len(set(args.add)) != len(args.add):
        p.error("duplicate experiment")
    results = []
    for key in (*DUAL, *SINGLE, *args.add):
        folder = args.proof / key
        try:
            doc = load(folder / "result.json")
            fields(doc, chip="Ascend910_9362", base=BASE, post_sha256=POST)
            verify = single_case if key in SINGLE else distributed
            results.extend(verify(folder, doc))
        except Exception as exc:
            raise SystemExit(f"FAIL {folder} ({type(exc).__name__}) {exc}") from exc
    print("A -> B medians, per-arm rank maxima first. PASS checks consistency only.")
    print(*results, sep="\n")
    print(f"PASS {len(results)} independent cases, {12*len(results)} timed A/B pairs, "
          f"{4*len(results)} first-pair NPY files. No smoke data.")


if __name__ == "__main__":
    main()
