#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline MAGI-2 A3 synthetic step and CPU decoder evidence checks. Python 3.10+.

python -B verify_step_decode8.py proof
python -B verify_step_decode8.py proof --step step-retry --decode decode-retry --step-script step8_retry.py

Paths to run directories are relative to proof. Repeat --decode for more CPU runs.
Script paths are explicit overrides for a rerun, checked against its recorded
SHA-256 and never executed. A missing default driver is OK in a data-only tree.
No PyTorch, NumPy, Git, network, pickle or checkpoint. Exits nonzero on failure.
Checks artifacts and the internal consistency of logs. It cannot authenticate the
recorded hardware, retrace execution, regenerate RNG draws, or test model quality.
"""
import argparse
import ast
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

BASE = "03fc5b510e571e8d39646fd071e219aad431ffb5"
HEAD = "be787c7feb76b5a502dd6f97bb8d8e5548d9ad37"
TREE = "baad07b25239ad4b940f5c01d9dcde66256eaed2"
GIT = [
    dict(dir="base", commit=BASE, tree="8e8be20a6e52aa30bb6f56291569835095d0937f", dirty=False),
    dict(dir="head", commit=HEAD, tree=TREE, dirty=False),
    dict(dir="rsi", commit="e0cd489babc3dd2e8762049890d53c66e4b3c119",
         tree="0552799be2b6777cd16cbc0546fbeb55d2426b60", dirty=False),
]
STEP_SHA = "20f46c37a02b2e8484e7a50405accfb2159cb264619ca0922fc6f839b60055cf"
DECODE_SHA = "befc97f25108540581946f4567e3bccdc5eb5f6655d50424e7b433050d6332c0"
PIPE = "db75d8f6dc6b6fd5fe1132cfbdec4cc7c85c01fe"
ROOT = "vllm_omni/diffusion/"
MAGI = ROOT + "models/magi2/"
CODECS = {
    MAGI + "turbo_vae.py": dict(blob="fa6295b91abd7b3418ec33ed17afa0e63757eccf",
        sha256="f6f566866e0379ac3f944d3fdb7e88ba620a433422df96024ba1405bd96d22bf"),
    MAGI + "ear_vae.py": dict(blob="f7ac393a7bd0f5b2f028d8219fbf3c37b35967e5",
        sha256="2ffff76d1c69b5ff5f4ded747476d12c1456086e51b5cd0825b40cee7ca550ea"),
    MAGI + "pipeline.py": dict(blob=PIPE,
        sha256="787e5d25f308e23c1777c145dcf517608f26f3a41d9ab3b2de2dba76801ff980"),
    ROOT + "distributed/autoencoders/distributed_vae_executor.py": dict(
        blob="f75d6c27353653378676d0bdd4b580aafbd2d300",
        sha256="0ca2f4004e235899d7f14597e31bac711dfffb4d1c258fda2ed4105495eddaec"),
}
N = 29399
VIDEO, AUDIO = (48, 7, 32, 56), (87, 64)
LATENTS = {"video": VIDEO, "audio": AUDIO}
INITIAL = {"text": (128, 5120), "ref-image": (48, 1, 64, 64), "ref-video": VIDEO,
           "noise-video": VIDEO, "noise-audio": AUDIO}
STEP = {**INITIAL, "packed": (N, 64), "coords": (N, 10), "modality": (N,), **LATENTS}
OUT = {"rgb": (25, 512, 896, 3), "pcm-f32": (89088, 2), "pcm-s16": (89088, 2)}
TYPES = {"rgb": "|u1", "pcm-s16": "<i2", "modality": "<i8"}
FORMATS = {"|u1": "B", "<i2": "h", "<i8": "q", "<f4": "f"}
GEN = dict(fps=12.5, default_seconds=10.0, num_inference_steps=16, shift=7.0, audio_shift=3.0,
           video_vae_stride=[4, 16, 16], video_latent_channels=48, audio_latent_channels=64,
           audio_sample_rate=44100, audio_hop_length=1024, time_channel_dim=64, audio_latent_fps=43.066,
           time_pos_fps=5.0, default_seed=42)
OPS = dict(npu_fused_infer_attention_score_v2=48, npu_grouped_matmul=128, npu_clipped_swiglu=64,
           npu_moe_init_routing_v2=64, npu_moe_token_unpermute=64)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def fields(record, label, **expected):
    for key, want in expected.items():
        got = record[key]
        need(got == want and isinstance(got, bool) == isinstance(want, bool), f"{label}: {key}")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    need(re.fullmatch("[0-9a-f]{64}", value), "bad digest")


def unique(pairs):
    obj = dict(pairs)
    need(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def read(path):
    need(path.is_file() and not path.is_symlink(), str(path))
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def directory(proof, name):
    path = (proof / name).resolve()
    need(path.is_relative_to(proof) and path != proof and path.is_dir(), f"missing or invalid run {name}")
    return path


def driver(proof, name, override, recorded, pinned):
    path = override or proof.parent / name
    if override is None:
        need(recorded == pinned, f"{name} changed. Supply the reviewed retry script explicitly")
    if override or path.exists():
        need(sha(path.read_bytes()) == recorded, str(path))
        print("driver", path, recorded, "original" if recorded == pinned else "explicit retry")
    else:
        print("driver digest only", name, pinned)


def load_pair(folder, key, shape):
    """Check complete NPY containers, then validate and expose the little-endian raw payload."""
    typ = TYPES.get(key, "<f4")
    nbytes = math.prod(shape) * struct.calcsize("<" + FORMATS[typ])
    a, b = [folder / f"{tag}-{key}.npy" for tag in "AB"]
    for p in (a, b):
        need(p.is_file() and not p.is_symlink() and nbytes < p.stat().st_size <= nbytes + 4096, str(p))
    data = a.read_bytes()
    need(data == b.read_bytes(), f"{key}: A/B NPY bytes")
    need(data[:6] == b"\x93NUMPY" and data[6:8] in (b"\x01\0", b"\x02\0", b"\x03\0"), str(a))
    pos = 10 if data[6] == 1 else 12
    end = pos + int.from_bytes(data[8:pos], "little")
    need(end + nbytes == len(data) and data[end - 1] == 10 and not end % 16, f"{key}: length")
    header = ast.literal_eval(data[pos:end].decode("ascii").strip())
    need(header == dict(descr=typ, shape=shape, fortran_order=False) and
         header["fortran_order"] is False and all(type(x) is int for x in header["shape"]), f"{key}: header")
    raw = memoryview(data)[end:]
    vals = raw.cast(FORMATS[typ])
    if typ == "<f4":
        need(all(map(math.isfinite, vals)), f"{key}: nonfinite")
    lo, hi = min(vals), max(vals)
    need(lo < hi, f"{key}: constant")
    meta = dict(dtype=typ, shape=list(shape), bytes=nbytes, minimum=lo, maximum=hi,
                sha256=sha(raw), file_sha256=sha(data))
    print(key, list(shape), typ, nbytes, meta["sha256"], "range", lo, hi)
    return raw, meta


def check_inputs(raw):
    for name in INITIAL:
        v = raw[name].cast("f")
        need(abs(math.fsum(v) / len(v)) < .1 and .85 < math.fsum(x*x for x in v) / len(v) < 1.15,
             f"{name}: implausible standard normal moments")
    for name in LATENTS:
        need(raw[name] != raw["noise-" + name], f"{name}: unchanged")
    # static_x is captured before denoising. Only its two reference spans are populated.
    packed = raw["packed"].cast("I")
    need(not any(packed[:12759 * 64]), "nonzero generated or text slots")
    for key, start, size in (("ref-image", 12759, 4096), ("ref-video", 16855, 12544)):
        src = raw[key].cast("I")
        for c in range(64):
            got = packed[start * 64 + c:(start + size) * 64 + c:64]
            want = src[c * size:(c + 1) * size] if c < 48 else memoryview(bytes(size * 4)).cast("I")
            need(got == want, f"{key}: packed channel {c}")
    labels = bytes(12544 * 8) + struct.pack("<q", 1)*87 + struct.pack("<q", 2)*128 + bytes(16640 * 8)
    need(raw["modality"] == labels, "modality order")
    sec = max(25 / 12.5, 87 / 43.066)

    def vt(i, duration):
        return 0 if not i else (.08 + (i - .5) * (duration - .08) / 6) * 5

    def coords():
        def grid(group, shape, times):
            for t in times:
                for y in range(shape[1]):
                    for x in range(shape[2]):
                        yield (group, t, y, x, *shape, *shape)
        yield from grid(0, (7, 32, 56), [vt(i, sec) for i in range(7)])
        yield from grid(1, (87, 1, 1), [(i + .5) * sec / 87 * 5 for i in range(87)])
        for i in range(128):
            yield (2 + i, 0, 0, 0, 128, 1, 1, 1, 1, 1)
        yield from grid(131, (1, 64, 64), [(sec + 1) * 5])
        yield from grid(132, (7, 32, 56), [(sec + 2)*5 + vt(i, 2) for i in range(7)])

    # Tolerance only for the independent analytic clock, never for comparing paired arrays.
    for i, (got, want) in enumerate(zip(struct.iter_unpack("<10f", raw["coords"]), coords(), strict=True)):
        need(got[0] == want[0] and got[2:] == want[2:] and abs(got[1] - want[1]) < 1e-5, f"coords row {i}")


def parameters(report):
    """Reconstruct the unsharded 0/1 dense + 2 MoE parameter layout and initialization metadata."""
    shapes = {}
    for kind, n in (("video", 48), ("text", 5120), ("audio", 64)):
        shapes["pre_adapter." + kind + "_embedder.weight"] = [24576, n]
        shapes["pre_adapter." + kind + "_embedder.bias"] = [24576]
    for kind, n in (("video", 48), ("audio", 64)):
        shapes["post_adapter.final_linear_" + kind + ".weight"] = [n, 24576]
    for i, m in enumerate((3, 3, 1)):
        p = f"block.layers.{i}."
        q = p + "attention."
        shapes[q + "sinks"] = [64]
        for key, shape in (("pre_norm", [m * 6144]), ("linear_g", [m * 64, 6144]),
                           ("linear_qkv", [m * 10240, 6144]), ("linear_proj", [m * 6144, 8192]),
                           ("q_norm", [m * 128]), ("k_norm", [m * 128])):
            shapes[q + key + ".weight"] = shape
        q = p + "mlp."
        shapes[q + "pre_norm.weight"] = [18432]
        if i < 2:
            shapes[q + "gate_up_proj.weight"] = [3 * 32768, 6144]
            shapes[q + "down_proj.weight"] = [18432, 16384]
        else:
            shapes[q + "split_linear.weight"] = [8192, 6144]
            shapes[q + "merge_linear.weight"] = [6144, 8192]
            shapes[q + "moe_mlp.W_gate_up"] = [4096, 4096, 512]
            shapes[q + "moe_mlp.W_down"] = [4096, 512, 2048]
            shapes[q + "moe_mlp.router.weight"] = [4096, 512]
            for branch, count in (("shared", 1), ("modality", 3)):
                shapes[q + branch + "_gate_up_proj.weight"] = [4096 * count, 6144]
                shapes[q + branch + "_down_proj.weight"] = [6144 * count, 2048]
        for branch in ("mhc_attn", "mhc_mlp"):
            shapes[p + branch + ".bias"] = [24]
            shapes[p + branch + ".proj.weight"] = [24 * m, 24576]
    params = report["params"]
    need(params.keys() == shapes.keys(), "parameter keys " + str(params.keys() ^ shapes.keys()))
    need(report["param_count"] == sum(map(math.prod, shapes.values())), "parameter count")
    all_weights = {**params, "router_bias": report["router_bias"]}
    shapes["router_bias"] = [4096]
    for i, (name, shape) in enumerate(shapes.items()):
        w = all_weights[name]
        bfloat = name.startswith("block.") and len(shape) > 1 and not any(
            s in name for s in ("mhc_", "linear_g.", "router."))
        unit = name.endswith("norm.weight")
        std = .6 / math.sqrt(shape[-1]) if len(shape) > 1 else .02
        fields(w, name, shape=shape, seed=717801 if name == "router_bias" else 710001 + i,
               dtype="torch.bfloat16" if bfloat else "torch.float32",
               bytes=math.prod(shape) * (2 if bfloat else 4),
               init="unit" if unit else "normal", std=None if unit else std)
        digest(w["sha256"])
        if unit:
            need(sha(struct.pack("<f", 1.) * math.prod(shape)) == w["sha256"], name)
        if len(shape) == 3:
            fields(w, name, unique_first_32_words=shape[0])
    print("parameter layout", report["param_count"], "scalars", len(params), "tensors plus router bias")


def check_steps(folder, report):
    fields(report, "step", status="complete", base=BASE, head=HEAD, tree=TREE, git=GIT,
           chip="Ascend910_9362", torch="2.7.1+cpu", torch_npu="2.7.1.post4", cann="9.0.0",
           idle=True, allocator="expandable_segments:True", ops={k: True for k in OPS},
           sources={"pipeline.py": PIPE, "sampler.py": "1909f819969a2f838ae7b8a7db296f3e8472615c"},
           module_blobs={"configuration": "568e7527c01663a5764bbf6d94ff49dcc0a35d42",
                         "data_proxy": "69d15caeeb1be01508587173d7c400c4f78757b3",
                         "layers.npu.mh_moe": "1510462563d9f9f37ea24fcfbd51eaa6f7b783a2",
                         "layers.npu.attention_ops": "73851047eafb9f157565d3b12aa493dbb23ca1fb"},
           post_sha256={"A": "fec7a807ba106b82f3e2d108740eafc9bc36e0a5d1ae5f33127c5a726a35cbdb",
                        "B": "1c58b22529353c54b632c395bd37a74e225fac02e7c6bcf12099f7d942a567e4"})
    fields(report["imports"], "A3", is_a5=False)
    fields(report["imports"]["source"], "modeling",
           baseline="8035a72a1c730c2415927262da84e35b72d36c1714fe45f7f670c3c51de3d236",
           candidate="00921bb288cb30b5f3d454aaa218858b5c424c2002d4dde26a589d7bb2390215")
    fields(report["scope"], "draws", condition_seed=731230, noise_seed=42,
           stream_labels=["base_video", "base_audio"])
    fields(report["cfg"], "transformer", num_layers=3, num_streams=4, multimodal_layers=[0, 1],
           hidden_size=6144, head_dim=128, num_heads_q=64, num_heads_kv=8, intermediate_size=16384,
           video_in_channels=48, audio_in_channels=64, text_in_channels=5120, sinkhorn_iterations=20)
    fields(report["cfg"]["moe"], "experts", layers=[2], num_heads=16, num_experts=256, top_k=8,
           expert_intermediate_size=2048, chunk_rows=250000, stage_experts_on_cpu=False)
    parameters(report)
    need(report["after_weights"][0] > 24 * 1024**3, "free memory")
    arms = report["arms"]
    first = arms[0]
    for arm, tag in zip(arms, ("A", "B", "B2", "A2"), strict=True):
        rows = [N] if tag[0] == "A" else [256] * (N // 256) + [N % 256]
        fields(arm, tag, tag=tag, arm=tag[0], total=N, cfg=GEN, post_calls=96,
               mix_and_spread_rows=rows, steps=first["steps"], arrays=first["arrays"],
               ref_image=[dict(start=12759, latent_shape=[64, 64])],
               ref_video=[dict(start=16855, latent_shape=[7, 32, 56])])
        fields(arm["calls"], tag + " native ops", **OPS)
        need(0 < arm["untimed_max_allocated"] <= report["after_weights"][1], tag + " allocation")
    for i, rec in zip(range(16), first["steps"], strict=True):
        t = 1 - i/16
        def clock(shift):
            return struct.unpack("<f", struct.pack("<f", shift * t / (1 + (shift - 1) * t)))[0]
        fields(rec, "Euler", i=i, t_video=[clock(7)] * 7, t_audio=clock(3))
        digest(rec["v_video"])
        digest(rec["v_audio"])
    for field in ("v_video", "v_audio"):
        need(len({s[field] for s in first["steps"]}) == 16, field + " repeated velocity")
    need(first["arrays"].keys() == STEP.keys(), "array keys")
    raw, desc = {}, {}
    for key, shape in STEP.items():
        raw[key], meta = load_pair(folder, key, shape)
        fields(first["arrays"][key], key, shape=list(shape), sha256=meta["sha256"], nbytes=meta["bytes"],
               dtype="int64" if key == "modality" else "float32")
        desc[key] = meta
    check_inputs(raw)
    print("step OK", folder, "10 NPY pairs,", sum(v["bytes"] for v in desc.values()),
          "payload bytes per arm. A/B/B2/A2 records agree at 16 steps, 96 post calls per arm.")
    return {k: desc[k] for k in LATENTS}


def codec_counts():
    # Include all tensors initialized by EAR_VAE, even the unused encoder.
    def conv(i, o, size):
        return (i * size + 1) * o

    def res(i, o):
        return conv(i, o, 27) + conv(o, o, 27) + (conv(i, o, 1) if i != o else 0)

    video = conv(48, 12, 27) + res(12, 12) + conv(4, 12, 27)
    for i, o in ((12, 12), (12, 8), (8, 4)):
        video += (res(i, o) if i != o else 0) + conv(o, o, 9) + res(o, o)
        if o != 4:
            video += conv(o, 2 * o, 3)

    def wn(i, o, k):
        return conv(i, o, k) + o  # weight_norm adds a magnitude per output channel

    audio = wn(2, 8, 7) + 2 * 128 + wn(128, 128, 3)
    audio += wn(64, 128, 7) + 2 * 8 + wn(8, 2, 7) - 2  # no final bias
    for i, o, stride in ((8, 8, 2), (8, 16, 4), (16, 32, 4), (32, 64, 4), (64, 128, 8)):
        unit = 2 * i + wn(i, i, 7) + wn(i, i, 1)  # one shared SnakeBeta
        audio += 6 * unit + 2 * i + 2 * o + wn(i, o, 2 * stride)
        audio += conv(o, i, 2 * stride) + o  # transposed weight, magnitude per input
    audio += 2 * (2 * 64 + 4 * 64**2 + 65 * 512 + 257 * 64)
    return dict(video=video, audio=audio)


def check_decode(folder, report, inputs, allow_no_control):
    typ = report["video_dtype"]
    need(typ in ("torch.float32", "torch.bfloat16"), "decoder dtype")
    fields(report, "decode", status="exact", base=BASE, head=HEAD, sources=CODECS, seed=771923,
           video_config=dict(latent_channels=48, out_channels=3, block_out_channels=[4, 8, 12],
                             layers_per_block=[1, 1, 1, 1], spatio_temporal_scaling=[True, True, True],
                             spatio_only=[True, False, False], patch_size=2, decoder_causal=False,
                             use_unpatchify=True),
           audio_config=dict(channels=8, latent_dim=64, c_mults=[1, 2, 4, 8, 16], strides=[2, 4, 4, 4, 8]),
           temporal=dict(first=3, step=2, tail=0, fps=12.5, frames=25, hz=44100, samples=87 * 1024,
                         excess_samples=87 * 1024 - 2 * 44100, trimmed=False),
           different_bytes={k: 0 for k in (*LATENTS, *OUT)})
    fields(report["pipeline_fields"], "wrapper", uses_pipeline_video_wrapper=typ == "torch.bfloat16")
    need(report["arms"].keys() == {"A", "B"}, "decoder arms")
    for key, count in codec_counts().items():
        w = report["weights"][key]
        fields(w, key + " decoder", params=count)
        digest(w["sha256"])
    raw, desc = {}, inputs.copy()
    for key, shape in OUT.items():
        raw[key], desc[key] = load_pair(folder, key, shape)
    for tag, entries in report["arms"].items():
        need(entries == {k: dict(file=f"{tag}-{k}.npy", **v) for k, v in desc.items()},
             tag + " decoder metadata, file digest or step linkage")
    frame = math.prod(OUT["rgb"][1:])
    need(raw["rgb"][:frame] != raw["rgb"][-frame:], "unchanging RGB endpoints")
    pcm = raw["pcm-f32"].cast("f")
    need(pcm[0::2] != pcm[1::2], "identical stereo channels")
    rounded = (round(max(-32768, min(32767, x * 32768))) for x in pcm)
    need(raw["pcm-s16"] == struct.pack(f"<{len(pcm)}h", *rounded), "PCM16 rounding or layout")
    deltas = report.get("negative_control_bytes_changed")
    if deltas is not None:
        need(deltas.keys() == OUT.keys(), "sign control keys")
        for k, n in deltas.items():
            need(type(n) is int and 0 < n <= len(raw[k]), "sign control range " + k)
    else:
        need(allow_no_control, "missing sign inversion record (use --allow-no-control for an untested run)")
    print("decode OK", folder, typ, sum(map(len, raw.values())), "payload bytes per arm,",
          len(pcm), "PCM scalar conversions, reported sign control", deltas)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("proof", type=Path)
    parser.add_argument("--step", default="step")
    parser.add_argument("--decode", action="append", help="relative decoder evidence directory, default decode")
    parser.add_argument("--step-only", action="store_true", help="verify the step evidence alone")
    parser.add_argument("--step-script", type=Path)
    parser.add_argument("--decode-script", type=Path)
    parser.add_argument("--allow-no-control", action="store_true")
    args = parser.parse_args()
    need(sys.byteorder == "little", "requires little-endian host")
    proof = args.proof.resolve(strict=True)
    step = directory(proof, args.step)
    need(not (args.step_only and (args.decode or args.decode_script)), "incompatible decoder flags")
    decoders = [] if args.step_only else [directory(proof, d) for d in (args.decode or ["decode"])]
    need(len(set([step, *decoders])) == len(decoders) + 1, "duplicate run")
    print("MAGI-2 random layers 0/1/2, synthetic inputs, paired CPU decoders. Recorded HEAD", HEAD)
    report = read(step / "result.json")
    driver(proof, "step8.py", args.step_script, report["source_sha256"], STEP_SHA)
    inputs = check_steps(step, report)
    for folder in decoders:
        report = read(folder / "result.json")
        driver(proof, "decode_pair.py", args.decode_script, report["driver"], DECODE_SHA)
        check_decode(folder, report, inputs, args.allow_no_control)
    print("PASS. All selected A/B NPY pairs match byte for byte.", "Step only." if args.step_only else "")
    print("Log only: random parameters, repeats, per-step velocities, device and sign controls.")
    print("No checkpoint, service, quality or timing claim.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, IndexError, OSError, TypeError, SyntaxError, struct.error) as exc:
        sys.exit(f"INVALID: {type(exc).__name__}: {exc}")
