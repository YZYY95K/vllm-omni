#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Supplement to the pinned MAGI-2 TP2/SP1 dense-layer experiment on two idle 910C chips.

Synthetic request-shaped latents and prompt features at a single Euler clock.
One untrained full-width dense layer, with both adapters. No encoded media,
checkpoint, preceding Euler steps, decoder or serving stack. Run from the kit:

ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 --max-restarts=0 \
    sp1_shapes7.py --rows 57903 63536 --out proof/tp2-shapes
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
TP_FILE = HERE / "tp2_layer.py"
DRIVER = HERE / "native_long7.py"
TP_SHA = "70f70032c3dd443f89ba757e560bbbd6bd82f390203142fb57f40c6357635990"
DRIVER_SHA = "0a6d2479da86c76a8401e6544e85008e30512e3b42156d0a0b54bb273f0d71e0"
BASE = "03fc5b510e571e8d39646fd071e219aad431ffb5"
HEAD = "be787c7feb76b5a502dd6f97bb8d8e5548d9ad37"
PATCH = "97f2a0e95f92cdc412c4403fabf58ff058252cc36ccb2b02c96e022c255e47e8"
SOURCES = {
    "configuration.py": "568e7527c01663a5764bbf6d94ff49dcc0a35d42",
    "references.py": "556c21bddb9fc28b213f5fd5dcad470638882fa6",
    "data_proxy.py": "69d15caeeb1be01508587173d7c400c4f78757b3",
    "pipeline.py": "db75d8f6dc6b6fd5fe1132cfbdec4cc7c85c01fe",
    "sampler.py": "1909f819969a2f838ae7b8a7db296f3e8472615c",
    "text_encoder.py": "b31fbe9c22a15629a5998129a0162ba7c709f785",
}
# seconds requested, fps, latent grid, generated audio hops, decoded frames, output frames
CASES = {
    57903: (10.0, 12.5, (32, 32, 56), 431, 125, 125),
    63536: (4.0, 25.0, (26, 32, 56), 176, 101, 102),
}
TEXT_ROWS, STEP = 128, 8


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tp():
    sys.dont_write_bytecode = True
    require(digest(TP_FILE) == TP_SHA and digest(DRIVER) == DRIVER_SHA, "unexpected experiment sources")
    spec = importlib.util.spec_from_file_location("_pinned_tp2", TP_FILE)
    tp = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = tp
    spec.loader.exec_module(tp)
    return tp


def geometry(d, n):
    seconds, fps, grid, hops, decoded, returned = CASES[n]
    # configuration.py resolve_base_size(resolution="540p", aspect_ratio="16:9") and pipeline.py.
    width, height = 896, 512
    cfg = d.Magi2GenerationConfig(fps=fps)
    stride, sy, sx = cfg.video_vae_stride
    require((stride, sy, sx) == (4, 16, 16) and width % sx == height % sy == 0, "VAE geometry")
    require((cfg.video_latent_channels, cfg.audio_latent_channels, cfg.time_channel_dim) == (48, 64, 64),
            "latent widths")
    require((cfg.audio_sample_rate, cfg.audio_hop_length, cfg.audio_latent_fps, cfg.time_pos_fps)
            == (44100, 1024, 43.066, 5.0), "clocks")
    length, audio = cfg.latent_lengths(seconds)
    require((length, height // sy, width // sx) == grid and audio == hops, "generated grid")
    require((cfg.decoded_frames(length), cfg.output_frames(length)) == (decoded, returned), "output frames")
    require(returned - stride < seconds * fps <= returned, "causal length")
    require(audio == math.ceil(returned * cfg.audio_sample_rate / (fps * cfg.audio_hop_length)), "hops")
    request = dict(seconds=seconds, fps=fps, width=width, height=height, resolution="540p", aspect="16:9",
                   decoded_frames=decoded, repeated_tail=cfg.tail_frames, output_frames=returned,
                   returned_seconds=returned / fps, grid=list(grid), audio_hops=audio,
                   synthetic_text_shape=[TEXT_ROWS, 5120], first_frame=False, reference_groups=[])
    ref_shapes = []
    if n == 63536:
        # references.py. 1024 squared is a bucket. 896 by 512 exactly fits the
        # area limit and the 16-pixel grid. The decoded frame count is assumed.
        require(d.REFERENCE_VIDEO_FPS == 12.5, "reference fps")
        frames = 25
        padded = frames + (1 - frames) % stride
        require(frames == 2 * d.REFERENCE_VIDEO_FPS and padded == 25, "reference duration")
        ref_shapes = [(48, 1, 1024 // sy, 1024 // sx),
                      (48, 1 + (padded - 1) // stride, height // sy, width // sx)]
        require(ref_shapes == [(48, 1, 64, 64), (48, 7, 32, 56)], "reference shapes")
        request.update(reference_groups=[{"image": 0}, {"video": 0}], image_pixels=[1024, 1024],
                       reference_video=dict(seconds=2, width=width, height=height, audio=False,
                                            fps=d.REFERENCE_VIDEO_FPS, assumed_frames=frames, padded_frames=padded))
    require(math.prod(grid) + audio + TEXT_ROWS + sum(math.prod(s[1:]) for s in ref_shapes) == n,
            "packed row count")
    request["reference_latents"] = [list(s) for s in ref_shapes]
    return cfg, grid, ref_shapes, request


def schedule(t, cfg, length):
    # sampler.py shifted_schedule and Magi2EulerSchedule.advance. No first-frame hold.
    steps = cfg.num_inference_steps
    require((steps, cfg.shift, cfg.audio_shift) == (16, 7.0, 3.0), "unsupported sampler")
    u = t.linspace(1.0, 0.0, steps + 1, dtype=t.float32, device="cpu")
    video, audio = [shift * u / (1 + (shift - 1) * u) for shift in (cfg.shift, cfg.audio_shift)]
    times = video[STEP].repeat(length)
    audio_t = float(audio[STEP])
    require(bool((times == 0.875).all()) and audio_t == 0.75, "wrong step")
    return times, audio_t, dict(index_zero_based=STEP, steps=steps, video=float(times[0]), audio=audio_t,
                                video_schedule=video.tolist(), audio_schedule=audio.tolist(),
                                static_time=0.0, first_frame_held=False)


def check_packing(d, seq, refs, n):
    """Check each modality span, the RoPE time axis and the reference latents before timing."""
    t, cfg = d.torch, seq.cfg
    frames, height, width = seq.grid
    a, v = seq.audio_rows, seq.video_rows
    ref = n == 63536
    require(seq.valid == seq.total == n and v == frames * height * width, "SP1 packing")
    require(seq.image_spans == ([dict(start=46896, latent_shape=(64, 64))] if ref else []), "image span")
    require(seq.ref_video_spans == ([dict(start=50992, latent_shape=(7, 32, 56))] if ref else []), "video span")
    require(not refs.audios and not refs.audio_parents, "unexpected reference audio")
    require(seq.text.shape == (TEXT_ROWS, 5120) and seq.text.dtype == t.bfloat16, "prompt rows")
    require(seq.static_x.shape == (n, 64) and seq.static_x.dtype == t.float32, "latent layout")
    coords, kinds = seq.coords.cpu(), seq.modality.cpu()
    require(coords.shape == (n, 10) and kinds.shape == (n,), "coordinates")
    duration = max(cfg.decoded_frames(frames) / cfg.fps, a / cfg.audio_latent_fps)
    scale = cfg.time_pos_fps

    def video_positions(count, fps, seconds):
        return [0.0] + [(1 / fps + (i + 0.5) * (seconds - 1 / fps) / (count - 1)) * scale
                        for i in range(count - 1)]

    def span(start, kind, group, shape, positions):
        count, h, w = shape
        part = slice(start, start + count * h * w)
        c = coords[part]
        require(bool((kinds[part] == kind).all()), "modality span")
        axis = t.arange(group, group + count) if kind == d.TEXT else group
        require(bool((c[:, 0] == axis).all()), "text-order axis")
        expected = t.tensor(positions, dtype=t.float32).repeat_interleave(h * w)
        require(t.allclose(c[:, 1], expected, atol=1e-5, rtol=1e-6), "RoPE times")
        meta = t.tensor(shape + ((1, 1, 1) if kind == d.TEXT else shape))
        require(bool((c[:, 4:] == meta).all()), "grid metadata")
        hw = c[:, 2:4].reshape(count, h, w, 2)
        require(bool((hw[..., 0] == t.arange(h)[:, None]).all()) and
                bool((hw[..., 1] == t.arange(w)).all()), "spatial coordinates")

    span(0, d.VIDEO, 0, seq.grid, video_positions(frames, cfg.fps, duration))
    span(v, d.AUDIO, 1, (a, 1, 1), [(i + 0.5) * duration * scale / a for i in range(a)])
    span(v + a, d.TEXT, 2, (TEXT_ROWS, 1, 1), [0.0] * TEXT_ROWS)
    if ref:
        span(46896, d.VIDEO, TEXT_ROWS + 3, (1, 64, 64), [(duration + 1) * scale])
        span(50992, d.VIDEO, TEXT_ROWS + 4, (7, 32, 56),
             [(duration + 2) * scale + offset for offset in video_positions(7, d.REFERENCE_VIDEO_FPS, 2.0)])
        for start, value in ((46896, refs.images[0]), (50992, refs.videos[0])):
            flat = value.flatten(1).T.contiguous()
            require(t.equal(seq.static_x[start:start + len(flat), :48].contiguous(), flat), "reference packing")
    return duration


def sample_factory(tp, d, model, n, row):
    cfg, grid, ref_shapes, request = geometry(d, n)
    t, a = d.torch, request["audio_hops"]
    require(model.layout.sp.world_size == 1 and model.layout.tp.world_size == 2, "parallel degrees")
    require((model.config.text_in_channels, model.config.num_streams, model.config.sinkhorn_iterations)
            == (5120, 4, 20), "model dimensions")
    require(n >= d._A3_MHC_POST_MIN_ROWS, "outside chunked path")

    def shared(shape, seed, stream, dtype):
        # Mirror sampler.py's host generators for base_video and base_audio.
        # The other stream names are private to this synthetic fixture.
        if d.dist.get_rank() == 0:
            key = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
            rng = t.Generator("cpu").manual_seed(int.from_bytes(key[:8], "little") & ((1 << 63) - 1))
            x = t.randn(shape, generator=rng, device="cpu", dtype=t.float32).to(device=d.DEVICE, dtype=dtype)
        else:
            x = t.empty(shape, device=d.DEVICE, dtype=dtype)
        return tp.broadcast(d, x)

    static_seed = d.WEIGHT_SEED + 1
    text = shared((TEXT_ROWS, 5120), static_seed, "prompt", t.bfloat16)
    refs = d.Magi2References()
    if ref_shapes:
        refs.images.append(shared(ref_shapes[0], static_seed, "image", t.float32))
        refs.videos.append(shared(ref_shapes[1], static_seed, "video", t.float32))
    seq = d.Magi2Sequence(cfg, grid=grid, audio_len=a, text=text, refs=refs, device=d.DEVICE, world_size=1)
    request["rope_clip_seconds"] = check_packing(d, seq, refs, n)
    times, audio_t, clocks = schedule(t, cfg, grid[0])
    raw = t.zeros(n, dtype=t.float32, device=d.DEVICE)
    raw[:seq.video_rows] = clocks["video"]
    raw[seq.video_rows:seq.video_rows + a] = audio_t
    time_hash = d.tensor_hash(d.sinusoidal_embedding_1d(cfg.time_channel_dim, raw))
    del raw
    extra = n - seq.video_rows - a - TEXT_ROWS
    row.update(case="native", kind="dit", t=n, width=6144, layers=1, attention="score_v2",
               latent_grid=list(grid), audio_hops=a, text_rows=TEXT_ROWS, ref_rows=extra,
               request=request, schedule=clocks, valid=seq.valid, total=seq.total,
               sequence_sizes=[seq.video_rows + extra, a, TEXT_ROWS], reference_seed=static_seed,
               local_q=32, local_kv=4, head_dim=128, local_ffn=8192, sinkhorn_iterations=20,
               image_spans=seq.image_spans, video_spans=seq.ref_video_spans,
               fixed_inputs=dict(text=d.tensor_hash(seq.text), coords=d.tensor_hash(seq.coords),
                                 modality=d.tensor_hash(seq.modality), times=d.tensor_hash(times),
                                 refs=[d.tensor_hash(x) for x in refs.images + refs.videos],
                                 expected_time_features=time_hash))

    def sample(seed):
        video = shared((1, 48, *grid), seed, "base_video", t.float32)[0]
        audio = shared((1, a, 64), seed, "base_audio", t.float32)[0]
        ids = dict(video=d.tensor_hash(video), audio=d.tensor_hash(audio))
        return (lambda: seq.forward(model, video, times, audio, audio_t)), ids

    return sample


def measure(tp, d, root, model, n, row, save):
    # Restrict the extra checks to the first two (untimed) native calls.
    # Remove the pre-hook before the original controls issue their warmups.
    original_factory, original_controls = tp.sample_factory, tp.controls

    def controls(driver, case, call):
        records = case["model_inputs"] = []

        def verify(module, inputs, kwargs):
            x, text, coords, modality, features, valid = inputs
            ctx, _, first, last = kwargs["packed_metadata"]
            require(valid == ctx.valid == n and list(ctx.sizes) == case["sequence_sizes"], "model rows")
            require(ctx.split_sizes == [n] and first == 0 and last == TEXT_ROWS, "model split")
            require(tuple(ctx.video_grid) == tuple(case["latent_grid"]) and
                    kwargs["video_rows"] == math.prod(ctx.video_grid), "model video grid")
            require(ctx.image_spans == case["image_spans"] and ctx.ref_video_spans == case["video_spans"],
                    "reference metadata")
            require(x.shape == (n, 64) and text.shape == (TEXT_ROWS, 5120) and
                    coords.shape == (n, 10) and modality.shape == (n,) and features.shape == (n, 64),
                    "wrong packed model input")
            require(all(z.device == d.DEVICE for z in (x, text, coords, modality, features)), "input device")
            observed = d.tensor_hash(features)
            require(observed == case["fixed_inputs"]["expected_time_features"], "wrong diffusion times")
            records.append(dict(times=observed, packed_x=d.tensor_hash(x)))
            if len(records) == 2:
                handle.remove()

        handle = model.register_forward_pre_hook(verify, with_kwargs=True)
        try:
            original_controls(driver, case, call)
        finally:
            handle.remove()
        require(len(records) == 2 and records[0] == records[1], "inconsistent model inputs")

    try:
        tp.sample_factory = lambda *args: sample_factory(tp, *args)
        tp.controls = controls
        tp.measure(d, root, model, n, row, save)
    finally:
        tp.controls, tp.sample_factory = original_controls, original_factory


def aggregate(tp, args, report):
    both = [json.loads((args.out / f"rank{rank}.json").read_bytes()) for rank in (0, 1)]
    require(both[0]["protocol"] == both[1]["protocol"], "experiment mismatch")
    for n, left, right in zip(args.rows, both[0]["rows"], both[1]["rows"], strict=True):
        for key in ("request", "schedule", "valid", "total", "sequence_sizes", "image_spans",
                    "video_spans", "model_inputs"):
            require(left[key] == right[key], f"rank mismatch for {n}: {key}")
        require(left["valid"] == left["total"] == n, "wrong sequence")
        require(len(left["first_pair_npy"]) == 4, "missing velocity artifacts")
    tp.aggregate(args, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", nargs="+", choices=tuple(CASES), type=int, default=list(CASES))
    parser.add_argument("--local-rank", "--local_rank", type=int)
    args = parser.parse_args()
    args.driver, args.driver_sha256 = DRIVER, DRIVER_SHA
    rank = int(os.environ["RANK"])
    require(args.local_rank in (None, rank) and len(set(args.rows)) == len(args.rows), "rank or length")
    tp = load_tp()
    tp.preflight(args, rank)
    report = dict(
        status="setup", rank=rank, backend="hccl", planned=args.rows, rows=[],
        driver_sha256=DRIVER_SHA, script_sha256=digest(Path(__file__)), tp2_sha256=TP_SHA, candidate=HEAD,
        scope="Synthetic request geometry, full-width untrained dense layer with adapters, HCCL TP2 SP1",
        protocol=dict(
            tp2_sha256=TP_SHA, candidate=HEAD, geometry_sources=SOURCES,
            pairs=12, orders=["AB", "BA"], warmup="ABBA after trace and A/A, B/B",
            timing="per arm, max over ranks before medians, event and synchronized wall",
            memory="per-rank allocated peak over live, including output, second arm holds first",
            mode="torch.no_grad, eager BF16, MAGI2_DETERMINISTIC=0, MAGI2_MHC_FUSION=0",
            forward="native dense MAGI-2, score_v2, two HCCL reductions, no vLLM engine",
            instrumentation="model input, two post calls and reduction checks during untimed trace only",
            input="rank 0 broadcasts seeded noise and synthetic prompt and reference latents",
            limits="single clock, no previous denoising, media encode, real checkpoint, decoding or quality test",
            driver_import_plan_only=8193, cases=[],
        ))
    path = args.out / f"rank{rank}.json"

    def save():
        tp.dump(path, report)

    d = None
    try:
        save()
        # native_long7 validates its single-device CLI plan at import. Select its
        # default only for import. Its CLI and build() are never called here.
        # The actual sequence is constructed and verified by sample_factory.
        d = tp.setup(argparse.Namespace(driver=DRIVER, rows=[8193]), rank, report)
        require(d.NATIVE_T == 8193 and d.UPSTREAM == BASE and d.EXPERIMENT_PATCH == PATCH, "driver identity")
        require(d.UPSTREAM_MODEL_BLOB == "78fdd7a217bc7317c4a33110460daa723f099733" and
                d.BLOBS["modeling.py"] == "6538e26ecdfbfc6434efe6e2028ad273ab1aa48c", "model versions")
        for name in ("configuration.py", "references.py", "data_proxy.py"):
            require(d.BLOBS[name] == SOURCES[name], "geometry source mismatch")
        require((d._A3_MHC_POST_MIN_ROWS, d._A3_MHC_POST_CHUNK_ROWS) == (8192, 256), "post bounds")
        report["status"] = "building"
        save()
        with d.torch.no_grad(), d.attention_mode("native"):
            tp.rendezvous(d)
            model = tp.model_and_weights(d, rank, report)
            report["status"] = "running"
            save()
            for n in args.rows:
                row = dict(t=n)
                report["rows"].append(row)
                print("Starting request geometry", rank, n, flush=True)
                measure(tp, d, args.out, model, n, row, save)
                report["protocol"]["cases"].append(dict(t=n, request=row["request"], schedule=row["schedule"]))
                print("Measured request geometry", rank, n, flush=True)
            report["status"] = "measured"
            save()
            tp.rendezvous(d)
            if rank == 0:
                aggregate(tp, args, report)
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
