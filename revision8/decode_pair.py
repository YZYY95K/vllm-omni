# SPDX-License-Identifier: Apache-2.0
"""CPU byte checks on synthetic last-step tensors. No trained weights or service.

python -B decode_pair.py --pairs proof/step --out proof/decode
Use a fresh output directory and a clean pinned head/ next to this script.
Optional --video-dtype bf16 also exercises the pipeline's BF16 input conversion.
"""
import argparse
import ast
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
import hashlib
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

import einops
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "head"
BASE = "03fc5b510e571e8d39646fd071e219aad431ffb5"
HEAD = "be787c7feb76b5a502dd6f97bb8d8e5548d9ad37"
PINS = {
    "turbo_vae": "fa6295b91abd7b3418ec33ed17afa0e63757eccf",
    "ear_vae": "f7ac393a7bd0f5b2f028d8219fbf3c37b35967e5",
    "pipeline": "db75d8f6dc6b6fd5fe1132cfbdec4cc7c85c01fe",
    "distributed_vae_executor": "f75d6c27353653378676d0bdd4b580aafbd2d300",
}
VIDEO = dict(latent_channels=48, out_channels=3, block_out_channels=(4, 8, 12),
             layers_per_block=(1, 1, 1, 1), spatio_temporal_scaling=(True, True, True),
             spatio_only=(True, False, False), patch_size=2, decoder_causal=False, use_unpatchify=True)
AUDIO = dict(channels=8, latent_dim=64, c_mults=(1, 2, 4, 8, 16), strides=(2, 4, 4, 4, 8))
SHAPES = {"video": (48, 7, 32, 56), "audio": (87, 64)}
SEED = 771923


def need(ok, why):
    if not ok:
        raise ValueError(why)


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(name, report, **env):
    prefix = "distributed/autoencoders" if name == "distributed_vae_executor" else "models/magi2"
    rel = f"vllm_omni/diffusion/{prefix}/{name}.py"
    path = REPO / rel
    data = path.read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    need(blob == PINS[name] == git("rev-parse", HEAD + ":" + rel), "wrong source " + name)
    need(blob == git("rev-parse", BASE + ":" + rel), "different base decoder " + name)
    report["sources"][rel] = dict(blob=blob, sha256=sha(data))
    tree = ast.parse(data, str(path))
    if name == "distributed_vae_executor":
        keep = {"GridSpec", "TileTask", "DistributedOperator", "DistributedVaeMixin"}
        tree.body = [n for n in tree.body if
                     (isinstance(n, ast.ImportFrom) and n.module == "__future__") or
                     (isinstance(n, ast.ClassDef) and n.name in keep)]
    elif name == "pipeline":
        methods = next(n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Magi2VideoPipeline")
        tree.body = [n for n in tree.body if
                     (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_DECODE_CHUNK") or
                     (isinstance(n, ast.FunctionDef) and n.name == "_video_to_host")]
        tree.body += [n for n in methods if isinstance(n, ast.FunctionDef)
                      and n.name in {"_decode_audio", "_decode_video"}]
    else:
        omitted = {"vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor",
                   "safetensors.torch", "vllm.logger", "vllm.utils.torch_utils", "vllm_omni.platforms"}
        tree.body = [n for n in tree.body if not
                     (isinstance(n, ast.ImportFrom) and (n.module in omitted or n.level))]
    mod = ModuleType("_synthetic_" + name)
    sys.modules[mod.__name__] = mod
    vars(mod).update(torch=torch, np=np, **env)
    exec(compile(tree, str(path), "exec", dont_inherit=True), vars(mod))
    return mod


def build(report, dtype):
    ex = load("distributed_vae_executor", report, dataclass=dataclass, field=field)
    video = load("turbo_vae", report, GridSpec=ex.GridSpec, TileTask=ex.TileTask,
                 DistributedOperator=ex.DistributedOperator, DistributedVaeMixin=ex.DistributedVaeMixin)
    audio = load("ear_vae", report, init_logger=logging.getLogger)
    pipe = load("pipeline", report, ExitStack=ExitStack, nullcontext=nullcontext,
                execution_offload_facts=lambda _: SimpleNamespace(pin_memory=False))
    need(pipe._DECODE_CHUNK == 16, "unexpected RGB conversion")
    def checked_pack(x, **kwargs):
        need(torch.isfinite(x).all().item(), "nonfinite video")
        return pack(x, **kwargs)

    pack = pipe._video_to_host
    pipe._video_to_host = checked_pack
    torch.random.default_generator.manual_seed(SEED)
    v = object.__new__(video.Magi2TurboVAEDecoder)
    torch.nn.Module.__init__(v)
    v.z_dim, v.first_chunk_size, v.step_size = 48, 3, 2
    v.temporal_compression_ratio, v.spatial_compression_ratio = 4, 16
    v.decoder = video._TurboDecoder3d(**VIDEO).to(dtype)
    v.register_buffer("latent_mean", torch.tensor(video._WAN22_LATENT_MEAN))
    v.register_buffer("latent_std", torch.tensor(video._WAN22_LATENT_STD))
    v.register_buffer("latent_inv_std", None)
    a = object.__new__(audio.Magi2EarVAE)
    torch.nn.Module.__init__(a)
    a.vae = audio.EAR_VAE(**AUDIO)
    a.register_buffer("latent_mean", torch.linspace(-0.02, 0.02, 64).view(1, 64, 1))
    a.register_buffer("latent_std", torch.linspace(0.9, 1.1, 64).view(1, 64, 1))
    a.eval().requires_grad_(False)
    v.eval().requires_grad_(False)
    ctx = SimpleNamespace(_is_output_rank=True, _distributed_video_decode=False, device_str="cpu",
                          _component_on_device=nullcontext, video_decoder=v, video_decoder_name="turbo",
                          audio_vae=a, od_config=None)
    return ctx, pipe


def weights(ctx):
    sums = {}
    for name, module in (("audio", ctx.audio_vae), ("video", ctx.video_decoder)):
        h = hashlib.sha256()
        for k, x in sorted(module.state_dict().items()):
            h.update(f"{k} {tuple(x.shape)} {x.dtype}\n".encode())
            h.update(x.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        sums[name] = dict(params=sum(x.numel() for x in module.parameters()), sha256=h.hexdigest())
    return sums


@torch.inference_mode()
def decode(ctx, pipe, pair, dtype):
    video = torch.from_numpy(pair["video"])
    audio = torch.from_numpy(pair["audio"])
    if dtype == torch.bfloat16:
        rgb = pipe._decode_video(ctx, video, tail=0)
    else:
        out = ctx.video_decoder.decode(video[None])[0]
        rgb = pipe._video_to_host(out, pin_memory=False, tail=0)
    pcm = np.ascontiguousarray(pipe._decode_audio(ctx, audio))
    need(rgb.shape == (25, 512, 896, 3) and rgb.dtype == np.uint8, "RGB layout")
    need(pcm.shape == (89088, 2) and pcm.dtype == np.float32 and np.isfinite(pcm).all(), "PCM layout")
    need((rgb[0] != rgb[-1]).any() and (pcm[:, 0] != pcm[:, 1]).any(), "degenerate outputs")
    pcm16 = np.rint(np.clip(pcm * 32768.0, -32768, 32767)).astype("<i2")
    return {"rgb": rgb, "pcm-f32": pcm, "pcm-s16": pcm16}


def raw(x):
    return x.reshape(-1).view(np.uint8)


def describe(x):
    return dict(dtype=x.dtype.str, shape=x.shape, bytes=x.nbytes, sha256=sha(raw(x)),
                minimum=float(x.min()), maximum=float(x.max()))


def delta(a, b):
    need(a.dtype == b.dtype and a.shape == b.shape, "incompatible arrays")
    return int(np.count_nonzero(raw(a) != raw(b)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--video-dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--sensitivity", action="store_true")
    args = p.parse_args()
    need(1 <= args.threads <= 16 and sys.byteorder == "little", "CPU settings")
    need(git("rev-parse", "HEAD") == HEAD and git("rev-parse", "HEAD^") == "d7772b0b182ecf1b31dea7aac290d1748bb3d6fa" and git("rev-parse", "HEAD^^") == BASE, "expected git pair")
    need(not git("status", "--porcelain", "--untracked-files=no"), "modified checkout")
    need(not any(args.out.resolve().is_relative_to(d.resolve()) for d in (REPO, ROOT / "base", args.pairs)),
         "use a separate output directory")
    need(not torch.distributed.is_initialized(), "single CPU process required")
    args.out.mkdir(parents=True, exist_ok=False)
    dtype = torch.bfloat16 if args.video_dtype == "bf16" else torch.float32
    torch.set_num_interop_threads(1)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    report = dict(
        status="starting", base=BASE, head=HEAD, driver=sha(Path(__file__).read_bytes()), sources={},
        scope="Shared untrained CPU decoders on synthetic last-step latent pairs. No checkpoint, service or quality test.",
        adapters=["AST loads the pinned classes and pipeline packing functions, omitting unused service and loader imports.",
                  "Bypass checkpoint constructors. Narrow random widths, synthetic audio stats, CPU SDPA.",
                  "Single output rank, no staging, no pinning. FP32 video mode replaces BF16 video input and convolutions.",
                  "Stereo float32 is the raw pipeline output. PCM16 is an additional round-and-clamp diagnostic."],
        env=dict(torch=str(torch.__version__), numpy=np.__version__, einops=einops.__version__,
                 python=platform.python_version(), arch=platform.machine(), threads=args.threads),
        seed=SEED, video_dtype=str(dtype), video_config=VIDEO, audio_config=AUDIO,
        audio_stats="Per-channel linear ramps. Mean -0.02 to 0.02, std 0.9 to 1.1.",
        pipeline_fields=dict(extracted=["_video_to_host", "_decode_audio", "_decode_video"],
                             uses_pipeline_video_wrapper=(dtype == torch.bfloat16)),
        temporal=dict(first=3, step=2, tail=0, fps=12.5, frames=25, hz=44100, samples=89088,
                      excess_samples=888, trimmed=False), arms={})
    start = time.monotonic()
    ctx, pipe = build(report, dtype)
    report["weights"] = weights(ctx)
    runs = {}
    for arm in "AB":
        pair, files = {}, {}
        for name, shape in SHAPES.items():
            src = args.pairs / f"{arm}-{name}.npy"
            x = np.load(src, allow_pickle=False)
            need(x.dtype == np.float32 and x.shape == shape and np.isfinite(x).all(), "bad input " + name)
            pair[name] = np.ascontiguousarray(x)
            files[name] = dict(file=src.name, file_sha256=sha(src.read_bytes()), **describe(pair[name]))
        outputs = decode(ctx, pipe, pair, dtype)
        for name, x in outputs.items():
            dst = args.out / f"{arm}-{name}.npy"
            np.save(dst, x, allow_pickle=False)
            need(delta(x, np.load(dst, allow_pickle=False)) == 0, "saved output differs")
            files[name] = dict(file=dst.name, file_sha256=sha(dst.read_bytes()), **describe(x))
        need(all(sha(raw(x)) == files[k]["sha256"] for k, x in pair.items()), "mutated input")
        need(weights(ctx) == report["weights"], "decoder weights changed")
        runs[arm] = {**pair, **outputs}
        report["arms"][arm] = files
        print("Decoded", arm, flush=True)
    diffs = {k: delta(x, runs["B"][k]) for k, x in runs["A"].items()}
    report["different_bytes"] = diffs
    if args.sensitivity:
        flipped = {k: -runs["A"][k] for k in SHAPES}
        control = decode(ctx, pipe, flipped, dtype)
        report["negative_control_bytes_changed"] = {k: delta(x, runs["A"][k]) for k, x in control.items()}
        need(all(report["negative_control_bytes_changed"].values()), "control did not respond to sign inversion")
    report["status"] = "exact" if not any(diffs.values()) else "different"
    report["seconds"] = time.monotonic() - start
    (args.out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["status"], diffs, flush=True)
    need(report["status"] == "exact", "pair mismatch")


if __name__ == "__main__":
    main()
