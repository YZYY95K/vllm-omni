"""Offline CPU integration fixture for LingBot-World stepwise camera lifetime.

Run with the repository root as cwd and the pinned root ahead of dependencies
on PYTHONPATH. No checkpoint download. The tiny untrained network and decoded
videos test state transitions and output equality, never model quality.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch
import weakref

import av
import numpy as np
from PIL import Image
import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef
import transformers
import diffusers
import vllm
import vllm_omni

assert Path(vllm.__file__).is_file()
assert Path(vllm_omni.__file__).resolve().parent == Path.cwd() / "vllm_omni"
if sys.platform == "win32":
    real_cdll = ctypes.CDLL

    def windows_libc(name, *args, **kwargs):
        return real_cdll("ucrtbase.dll" if name is None else name, *args, **kwargs)

    with patch.object(ctypes, "CDLL", windows_libc):
        import vllm.utils.extensible_tensor
    for i, flag in enumerate(("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK")):
        if not hasattr(os, flag):
            setattr(os, flag, 1 << (48 + i))

from diffusers import AutoencoderKLWan
from tests.diffusion.models.lingbot_world import test_pipeline_lingbot_world as native
from tests.diffusion.models.lingbot_world import test_lingbot_world_attention as cpu_backend
from vllm_omni.diffusion.models.lingbot_world import camera
from vllm_omni.diffusion.interaction.coordinator import InteractionCoordinator

SEED = 1049
MODEL_SEED = 131710
DIM = 64
FPS = 16
TCONF = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=16,
    in_channels=36,
    out_channels=16,
    text_dim=8,
    freq_dim=16,
    ffn_dim=64,
    num_layers=2,
    cross_attn_norm=True,
    eps=1e-6,
    rope_max_seq_len=128,
    sink_size=3,
    num_frames_per_block=3,
    sliding_window_num_frames=9,
    local_attn_size=-1,
)
VCONF = dict(
    base_dim=8,
    decoder_base_dim=8,
    z_dim=16,
    dim_mult=[1, 2, 2, 2],
    num_res_blocks=1,
    temperal_downsample=[False, True, True],
    dropout=0.0,
)


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def digest(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().contiguous().numpy()
    return hashlib.sha256(x.tobytes()).hexdigest()


def model_digest(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def input_image():
    y, x = np.indices((DIM, DIM))
    rgb = np.stack([x * 255 // (DIM - 1), y * 255 // (DIM - 1), 128 + 64 * ((x // 8 + y // 8) % 2)], axis=-1)
    return Image.fromarray(rgb.astype("uint8"))


def build_components():
    mod = cpu_backend._load_module()
    torch.manual_seed(MODEL_SEED)
    transformer = mod.CausalLingBotWorldTransformer3DModel(**TCONF).eval()
    # Some checkpoint-facing layers allocate uninitialized parameters.
    # Reinitialize every trainable value explicitly, including those layers.
    rng = torch.Generator().manual_seed(MODEL_SEED + 1)
    for key, p in sorted(transformer.named_parameters()):
        if p.dim() >= 2:
            p.normal_(0, 0.055, generator=rng)
        elif key.endswith("bias"):
            p.zero_()
        else:
            p.fill_(1)
    torch.manual_seed(MODEL_SEED + 2)
    vae = AutoencoderKLWan(**VCONF).eval()
    return transformer, vae


class DirectState(native._FakeARState):
    """Exercise actual dense attention with the test runner's text KV scope."""

    def __init__(self, rid, tr):
        super().__init__(rid)
        self.direct = tr.allocate_cache(
            batch_size=1,
            latent_height=DIM // 8,
            latent_width=DIM // 8,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    def get_kv_caches(self, branch, *, seq_len, commit_current):
        assert seq_len == 3 * (DIM // 16) ** 2
        return self.direct.self_attention


def activate(pipe, state, index):
    event = f"move-{index}"
    at = 100.0 + 0.75 * index
    coord = pipe._interaction_coordinator
    tx = 0.0125 * (1 + index % 3)
    payload = {"mode": "velocity", "data": {"translation": [tx, 0.0, 0.05], "rotation": [0.0, 0.0, 0.0, 1.0]}}
    coord.enqueue(
        state, modality="camera", event_id=event, received_at=at - 0.25, payload=payload, transition_chunks=None
    )
    media = pipe.peek_chunk_media(state)
    meta = coord.apply_at_chunk_boundary(
        state,
        boundary_at=at,
        chunk_index=index,
        fps=media.fps,
        num_media_frames=media.num_media_frames,
        num_latent_frames=media.num_latent_frames,
    )
    assert meta.started_event_ids == [event]
    state.interaction_chunk_metadata = meta
    return {
        "event_id": event,
        "injected_at": at - 0.25,
        "boundary_at": at,
        "applied_in_block": index,
        "started": meta.started_event_ids,
        "payload": payload,
    }


def snapshot(req, ref, storage):
    return {"key": "camera" in req.extra, "tensor": ref() is not None, "storage": not storage.expired()}


def save_video(path, rgb):
    with av.open(str(path), "w") as f:
        stream = f.add_stream("libx264", rate=FPS)
        stream.cctx.width = stream.cctx.height = DIM
        stream.cctx.pix_fmt = "yuv420p"
        stream.cctx.options = {"crf": "12", "preset": "veryfast", "threads": "1"}
        for frame in rgb:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                f.mux(packet)
        for packet in stream.encode():
            f.mux(packet)
    with av.open(str(path)) as f:
        stream = f.streams.video[0]
        assert float(stream.average_rate) == FPS and int(stream.frames) == len(rgb)
        frames = np.stack([x.to_ndarray(format="rgb24") for x in f.decode(video=0)])
    assert frames.shape == rgb.shape and np.any(frames[1:] != frames[:-1])
    return dict(
        frames=len(frames),
        fps=FPS,
        duration_s=len(frames) / FPS,
        file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        readback_rgb_sha256=digest(frames),
        pre_encode_rgb_sha256=digest(rgb),
    )


def run(out, tr, vae, chunks, source, reuse, repeat):
    mode = source + ("-reuse" if reuse else "-clean")
    rid = mode + "-" + str(repeat)
    frame_count = chunks * 12 - 3
    cfg = native._od_config()
    cfg.model_config.update(
        {"ar_diffusion_height": DIM, "ar_diffusion_width": DIM, "lingbot_reuse_last_step_kv": reuse}
    )
    cfg.model_class_name = "LingBotWorldCausalDMDPipeline"
    pipe = native._pipeline(native._load_pipeline_module(), transformer=tr, od_config=cfg)
    pipe.vae = vae
    pipe._ar_height = pipe._ar_width = DIM
    assert pipe._streaming_decoder() is not None
    script = tuple((("w",), ("a",) if i % 2 == 0 else ("d",), ()) for i in range(chunks))
    st = native._stepwise_state(request_id=rid, num_frames=frame_count, script=script, seed=SEED)
    st.sampling.height = st.sampling.width = DIM
    st.sampling.output_type = "np"
    st.sampling.fps = float(FPS)
    st.prompt = native._prompt(images=input_image())
    if source == "live":
        st.sampling.extra_args = {}
        pipe._interaction_coordinator = InteractionCoordinator.build(pipe, cfg)
    elif source == "recorded":
        time = torch.arange(frame_count, dtype=torch.float32)
        poses = torch.eye(4).repeat(frame_count, 1, 1)
        poses[:, 0, 3] = torch.sin(time / 8) * 0.3
        poses[:, 2, 3] = time * 0.05
        intrinsics = torch.tensor([[80.0, 80.0, DIM / 2, DIM / 2]]).repeat(frame_count, 1)
        st.sampling.extra_args = {"_lingbot_camera_trajectory": camera.CameraTrajectory(poses, intrinsics)}
    owner = DirectState(rid, tr)
    rows = []
    rgb = []
    entries = []
    orig = pipe._decode_chunk_to_pixels

    def entry(*args, **kwargs):
        entries.append(snapshot(st, ref, storage))
        return orig(*args, **kwargs)

    pipe._decode_chunk_to_pixels = entry
    with pipe.bind_ar_diffusion_state(rid, owner):
        pipe.prepare_encode(st)
        assert pipe._dmd_blocks.transformer is tr
        for index in range(chunks):
            t0 = perf_counter_ns()
            event = (
                activate(pipe, st, index)
                if source == "live"
                else ({"script": script[index]} if source == "script" else {"recorded_frame": index * 3})
            )
            pipe.prepare_next_chunk(st)
            folded = st.extra["camera"]
            ref = weakref.ref(folded)
            storage = StorageWeakRef(folded.untyped_storage())
            size = folded.untyped_storage().nbytes()
            identity = digest(folded)
            del folded
            for _ in range(4):
                flow = pipe.denoise_step(None, states=[st])
                pipe.step_scheduler(st, flow)
                del flow
            assert st.chunk_denoise_completed
            before = snapshot(st, ref, storage)
            assert all(before.values())
            result = pipe.post_decode(st)
            elapsed = perf_counter_ns() - t0
            after = snapshot(st, ref, storage)
            assert result.finished == (index == chunks - 1)
            assert len(entries) == index + 1 and len(owner.commits) == index + 1
            pix = result.output["payload"]["video"]
            assert pix.shape == (9 if index == 0 else 12, DIM, DIM, 3) and pix.dtype == np.uint8, pix.shape
            assert torch.isfinite(st.latents).all()
            rgb.append(pix.copy())
            view_live_bytes = size if after["storage"] else 0
            rows.append(
                dict(
                    index=index,
                    event=event,
                    before_writeback=before,
                    video_decode_entry=entries[-1],
                    observed_camera_storage_bytes_after=view_live_bytes,
                    after_post_decode=after,
                    camera_bytes=size,
                    camera_sha256=identity,
                    latent_sha256=digest(st.latents),
                    retrieval_sha256=digest(st.extra["retrieval_pose"]),
                    kv_commits=len(owner.commits),
                    kv_end=[int(c.absolute_end) for c in owner.direct.self_attention],
                    rgb_sha256=digest(pix),
                    frames=len(pix),
                    terminal=bool(result.finished),
                    cpu_block_ns=elapsed,
                )
            )
            for layer in tr.modules():
                if isinstance(getattr(layer, "calls", None), list):
                    layer.calls.clear()
    assert st.request_denoise_completed and owner.commits == ["main"] * chunks
    pipe.close_ar_diffusion_session(rid)
    assert not pipe._ar_sessions and not pipe._streaming_decode_states
    del pipe._decode_chunk_to_pixels
    full = np.concatenate(rgb, axis=0)
    assert full.shape == (frame_count, DIM, DIM, 3)
    vid = save_video(out / (rid + ".mp4"), full)
    details = dict(
        session=rid,
        camera_source=source,
        reuse_last_step_kv=reuse,
        repeat=repeat,
        blocks=rows,
        finished=True,
        closed=True,
        video=vid,
        events=["encode", "prepare", "denoise x4", "commit", "decode", "finished", "close"],
        emitted_block_ms=[round(r["cpu_block_ns"] / 1e6, 3) for r in rows],
        timing_scope="CPU instrumented block, includes camera digest and observation; no encoding, no network",
        terminal={
            "finished": bool(result.finished),
            "request_done": bool(st.request_denoise_completed),
            "remaining_pipeline_sessions": len(pipe._ar_sessions),
            "decoder_states": len(pipe._streaming_decode_states),
        },
    )
    dump(out / (rid + ".json"), details)
    print(rid, vid["frames"], vid["pre_encode_rgb_sha256"][:16], rows[-1]["after_post_decode"], flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "full", "preview"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    out = opt.out
    revision = git("rev-parse", "HEAD")
    tree = git("rev-parse", "HEAD^{tree}")
    patch_bytes = subprocess.check_output(["git", "diff", "--binary", "--full-index", "HEAD"])
    if opt.mode == "full":
        assert not git("status", "--porcelain") and not patch_bytes
    if opt.mode == "preview":
        assert (
            hashlib.sha256(patch_bytes).hexdigest()
            == "c1c9a3f5c8847d42ae9d1b4a10fe847d5b1e4cb51378f3ff18052e20b6676960"
        )
        tree = "preview"
    print(revision, torch.__version__, diffusers.__version__, av.__version__, flush=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    tr, vae = build_components()
    print(
        "Ready", sum(p.numel() for p in tr.parameters()), sum(p.numel() for p in vae.parameters()), flush=True
    )
    image = input_image()
    image.save(out / "fixture.png")
    info = dict(
        revision=revision,
        tree=tree,
        working_diff_sha256=hashlib.sha256(patch_bytes).hexdigest(),
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seed=SEED,
        model_seed=MODEL_SEED,
        dtype="fp32",
        threads=1,
        resolution=[DIM, DIM],
        fps=FPS,
        batch_size=1,
        first_repetition="warm-up",
        transformer=TCONF,
        vae=VCONF,
        transformer_sha256=model_digest(tr),
        vae_sha256=model_digest(vae),
        fixture_sha256=digest(np.asarray(image)),
        prompt="move through the room",
        text="fixed unit embedding (1,512,8)",
        weights="deterministic untrained, no external checkpoint",
        backend="repository CPU attention fixture, dense KV",
        serving="in-process stepwise, no server or accelerator",
        python=platform.python_version(),
        torch=torch.__version__,
        vllm_source="0.36.0",
        transformers=transformers.__version__,
        diffusers=diffusers.__version__,
        av=av.__version__,
        cpu=platform.processor(),
        platform=platform.system(),
        mode=opt.mode,
    )
    dump(out / "manifest.json", info)
    with pytest.MonkeyPatch.context() as mp:
        native._stub_pipeline_dependencies.__wrapped__(mp)
        mp.setattr(
            native.lingbot_pipeline, "interpolate_camera_trajectory", camera.interpolate_camera_trajectory
        )
        mp.setattr(native.lingbot_pipeline, "build_plucker_embedding", camera.build_plucker_embedding)
        if opt.mode == "smoke":
            run(out, tr, vae, 2, "script", False, 0)
            run(out, tr, vae, 2, "live", True, 0)
        else:
            for source in ("script", "live", "recorded"):
                for reuse in (False, True):
                    for repeat in range(3):
                        run(out, tr, vae, 6, source, reuse, repeat)
    assert model_digest(tr) == info["transformer_sha256"] and model_digest(vae) == info["vae_sha256"]
    print("Done", opt.mode, flush=True)


if __name__ == "__main__":
    main()
