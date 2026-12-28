# LingBot-World camera input lifetime

**Generated test media.** These are 64×64 videos from a tiny, deterministically initialized CPU fixture. They look like moving noise. They measure whether the same input still produces exactly the same frames when one camera reference is released. They say nothing about the visual quality, latency or peak memory of the trained 14B model.

The comparison uses the LingBot-World pipeline, camera projection, DMD scheduler and stepwise writeback. It runs a two-layer LingBot-World transformer (101,888 parameters) with the repository's single-rank CPU attention test backend and a small Diffusers Wan VAE (220,107 parameters) with streaming temporal state. The harness uses synthetic input, a fixed text embedding, dense video KV, test loader hooks, and a test request/session owner. The values of the transformer and VAE weights are fixed across both revisions. No downloaded checkpoint, media or private dataset is included.

## Revisions

- Official base [201fa68f](https://github.com/vllm-project/vllm-omni/commit/201fa68f4e9ece43b9e5bdd78031704c07f19527)
- Candidate [a5597aa6](https://github.com/YZYY95K/vllm-omni/commit/a5597aa6883b774b810012283fca842baa1f7410)

## Inspect the runs

The `base` and `head` directories each contain the run manifest, conditioning fixture, MP4 files and session traces. Each MP4 has 69 frames at 16 fps (4.3125 seconds). Every trace contains six blocks, including the final output and session closure. Indices 0, 1 and 2 are one warm-up and two repeats. The following table links the first measured repeat.

| Camera source | KV writeback | Base | Head |
|---|---|---|---|
| script | clean | [MP4](base/script-clean-1.mp4) · [Trace](base/script-clean-1.json) | [MP4](head/script-clean-1.mp4) · [Trace](head/script-clean-1.json) |
| script | reuse | [MP4](base/script-reuse-1.mp4) · [Trace](base/script-reuse-1.json) | [MP4](head/script-reuse-1.mp4) · [Trace](head/script-reuse-1.json) |
| live | clean | [MP4](base/live-clean-1.mp4) · [Trace](base/live-clean-1.json) | [MP4](head/live-clean-1.mp4) · [Trace](head/live-clean-1.json) |
| live | reuse | [MP4](base/live-reuse-1.mp4) · [Trace](base/live-reuse-1.json) | [MP4](head/live-reuse-1.mp4) · [Trace](head/live-reuse-1.json) |
| recorded | clean | [MP4](base/recorded-clean-1.mp4) · [Trace](base/recorded-clean-1.json) | [MP4](head/recorded-clean-1.mp4) · [Trace](head/recorded-clean-1.json) |
| recorded | reuse | [MP4](base/recorded-reuse-1.mp4) · [Trace](base/recorded-reuse-1.json) | [MP4](head/recorded-reuse-1.mp4) · [Trace](head/recorded-reuse-1.json) |

## Protocol

- Device and runtime. Windows on an Intel Core i7-12700H, one CPU thread, FP32, Python 3.14.3, PyTorch 2.14.0+cpu, vLLM 0.36.0 sources, Transformers 5.25.1, Diffusers 0.36.0 and PyAV 19.1.0. Other details and state fingerprints are in both manifests.
- Input. A procedurally generated color grid, request seed 1049, model seed 131710, 64×64 pixels, one request at a time. Each latent block has three frames. Live camera events use a deterministic injected clock. No network service, wall-clock playback or accelerator is involved.
- Compare the camera, retrieval pose, KV position, latent, raw RGB, encoded file, decoded RGB, event order and terminal state across the same workload. OpenCV separately reads all frames. Reject any pixel difference. The reference and head use the same Windows import adapters.
- The storage probe uses a tensor weak reference and PyTorch's `StorageWeakRef` before writeback, at the call to pixel decode, and after `post_decode`. The probe observes storage lifetime. It cannot measure allocator peaks. Block intervals include instrumentation and exclude network and file encoding. The raw times are diagnostics only.

## Reproduction

Use a separate clean checkout of each revision, an environment with the repository test dependencies, PyAV, OpenCV and an empty external output directory per checkout. Keep the two Python scripts outside both checkouts. For each side, run the following from that repository root with its root and the matched vLLM sources on `PYTHONPATH`. Set `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `PYTHONHASHSEED=0`.

```sh
python -B /path/to/lingbot_paired.py --out /path/to/empty-output --mode full
```

To check the supplied files from this directory, or the two freshly generated output directories by path, use the verifier.

```sh
python -B verify_paired.py base head
```

No server, offload, graph capture, GPU/NPU paging, distributed execution, production image quality or performance was evaluated. OpenAI Codex helped write the harness and report and run the validation.
