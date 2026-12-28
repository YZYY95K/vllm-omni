"""Read and compare a pair of LingBot-World tiny CPU fixture runs.

All comparisons are exact. Timings and Python object identities are not compared.
The output is evidence about this fixture only. No pretrained weights are used.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import cv2
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frames(path, video):
    assert sha(path) == video["file_sha256"]
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    assert cap.get(cv2.CAP_PROP_FPS) == video["fps"] == 16
    seen = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (64, 64, 3)
            seen.append(frame)
    finally:
        cap.release()
    assert len(seen) == video["frames"] == 69
    assert len(seen) / video["fps"] == video["duration_s"]
    rgb = np.stack(seen)
    assert np.any(rgb[1:] != rgb[:-1]) and rgb.max() > rgb.min()
    return rgb


def check(a, b):
    left, right = [read(d / "manifest.json") for d in (a, b)]
    report = {}
    for key in ["revision", "tree", "working_diff_sha256", "mode"]:
        report[key] = [left.pop(key), right.pop(key)]
    assert left == right
    assert sha(a / "fixture.png") == sha(b / "fixture.png")
    rgb = cv2.cvtColor(cv2.imread(str(a / "fixture.png")), cv2.COLOR_BGR2RGB)
    assert hashlib.sha256(rgb.tobytes()).hexdigest() == left["fixture_sha256"]
    assert left["harness_sha256"] == sha(Path(__file__).with_name("lingbot_paired.py"))
    print("Pinned runs", report["revision"], "trees", report["tree"])
    print("Matching model state, VAE state, input, seed, software, host setup and harness.")
    total_frames = total_blocks = 0
    report["cases"] = []
    for source in ("script", "live", "recorded"):
        for mode in ("clean", "reuse"):
            first = None
            all_times = [[], []]
            for repeat in range(3):
                rid = f"{source}-{mode}-{repeat}"
                x, y = [read(d / (rid + ".json")) for d in (a, b)]
                videos = [frames(d / (rid + ".mp4"), r["video"]) for d, r in [(a, x), (b, y)]]
                assert np.array_equal(*videos), rid
                assert x["video"] == y["video"]
                if first is None:
                    first = x["video"]
                else:
                    assert x["video"] == first
                for i, row in enumerate([x, y]):
                    assert (
                        row["finished"]
                        and row["closed"]
                        and row["terminal"]
                        == {
                            "finished": True,
                            "request_done": True,
                            "remaining_pipeline_sessions": 0,
                            "decoder_states": 0,
                        }
                    )
                    assert len(row["blocks"]) == 6 and row["camera_source"] == source
                    assert row["reuse_last_step_kv"] == (mode == "reuse")
                    row.pop("emitted_block_ms")
                    for j, tick in enumerate(row["blocks"]):
                        assert tick["index"] == j and tick["kv_commits"] == j + 1
                        assert tick["terminal"] == (j == 5) and tick["frames"] == (9 if j == 0 else 12)
                        if source == "live":
                            assert tick["event"]["started"] == [f"move-{j}"]
                            assert tick["event"]["applied_in_block"] == j
                        assert all(tick["before_writeback"].values())
                        for phase in ["video_decode_entry", "after_post_decode"]:
                            assert tick.pop(phase) == {
                                "key": i == 0,
                                "tensor": i == 0,
                                "storage": i == 0 or source == "recorded",
                            }, (rid, i, phase)
                        retained = tick.pop("observed_camera_storage_bytes_after")
                        assert retained == (tick["camera_bytes"] if i == 0 or source == "recorded" else 0)
                        elapsed = tick.pop("cpu_block_ns")
                        assert elapsed > 0
                        if repeat > 0:
                            all_times[i].append(elapsed)
                assert x == y, rid
                total_frames += len(videos[0])
                total_blocks += len(x["blocks"])
            print(
                source,
                mode,
                "3 paired videos read back with equal pixels and pre-encode hashes",
                first["pre_encode_rgb_sha256"][:16],
            )
            stats = [
                dict(
                    instrumented_cpu_ms_median=round(statistics.median(t) / 1e6, 3),
                    max_ms=round(max(t) / 1e6, 3),
                    max_run=1 + t.index(max(t)) // 6,
                    max_block=t.index(max(t)) % 6,
                )
                for t in all_times
            ]
            report["cases"].append(
                dict(
                    source=source,
                    kv=mode,
                    representative=first,
                    diagnostic_timings=stats,
                    storage_survives_on_head=source == "recorded",
                )
            )
    assert total_frames == 1242 and total_blocks == 108
    assert len({case["representative"]["pre_encode_rgb_sha256"] for case in report["cases"]}) >= 3
    print("18 paired sessions, 108 paired blocks, 1,242 paired decoded frames, zero pixel differences.")
    print(
        "72 script/live blocks release storage before pixel decode and after the call. 36 recorded views release their reference while preserving shared storage."
    )
    print("All 36 live events per side applied in their scheduled block. Every session finished and closed.")
    report.update(
        paired_frames=total_frames,
        paired_blocks=total_blocks,
        changed_pixels=0,
        scope="Tiny random CPU fixture. First repetition warm-up. CPU intervals include instrumentation and exclude transport. No application benchmark or model quality claim.",
    )
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("head", type=Path)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    report = check(args.base, args.head)
    if args.report:
        args.report.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
