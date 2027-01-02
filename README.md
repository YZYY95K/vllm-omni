# MAGI-2 reference uploads on both video endpoints

Supporting records for [vLLM-Omni #13578](https://github.com/vllm-project/vllm-omni/pull/13578). This evidence branch is separate from the four-file code change. The measurements below use a CPU loopback server with a test engine and synthetic media.

## Inspect the 81-file samples

[Sync samples](raw/host-signed-mixed-1024-81-sync.json) · [Queued samples](raw/host-signed-mixed-1024-81-async.json) · [Input sizes and hashes](raw/host-inputs.json) · [All profiles](index/rss-all.csv) · [Paired summary](index/rss-pairs.csv)

Each row is a separate request on the [published head](https://github.com/YZYY95K/vllm-omni/commit/5ea6120a59b13db32e7b17293476b414b0ccabc4). Each route ran in a fresh process with one 64×64 PNG warm-up followed by two serial requests. The 81 uploads were 51 distinct 1024×1024 PNGs, 10 two-second MP4s and 20 two-second WAVs. The encoded files totalled 1,040,370 bytes. These synthetic images compress well. Their decoded images alone can require much more memory.

| Route | Request | Baseline bytes | Observed peak bytes | Increase MiB | Timer samples | Largest gap ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sync | 1 | 1,041,252,352 | 1,259,876,352 | 208.50 | 453 | 15.78 |
| Sync | 2 | 1,040,904,192 | 1,258,909,696 | 207.91 | 339 | 10.54 |
| Queued | 1 | 1,044,021,248 | 1,261,211,648 | 207.13 | 342 | 15.89 |
| Queued | 2 | 1,043,218,432 | 1,261,228,032 | 207.91 | 334 | 12.96 |

All four requests completed. Each produced 70 groups after using image 50 as the first frame and pairing ten audio clips with the videos. The server registered 30 temporary paths per request and none remained at the end. The [base sync control](raw/host-target-mixed-1024-81-sync.json) rejected the same upload count before generation. There was no base queued RSS run. This is an observation about the cost of accepting larger requests. The workload differs between rejection and success.

The [server probe](tools/host-worker.py) reads Linux `VmRSS` in KiB and stores bytes. For each request, it collects garbage, waits 80 ms and records a fresh baseline. It samples while a separate [client](tools/host-client.py) runs. The peak includes the baseline, timed reads, engine checkpoints and the end reading. `VmHWM` is process history and is excluded. The requested timer interval was 5 ms. The first column of each sampling pair is elapsed time in milliseconds since the first timer reading for that request. Short peaks may be missed.

After collection following request 2, RSS was 55.56 MiB above the first measured baseline for sync and 55.13 MiB above it for queued. Two requests cannot establish a leak, a bound or expected concurrent use. These reads exclude client and child processes. The memory probe skips encoder preprocessing and model inference.

### Recompute the table

Run from the root of this evidence branch using a checkout that preserves LF bytes. The manifest covers the original files, CSV indexes and license.

```sh
sha256sum -c SHA256SUMS.txt
python -I -B - <<'PY'
import json
from pathlib import Path

for route in ("sync", "async"):
    data = json.loads(Path(f"raw/host-signed-mixed-1024-81-{route}.json").read_bytes())
    warm, first, second = data["requests"]
    assert data["finished"] and warm["warm"] and not first["warm"] and not second["warm"]
    for row in (first, second):
        assert row["request"]["completed"] and row["request"]["counts"] == [51, 10, 20]
        readings = [row["baseline"], row["end"]]
        readings.extend(value for _, value in row["sampling"])
        for event in row["events"]:
            readings.extend(event[key] for key in ("entry_rss", "resolved_rss", "before_output_rss"))
        peak = max(readings)
        delta = peak - row["baseline"]
        assert peak == row["peak"] and delta == row["delta"]
        assert row["samples"] == len(row["sampling"])
        print(route, row["index"] + 1, row["baseline"], peak, round(delta / 2**20, 2),
              row["samples"], row["max_gap_ms"])
    print("After GC relative to first baseline, MiB", round((second["after_gc"] - first["baseline"]) / 2**20, 2))
PY
```

## Inspect the request pairs

[Pair index](index/requests.csv) · [Base transcript](raw/target-requests.json) · [Head transcript](raw/signed-requests.json) · [Request generator](tools/request-probe.py)

Use the CSV columns `family` and `index` as the array name and zero-based offset in both JSON files. Compare the request fields, status, engine calls, grouping and decoded output. Each transcript records the imported source file hashes under `hosts`. For queued requests, a successful POST alone does not count. Check polling, completion and the retrieved MP4.

| Group | Base successes | Head successes | Pairs |
| --- | ---: | ---: | ---: |
| Main matrix, 130 per route | 106 | 152 | 260 |
| Separate file and form controls | 6 | 8 | 24 |

In the main matrix, 46 valid cases began passing. All 106 prior successes were retained and 108 cases stayed rejected. Among queued rejections, 13 moved from submission to polling and 11 moved from polling to submission. Inspect the `base` and `head` columns for the error stage. For the five labels under `native_encoders`, compare each accepted request's `calls[0].encoder_inputs` with the corresponding native record. The 28 accepted head cases are a subset of the 260.

## Replay the probes

Use separate clean vLLM-Omni checkouts with test dependencies. The Git trees in the original run were verified against these two revisions.

| Name in logs | Revision | Tree |
| --- | --- | --- |
| target | [ee5a9612](https://github.com/vllm-project/vllm-omni/commit/ee5a9612749df377fb7398dc651bd0751583324f) | `d310c94b338b34f21304b0941ab52c2bb53ff66e` |
| signed | [5ea6120a](https://github.com/YZYY95K/vllm-omni/commit/5ea6120a59b13db32e7b17293476b414b0ccabc4) | `c0268b26cfc1fd8bc0cb1d4990dce340c851017d` |

Linux x86-64, Python 3.12.3, vLLM 0.36.0+cpu, PyTorch 2.14.0+cpu, Uvicorn 0.58.0, FastAPI 0.136.3, HTTPX 0.29.0, Pillow 13.0.0, PyAV 19.2.0 and python-multipart 0.0.37. The HTTP probes use the actual FastAPI router on loopback with a test engine. The request matrix includes native grouping, preprocessing and FFmpeg. It uses inline data URLs and synthetic output. It does not measure model quality, external URL fetching or hardware performance.

Set `BASE` and `HEAD_SRC` to the absolute paths of the corresponding checkouts. Start in the evidence root. Run in a fresh temporary directory so the generated fixture manifest sits beside the client and the original results stay intact.

```sh
set -eu
: "${BASE:?set BASE}" "${HEAD_SRC:?set HEAD_SRC}"
work=$(mktemp -d)
cp tools/*.py "$work/"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_TARGET_DEVICE=cpu CUDA_VISIBLE_DEVICES=""
for arm in target signed
do
    src=$BASE
    if [ "$arm" = signed ]
    then
        src=$HEAD_SRC
    fi
    (cd "$src" && PYTHONPATH="$src" python -B "$work/request-probe.py" "$work/$arm-requests.json")
done
(cd "$BASE" && PYTHONPATH="$BASE" python -B "$work/host-fixture.py" "$work/media" "$work/host-inputs.json")
for route in sync async
do
    (cd "$HEAD_SRC" && PYTHONPATH="$HEAD_SRC" python -B "$work/host-worker.py" \
        "$work/signed-$route.json" "$work/host-client.py" "$work/media" mixed 1024 81 "$route" signed)
done
printf '%s\n' "$work"
```

The original [fixture generator](tools/host-fixture.py) produces 133 media files for the 15 profiles. See the `profile` object in each raw file for the other combinations of transport, resolution, count, route and revision. Media encodings, allocation behavior, timestamps and local job IDs can vary by run. The transcripts and four probes are byte copies of the original records. The three CSV files are derived indexes. OpenAI Codex assisted with the probes, analysis and this write-up.
