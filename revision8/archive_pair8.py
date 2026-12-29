# SPDX-License-Identifier: Apache-2.0
"""Mux and decode the untrained numerical fixtures. No scaling, resampling, padding, or trimming.

This is an archival conversion outside all measurements. The model is random.
Open muted. Light patterns and noise are arbitrary. These are not quality samples.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def sha(b):
    return hashlib.sha256(b).hexdigest()


def need(v, reason):
    if not v:
        raise RuntimeError(reason)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("decode", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ffmpeg", default="ffmpeg")
    a = p.parse_args()
    src = json.loads((a.decode/"result.json").read_bytes())
    need(src["base"] == "03fc5b510e571e8d39646fd071e219aad431ffb5" and src["head"] == "be787c7feb76b5a502dd6f97bb8d8e5548d9ad37", "pair")
    need(src["status"] == "exact" and not any(src["different_bytes"].values()), "decoder comparison")
    need(src["temporal"]["frames"] == 25 and src["temporal"]["fps"] == 12.5, "picture clock")
    need(src["temporal"]["hz"] == 44100 and src["temporal"]["samples"] == 89088, "sound clock")
    a.out.mkdir(parents=True,exist_ok=False)
    v = subprocess.check_output([a.ffmpeg,"-version"],text=True,timeout=20).splitlines()[0]
    rec = dict(base=src["base"],head=src["head"],source_report=sha((a.decode/"result.json").read_bytes()),
               packaging_script=sha(Path(__file__).read_bytes()),ffmpeg=v,codec=["FFV1","pcm_f32le"],
               scope="Synthetic features, three random transformer blocks, narrow random decoders, no original media.",
               caution="Keep muted. These are diagnostic patterns and random stereo noise.",
               temporal=src["temporal"],start_seconds=0,video_seconds=2.0,audio_seconds=89088/44100,
               audio_tail_seconds=888/44100,audio_tail_samples=888,arms={})
    F = [a.ffmpeg,"-hide_banner","-loglevel","error","-nostdin","-xerror","-threads","2"]
    def run(*args):
        return subprocess.check_output(F+list(map(str,args)),timeout=185)
    def raw(k, name, dt, shape):
        row = src["arms"][k][name]
        path = a.decode/(k+"-"+name+".npy")
        need(path.name == row["file"] and sha(path.read_bytes()) == row["file_sha256"],"file "+name)
        arr = np.load(path,allow_pickle=False)
        need(arr.shape == shape and arr.dtype == np.dtype(dt) and np.isfinite(arr).all(),"layout "+name)
        data = arr.tobytes(order="C")
        need(sha(data) == row["sha256"],"array "+name)
        return data
    for k in "AB":
        rgb = raw(k,"rgb","u1",(25,512,896,3))
        pcm = raw(k,"pcm-f32","<f4",(89088,2))
        dst = a.out/(k+"-diagnostic.mkv")
        with tempfile.TemporaryDirectory() as tmp:
            vid = Path(tmp)/"input.rgb"
            aud = Path(tmp)/"input.f32le"
            vid.write_bytes(rgb)
            aud.write_bytes(pcm)
            run("-f","rawvideo","-video_size","896x512","-framerate","25/2","-pixel_format","rgb24","-i",vid,
                "-f","f32le","-ar","44100","-ac","2","-i",aud,"-map","0:v:0","-map","1:a:0",
                "-map_metadata","-1","-c:v","ffv1","-level","3","-g","1","-pix_fmt","bgr0","-threads:v","4",
                "-c:a","pcm_f32le","-fflags","+bitexact","-flags:v","+bitexact","-flags:a","+bitexact",
                "-metadata","title=Untrained MAGI-2 numerical fixture - mute before playing","-n",dst)
        out = run("-i",dst,"-map","0:v:0","-vsync","0","-pix_fmt","rgb24","-f","rawvideo","pipe:1")
        stereo = run("-i",dst,"-map","0:a:0","-c:a","pcm_f32le","-f","f32le","pipe:1")
        need(out == rgb and stereo == pcm, "archive must decode to original array bytes")
        # Check PTS independently of the muxing arguments. Matroska uses a 1 ms clock.
        def timecodes(channel):
            s=run("-i",dst,"-map","0:"+channel+":0","-c","copy","-f","framecrc","pipe:1").decode()
            lines=[i for i in s.splitlines() if i and not i.startswith("#")]
            base, = [i.split()[-1] for i in s.splitlines() if i.startswith("#tb")]
            num,den = map(int,base.split("/"))
            return [(int(t[2])*num/den,int(t[4])) for t in (l.split(",") for l in lines)]
        vpts,apts=timecodes("v"),timecodes("a")
        need(len(vpts)==25 and len(apts)>0,"missing packets")
        need(all(abs(pts-i*2/25)<=0.0005 for i,(pts,n) in enumerate(vpts)),"video PTS")
        seen=0
        drifts=[]
        for pts,length in apts:
            need(length%8==0,"float32 stereo")
            drifts.append(abs(pts-seen/44100))
            seen+=length//8
        need(seen==89088 and max(drifts)<=0.000501 and apts[0][0]==0,"audio PTS")
        rec["arms"][k]=dict(file=dst.name,bytes=dst.stat().st_size,sha256=sha(dst.read_bytes()),
                            raw_rgb=sha(out),raw_pcm=sha(stereo),frames=len(vpts),samples=seen,
                            first_video_pts=vpts[0][0],last_video_pts=vpts[-1][0],first_pcm_pts=apts[0][0],
                            max_audio_packet_error_seconds=max(drifts),audio_packets=len(apts))
        print(k,rec["arms"][k],flush=True)
    need(all(rec["arms"]["A"][k]==rec["arms"]["B"][k] for k in ("raw_rgb","raw_pcm")),"A/B")
    rec["container_bytes_equal"]=rec["arms"]["A"]["sha256"]==rec["arms"]["B"]["sha256"]
    (a.out/"alignment.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
