import sys, io, wave, hashlib, json
from pathlib import Path
from tests.model_executor.helpers import bootstrap_vllm_layer_custom_op_modules
bootstrap_vllm_layer_custom_op_modules()
import numpy as np
from PIL import Image
from tests.entrypoints.openai_api import test_video_server as fixtures
root=Path(sys.argv[1])
root.mkdir()
def mark(n,side):
    pic=Image.new("RGB",(side,side),(n+2,42,53))
    pic.save(root/f"i{side}-{n}.png")
for side in (512,1024):
    for n in range(51): mark(n,side)
mark(0,64)
def makeclip(j):
    frames=np.zeros((16,288,512,3),dtype=np.uint8)
    for idx in range(len(frames)):
        frames[idx,:,:,0]=idx*8
        frames[idx,:,:,1]=j*8+20
        frames[idx,:,:,2]=255-idx*4
    options={"video_codec_options":{"preset":"ultrafast","threads":"1"}}
    if j==0:
        options.update(audio_waveform=np.zeros((2,64000),dtype=np.float32),audio_sample_rate=32000)
    return fixtures.mux_video_audio_bytes(frames,fps=8,**options)
def makewav(j):
    b=io.BytesIO()
    with wave.open(b,"wb") as w:
        w.setnchannels(1)
        w.setframerate(8000)
        w.setsampwidth(2)
        samples=np.zeros(16000,dtype=np.int16)
        samples[100+j]=j+1
        w.writeframes(samples.tobytes())
    return b.getvalue()
for n in range(10):
    (root/f"v{n}.mp4").write_bytes(makeclip(n))
for n in range(20):
    (root/f"a{n}.wav").write_bytes(makewav(n))
manifest={f.name:[f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest()] for f in sorted(root.iterdir())}
assert len(set(row[1] for row in manifest.values()))==len(manifest)==133
Path(sys.argv[2]).write_text(json.dumps(manifest,indent=1))
