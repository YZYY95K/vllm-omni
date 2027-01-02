import io, json, base64, hashlib, tempfile, sys, time, socket, threading, traceback
from dataclasses import replace
from pathlib import Path
from importlib.metadata import version
from tests.model_executor.helpers import bootstrap_vllm_layer_custom_op_modules
bootstrap_vllm_layer_custom_op_modules()
import numpy as np, av, torch, httpx, uvicorn
from fastapi import FastAPI
from PIL import Image
from tests.entrypoints.openai_api import test_video_server as fixtures
from vllm_omni.diffusion.models.magi2 import pipeline
from vllm_omni.diffusion.models.magi2.references import build_reference_groups, split_groups
from vllm_omni.diffusion.models.magi2.configuration import MAGI2_GENERATION_CONFIG as cfg
from vllm_omni.model_extras.magi2 import get_magi2_request_video_generation_defaults as defaults
from vllm_omni.entrypoints.openai import api_server, stores
from vllm_omni.entrypoints.openai.storage import LocalStorageManager
from vllm_omni.entrypoints.openai.video.generation import helpers
from vllm_omni.entrypoints.openai.serving_video import OmniOpenAIServingVideo

result=Path(sys.argv[1])
out={"versions":{n:version(n) for n in ("torch","vllm","httpx","uvicorn","pillow","fastapi","av","python-multipart")},"hosts":[],"direct":[],"requests":[]}
def save():
    result.write_text(json.dumps(out,indent=1,ensure_ascii=True,default=str))
assert out["versions"]["vllm"]=="0.36.0+cpu" and not torch.cuda.is_available()
for path in [api_server.__file__,helpers.__file__,fixtures.__file__,pipeline.__file__]:
    p=Path(path).resolve()
    assert p.is_relative_to(Path.cwd())
    out["hosts"].append([p.relative_to(Path.cwd()).as_posix(),hashlib.sha256(p.read_bytes()).hexdigest()])
save()
m=pipeline.Magi2VideoPipeline.__new__(pipeline.Magi2VideoPipeline)
if isinstance(m,torch.nn.Module):
    torch.nn.Module.__init__(m)
m.max_seconds=30.0
m.deterministic=False
def makeapp(path):
    stores.JOB_STORE=stores.AsyncDictStore()
    stores.JOB_TASKS=stores.TaskRegistry()
    api_server.STORAGE_MANAGER=helpers.STORAGE_MANAGER=LocalStorageManager(storage_path=str(path/"storage"))
    engine=fixtures.FakeAsyncOmni()
    engine.model_class_name="Magi2VideoPipeline"
    app=FastAPI()
    app.state.api_server_count=1
    app.include_router(api_server.router)
    app.state.openai_serving_video=OmniOpenAIServingVideo.for_diffusion(diffusion_engine=engine,model_name="sand-ai/MAGI-2")
    return app,engine
created=[]
original_add=helpers.VideoRequestResources.add
def record_add(self,*paths):
    original_add(self,*paths)
    created.extend(paths)
helpers.VideoRequestResources.add=record_add
torch.set_num_threads(1)
import gc, os, subprocess, statistics
client,root,kind,width,total,mode,arm=sys.argv[2:]
manifest=json.loads(Path(client).with_name("host-inputs.json").read_text())
out["profile"]=dict(kind=kind,width=int(width),total=int(total),mode=mode,arm=arm,interval_ms=5)
def usage():
    stats={}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:","VmHWM:")):
            stats[line.split(":")[0]]=int(line.split()[1])*1024
    return stats["VmRSS"],stats["VmHWM"]
def registration():
    live={Path(p) for p in created if Path(p).is_file()}
    return {"entries":len(created),"distinct":len(set(created)),"live":len(live),
            "bytes":sum(f.stat().st_size for f in live)}
def marker(x):
    assert isinstance(x, Image.Image)
    rgb=x.getpixel((0,0))
    return [list(x.size),str(x.mode),int(rgb[0])-2]
events=[]
async def generate(prompt,request_id,sampling_params_list):
    sp=sampling_params_list[0]
    event={"entry_rss":usage()[0],"files":registration()}
    events.append(event)
    req=m._resolve_request(prompt,sp)
    event["resolved_rss"]=usage()[0]
    media=req.media
    event["images"]=[marker(x) for x in media.images]
    event["counts"]=[len(media.images),len(media.videos),len(media.audios)]
    event["first"]=media.first_frame
    groups=build_reference_groups(media.images,media.videos,media.audios,media.spec,first_frame=media.first_frame)
    _,_,_,parents,own=split_groups(groups)
    event.update(groups=len(groups),parents=list(parents),own=list(own))
    event["order"]={}
    for letter,ext,seq in [("v","mp4",media.videos),("a","wav",media.audios)]:
        hits=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in seq]
        event["order"][letter]=hits==[manifest[f"{letter}{i}.{ext}"][1] for i in range(len(seq))]
    event["before_output_rss"]=usage()[0]
    count=int(sp.num_frames or 1)
    fps=sp.fps or 25
    frames=np.zeros((count,24,32,3),dtype=np.uint8)
    audio=np.zeros((2,round(44100*count/fps)),dtype=np.float32)
    yield fixtures.MockVideoResult([frames],audios=[audio],sample_rate=44100)

def once(warm,idx):
    plan=["mixed","64","1",mode] if warm else [kind,width,total,mode]
    created.clear()
    events.clear()
    gc.collect()
    time.sleep(.08)
    samples=[]
    stop=threading.Event()
    def observe():
        while not stop.is_set():
            samples.append((time.monotonic_ns(),usage()[0]))
            stop.wait(.005)
    rss,hwm=usage()
    monitor=threading.Thread(target=observe,daemon=True)
    monitor.start()
    try:
        process=subprocess.run([sys.executable,"-B",client,str(port),root,*plan],capture_output=True,text=True,timeout=160)
        if process.returncode:
            raise RuntimeError(process.stderr[-1300:])
        resp=json.loads(process.stdout.strip().splitlines()[-1])
        for _ in range(100):
            if not registration()["live"]:break
            time.sleep(.01)
    finally:
        stop.set()
        monitor.join(5)
    end,hwm_end=usage()
    peak=max([v for _,v in samples]+[rss,end]+[ev[key] for ev in events for key in ("entry_rss","resolved_rss","before_output_rss") if key in ev])
    row=dict(index=idx,warm=warm,request=resp,events=list(events),registered=registration(),
        baseline=rss,peak=peak,end=end,delta=peak-rss,hwm_before=hwm,hwm_after=hwm_end,
        samples=len(samples),max_gap_ms=round(max([0]+[(b[0]-a[0])/1.e6 for a,b in zip(samples,samples[1:])]),2),
        sampling=[[round((stamp-samples[0][0])/1.e6,2),rss_v] for stamp,rss_v in samples])
    gc.collect()
    row["after_gc"]=usage()[0]
    out["requests"].append(row)
    save()
    print("profile",arm,plan,idx,"response",resp["http"],"observed_delta",row["delta"],flush=True)
with tempfile.TemporaryDirectory(prefix="route-matrix-") as td:
    app,engine=makeapp(Path(td))
    engine.generate=generate
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1",0))
        sock.listen(12)
        port=sock.getsockname()[1]
        s=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=port,access_log=False,log_level="warning",lifespan="off"))
        thread=threading.Thread(target=s.run,kwargs={"sockets":[sock]},daemon=True)
        thread.start()
        for _ in range(500):
            if s.started:break
            time.sleep(.01)
        assert s.started
        try:
            once(True,-1)
            for i in range(2):once(False,i)
        finally:
            s.should_exit=True
            thread.join(10)
            assert not thread.is_alive()
out["finished"]=True
save()
