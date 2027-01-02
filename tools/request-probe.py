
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
def mkpic(i):
    f=io.BytesIO()
    Image.new("RGB",(48,32),(i+2,42,53)).save(f,"PNG")
    return f.getvalue()
pics=[mkpic(i) for i in range(52)]
out["images"]=[hashlib.sha256(b).hexdigest() for b in pics]
def ix(i):
    if isinstance(i,(str,Path)):
        with Image.open(i) as image:return ix(image)
    return i.convert("RGB").getpixel((0,0))[0]-2
def collect(media,p):
    p["order"]=[ix(i) for i in media.images]
    p["first"]=media.first_frame
    p["videos"]=len(media.videos)
    p["audios"]=len(media.audios)
    p["audio_sources"]=[lookup(f) for f in media.audios]
    p["video_sources"]=[lookup(f) for f in media.videos]
    groups=build_reference_groups(media.images,media.videos,media.audios,media.spec,first_frame=media.first_frame)
    _,_,_,parents,own=split_groups(groups)
    p["parents"]=parents
    p["own_track"]=own
    p["groups"]=[ix(g["image"]) if "image" in g else {k:lookup(v) if k in ("video","audio") else v for k,v in g.items()} for g in groups]
def err(e):return type(e).__name__+": "+str(e)[:420]
def descr(c):
    return {k:c.get(k) for k in ("status","error","seconds","fps","num_frames","size","duration_s") if k in c}
def decode(b):
    with av.open(io.BytesIO(b)) as v:
        s=v.streams.video[0]
        d={"fps":float(s.average_rate),"frames":s.frames,"seconds":float(s.duration*s.time_base),
           "audio":v.streams.audio[0].codec_context.sample_rate if v.streams.audio else None,
           "decoded":len(list(v.decode(video=0))),"sha256":hashlib.sha256(b).hexdigest()}
    return d
def direct(n,flags):
    row=dict(n=n,flags=flags)
    try:
        media=pipeline._resolve_media({"image":[Image.open(io.BytesIO(b)).convert("RGB") for b in pics[:n]]},flags)
        collect(media,row)
    except Exception as e:row["error"]=err(e)
    out["direct"].append(row)
refs=[(1,{}),(12,{}),(13,{}),(13,{"first_frame":0}),
      (13,{"first_frame":6,"reference_groups":[{"image":k} for k in reversed(range(13)) if k!=6]}),
      (50,{}),(51,{}),(51,{"first_frame":0}),(52,{"first_frame":0}),(1,{"first_frame":False}),
      (51,{"first_frame":True}),(51,{"first_frame":False}),(51,{"first_frame":50}),
      (51,{"first_frame":51}),(51,{"first_frame":-1})]
for n,f in refs:direct(n,f)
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
def uris(kind,mime,parts):
    return json.dumps([{kind+"_url":"data:"+mime+";base64,"+base64.b64encode(v).decode()} for v in parts])

from types import SimpleNamespace
from contextlib import nullcontext
torch.set_num_threads(1)

def bind_actual_inputs(req,call):
    # Stop at the actual encoder inputs. Stubs provide digest tensors rather than model latents.
    images, tracks, prompts = [], [], []
    def serialize(t):
        return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
    def checksum(d):
        return torch.tensor(list(bytes.fromhex(d)),dtype=torch.float32)
    def picture(pixels, *, use_sample):
        assert use_sample is False and pixels.dtype==torch.float32 and pixels.ndim==5 and pixels.shape[:2]==(1,3)
        key=serialize(pixels)
        images.append([list(pixels.shape),key])
        return checksum(key)[None]
    def sound(signal):
        assert signal.dtype==torch.float32 and signal.ndim==2 and signal.shape[0]==2 and signal.shape[1]>=87000
        key=serialize(signal)
        tracks.append([list(signal.shape),key])
        return checksum(key)
    def caption(prompt,groups):
        exposed=[ix(g["image"]) if "image" in g else {k:lookup(v) if k in ("video","audio") else v for k,v in g.items()} for g in groups]
        assert prompt=="A forest" and exposed==call["groups"]
        key=hashlib.sha256(json.dumps(exposed,sort_keys=True).encode()).hexdigest()
        prompts.append([len(groups),key])
        return checksum(key)
    m.device_str="cpu"
    m._overlap_inputs=False
    m._component_on_device=nullcontext
    m.image_vae=SimpleNamespace(encode_video=picture)
    m.audio_vae=SimpleNamespace(encode=sound)
    m.text_encoder=SimpleNamespace(encode=caption)
    with torch.inference_mode():
        c=m._encode_conditions("A forest",req.media,req.width,req.height)
    assert c["audio_parents"]==call["parents"] and len(prompts)==1
    first=[] if call["first"] is None else [c["first_frame"]]
    if first:assert list(first[0].shape)==[32] and images[0][0]==[1,3,1,req.height,req.width]
    assert len(c["ref_images"])==len(call["order"])-len(first)
    assert len(c["ref_videos"])==call["videos"]
    assert len(c["ref_audios"])==len(c["audio_parents"])==len(tracks)
    def restore(z):return bytes(map(int,z.tolist())).hex()
    assert [restore(t) for t in [*first,*c["ref_images"],*c["ref_videos"]]]==[v[1] for v in images]
    assert [restore(t) for t in c["ref_audios"]]==[v[1] for v in tracks]
    assert restore(c["text"])==prompts[0][1]
    call["encoder_inputs"]={"text":prompts,"pictures":images,"tracks":tracks,"parents":c["audio_parents"],"first":call["first"]}

def perform(client,engine,url,kind,n,fields,extra,h3=False,mix=None,*,model=None):
    created.clear()
    selected=model or ("MiniMaxH3Pipeline" if h3 else "Magi2VideoPipeline")
    row=dict(endpoint=url,kind=kind,n=n,fields=fields,extra=extra,h3=h3,calls=[],model=selected)
    out["requests"].append(row)
    engine.model_class_name=selected
    async def generate(prompt,request_id,sampling_params_list):
        sp=sampling_params_list[0]
        call={"fps":sp.fps,"frames":sp.num_frames,"steps":sp.num_inference_steps,"seed":sp.seed,
              "extra":{k:v for k,v in (sp.extra_args or {}).items() if k in ("duration","seconds","fps","first_frame")}}
        row["calls"].append(call)
        mm=prompt.get("multi_modal_data") or {}
        call["reference_order"]=mm.get("reference_order")
        call["received_keys"]=sorted(mm.keys())
        call["spec"]=(sp.extra_args or {}).get("reference_groups")
        try:
            if not h3:
                req=m._resolve_request(prompt,sp)
                ref=replace(cfg,fps=req.fps)
                length=ref.latent_lengths(req.seconds)
                call.update(seconds=req.seconds,latent=list(length),predicted=ref.output_frames(length[0]),
                    grid=req.fps,size=[req.width,req.height],seed_actual=req.seed)
                collect(req.media,call)
                if row.get("label") in ("max-switched","max-default","cross-track","cross-json","split-81"):
                    bind_actual_inputs(req,call)
        except Exception as e:
            call["error"]=err(e)
            raise
        count=int(sp.num_frames or 1) if not h3 else 4
        assert 1<=count<=900
        fps=sp.fps or 25
        frames=np.zeros((count,24,32,3),dtype=np.uint8)
        audio=np.zeros((2,round(44100*count/fps)),dtype=np.float32)
        yield fixtures.MockVideoResult([frames],audios=[audio],sample_rate=44100)
    engine.generate=generate
    form={"prompt":"A forest","seed":"42","num_inference_steps":"3",**fields}
    if extra:form["extra_params"]=json.dumps(extra)
    files=None
    if mix is not None:
        label,ni,nv,na,_=mix
        row.update(label=label,counts=[ni,nv,na])
        if kind=="typed":
            if ni:form["image_reference"]=uris("image","image/png",pics[:ni])
            if nv:form["video_reference"]=uris("video","video/mp4",clips[:nv])
            if na:form["audio_reference"]=uris("audio","audio/wav",wavs[:na])
        elif kind=="singular":
            assert (ni,nv)==(1,0)
            files=[("input_reference",("one.png",pics[0],"image/png"))]
            form["audio_reference"]=uris("audio","audio/wav",wavs[:na])
        elif kind=="append":
            assert na
            uploaded=10 if label.startswith("split-81") else na-1
            files=[("input_references",part) for part in fixture(ni,nv,uploaded)]
            form["audio_reference"]=uris("audio","audio/wav",wavs[uploaded:na])
            row["uploaded_audios"]=uploaded
            row["url_audios"]=na-uploaded
        else:
            files=[("input_references",part) for part in fixture(ni,nv,na)]
    elif kind=="late-error":
        files=[("input_references",("first.mp4",clips[0],"video/mp4"))]
        files.extend(("input_references",(f"i{i}.png",p,"image/png")) for i,p in enumerate(pics[:n-2]))
        files.append(("input_references",("last.png",b"invalid png","image/png")))
    elif kind in ("bad-video-suffix","bad-audio-suffix"):
        files=[("input_references",("source.mp4",clips[0],"video/mp4"))]
        files.extend(("input_references",(f"i{i}.png",p,"image/png")) for i,p in enumerate(pics[:11]))
        invalid=("final.webm",clips[1],"video/webm") if kind=="bad-video-suffix" else ("final.ogg",wavs[0],"audio/ogg")
        files.append(("input_references",invalid))
    elif kind=="late-stage":
        files=[("input_references",(f"i{i}.png",p,"image/png")) for i,p in enumerate(pics[:n])]
    elif kind=="files":
        files=[("input_references",(f"r{i:02}.png",img,"image/png")) for i,img in enumerate(pics[:n])]
    elif kind=="image_reference":
        form["image_reference"]=json.dumps([{"image_url":"data:image/png;base64,"+base64.b64encode(v).decode()} for v in pics[:n]])
    if kind=="time":
        try:
            d=defaults(extra,request_params=fields)
            row["default"]=[d.num_frames,d.fps]
        except Exception as e:row["default_error"]=err(e)
    try:
        resp=client.post(url,data=form,files=files)
        row["http"]=resp.status_code
        if resp.status_code!=200:
            row["detail"]=resp.text[:350]
            return
        if url.endswith("sync"):
            row["mux"]=decode(resp.content)
        else:
            queued=resp.json()
            row["queued"]=descr(queued)
            item="/v1/videos/"+queued["id"]
            deadline=time.monotonic()+130
            while time.monotonic()<deadline:
                q=client.get(item)
                row["poll_http"]=q.status_code
                if q.status_code!=200:
                    row["poll_error"]=q.json()
                    return
                state=q.json()
                if state.get("status") in ("completed","failed","cancelled","canceled"):break
                time.sleep(.03)
            row["job"]=descr(state)
            if state["status"]=="completed":
                raw=client.get(item+"/content")
                raw.raise_for_status()
                row["mux"]=decode(raw.content)
    except Exception as e:
        row["exception"]=err(e)
        traceback.print_exc()
    finally:
        def remain():
            leftovers=set(Path(tempfile.gettempdir()).glob("vllm_omni_reference_*"))
            return len(leftovers|{Path(f) for f in created if Path(f).exists()})
        row["registered"]=len(created)
        row["distinct"]=len(set(created))
        for _ in range(80):
            if not remain():break
            time.sleep(.01)
        row["temp_left"]=remain()
        print(len(out["requests"]),url,kind,n,fields,row.get("http"),len(row["calls"]),row.get("job",{}).get("status"),row.get("detail","")[:120],flush=True)
        save()
import wave
from vllm_omni.diffusion.models.magi2.references import video_has_audio, media_seconds
def makeclip(j):
    frames=np.zeros((16,24,32,3),dtype=np.uint8)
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
clips=[makeclip(i) for i in range(11)]
wavs=[makewav(i) for i in range(21)]
sigs={hashlib.sha256(b).hexdigest():f"{name}{i}" for name,seq in (("v",clips),("a",wavs)) for i,b in enumerate(seq)}
assert len(sigs)==32
def lookup(f):
    return sigs[hashlib.sha256(Path(f).read_bytes()).hexdigest()]
def fixture(ni,nv,na):
    parts=[]
    for i in range(max(ni,nv,na)):
        if i<na:parts.append((f"a{i}.wav",wavs[i],"audio/wav"))
        if i<ni:parts.append((f"i{i}.png",pics[i],"image/png"))
        if i<nv:parts.append((f"v{i}.mp4",clips[i],"video/mp4"))
    return parts
def paired(ni,nv,na,first=None):
    spec=[{"image":i} for i in reversed(range(ni)) if i!=first]
    spec+=[{"video":i,"audio":i} for i in reversed(range(nv))]
    spec+=[{"audio":i} for i in reversed(range(nv,na))]
    return {"reference_groups":spec,**({} if first is None else {"first_frame":first})}
all_bound = [{"audio":i} for i in range(10)]+[{"video":i,"audio":19-i} for i in range(10)]+[{"image":i} for i in range(50)]
one_detached = [{"video":0} if g.get("video")==0 else g for g in all_bound]+[{"audio":19}]
mixed=[
    ("split-81",51,10,20,{"first_frame":50,"reference_groups":all_bound}),
    ("split-81-detached",51,10,20,{"first_frame":50,"reference_groups":one_detached}),
    ("twelve",10,2,0,{}),
    ("track-plus-one",10,2,1,{}),
    ("track-and-two",10,2,2,{}),
    ("replace-two",10,2,2,paired(10,2,2)),
    ("replace-plus-one",10,2,3,paired(10,2,3)),
    ("ten-standalone",0,0,10,{}),
    ("eleven-standalone",0,0,11,{}),
    ("ten-standalone-plus-one",1,1,11,paired(1,1,11)),
    ("ten-videos",3,10,0,{}),
    ("eleven-videos",2,11,0,{}),
    ("max-default",51,10,10,{"first_frame":37}),
    ("max-switched",51,10,20,paired(51,10,20,37)),
    ("one-too-many",51,10,21,paired(51,10,21,37)),
    ("extra-standalone",0,2,13,paired(0,2,13)),
    ("cross-track",2,2,11,{"first_frame":0,"reference_groups":[{"video":1,"audio":10},{"image":1},{"video":0,"audio":"track"}]+[{"audio":i} for i in reversed(range(10))]}),
    ("cross-json",2,2,11,{"first_frame":0,"reference_groups":json.dumps([{"video":1,"audio":10},{"image":1},{"video":0,"audio":"track"}]+[{"audio":i} for i in reversed(range(10))])}),
    ("unpaired-eleven",2,2,11,{"first_frame":0}),
    ("video-standalone",1,1,11,{"first_frame":False}),
    ("dup-audio",1,1,11,{"reference_groups":[{"image":0},{"video":0,"audio":0}]+[{"audio":i} for i in range(11)]}),
    ("dup-first",13,1,1,{"first_frame":True,**paired(13,1,1)}),
    ("missing-audio",10,2,2,{"reference_groups":[{"image":i} for i in range(10)]+[{"video":0,"audio":0},{"video":1}]}),
    ("image-limit",51,1,1,{"first_frame":False}),
    ("video-limit-plus-track",1,1,12,paired(1,1,12)),
    ("single-ten",1,0,10,{}),
    ("single-eleven",1,0,11,{}),
    ("one-image-ten-videos",1,10,0,{"first_frame":True}),
]

def added_file_controls(c,engine):
    out["file_controls"]=[]
    out["media"]["hashes"]=dict(out["media"]["hashes"])
    baseline=list(wavs)
    source_hashes=dict(sigs)
    def tone_input(seconds,j,bps=1):
        b=io.BytesIO()
        with wave.open(b,"wb") as w:
            w.setnchannels(1)
            w.setframerate(8000)
            w.setsampwidth(bps)
            samples=np.full(seconds*8000,128 if bps==1 else 0,dtype=np.uint8 if bps==1 else np.int16)
            samples[100*(j+1)]=192 if bps==1 else 8000
            w.writeframes(samples.tobytes())
        return b.getvalue()
    try:
        for url in ("/v1/videos/sync","/v1/videos"):
            for case,durations in [("one-video",[]),("short-clip",[1]),("sixty-total",[20,20,20]),("sixty-one-total",[20,20,21])]:
                ni,nv,na=(10,2,len(durations)) if durations else (0,1,0)
                wavs[:]=[tone_input(n,j) for j,n in enumerate(durations)]
                tracks={hashlib.sha256(w).hexdigest():"a"+str(j) for j,w in enumerate(wavs)}
                sigs.update(tracks)
                for mode in ("mixed","typed"):
                    perform(c,engine,url,mode,ni+nv+na,{"seconds":"1","fps":"12.5"},{},mix=(case,ni,nv,na,{}))
                    item=out["requests"].pop()
                    item.update(durations=durations,audio_digests=tracks,pcm_bits=8)
                    if durations and mode=="typed":
                        item["field_bytes"]=len(uris("audio","audio/wav",wavs).encode())
                    out["file_controls"].append(item)
                wavs[:]=baseline
                sigs.clear()
                sigs.update(source_hashes)
            # Keep the original 16-bit, >1 MiB inline form field as an independent HTTP parser control.
            for case,durations in [("inline-limit-60",[20,20,20]),("inline-limit-61",[20,20,21])]:
                wavs[:]=[tone_input(n,j,2) for j,n in enumerate(durations)]
                tracks={hashlib.sha256(w).hexdigest():"a"+str(j) for j,w in enumerate(wavs)}
                sigs.update(tracks)
                perform(c,engine,url,"typed",15,{"seconds":"1","fps":"12.5"},{},mix=(case,10,2,3,{}))
                item=out["requests"].pop()
                item.update(durations=durations,audio_digests=tracks,pcm_bits=16,
                            field_bytes=len(uris("audio","audio/wav",wavs).encode()))
                out["file_controls"].append(item)
                wavs[:]=baseline
                sigs.clear()
                sigs.update(source_hashes)
            for k in ("bad-video-suffix","bad-audio-suffix"):
                perform(c,engine,url,k,13,{"seconds":"1","fps":"12.5"},{})
                out["file_controls"].append(out["requests"].pop())
        save()
    finally:
        wavs[:]=baseline
        sigs.clear()
        sigs.update(source_hashes)

def refcontrols(tmp):
    ps=[]
    image_files=[]
    for ix0,b in enumerate(pics):
        uri=tmp/f"i{ix0}.png"
        uri.write_bytes(b)
        image_files.append(str(uri))
    out["native_encoders"]={}
    for i, (filename,b,typ) in enumerate(fixture(0,len(clips),len(wavs))):
        p=tmp/filename
        p.write_bytes(b)
        ps.append((typ,str(p)))
    vs=[v for t,v in ps if t.startswith("video")]
    aud=[v for t,v in ps if t.startswith("audio")]
    out["media"]={"hashes":sigs,"duration":[media_seconds(x) for x in vs+aud],"track":[video_has_audio(x) for x in vs]}
    assert all(x is not None and abs(x-2)<.1 for x in out["media"]["duration"])
    assert out["media"]["track"]==[True]+[False]*10
    out["mixed"]=[]
    for label,ni,nv,na,extra in mixed:
        d=dict(label=label,n=[ni,nv,na],extra=extra)
        try:
            images=[Image.open(io.BytesIO(b)).convert("RGB") for b in pics[:ni]]
            media=pipeline._resolve_media({"image":images,"video":vs[:nv],"audio":aud[:na]},extra)
            collect(media,d)
        except Exception as e:d["error"]=err(e)
        out["mixed"].append(d)
        if label in ("max-switched","max-default","cross-track","cross-json","split-81"):
            sibling=out["native_encoders"][label]={}
            try:
                media=pipeline._resolve_media({"image":image_files[:ni],"video":vs[:nv],"audio":aud[:na]},extra)
                collect(media,sibling)
                assert all(sibling.get(k)==d.get(k) for k in ("order","groups","first","parents","own_track"))
                bind_actual_inputs(SimpleNamespace(media=media,width=1280,height=720),sibling)
            except Exception as e:
                sibling["error"]=err(e)
                traceback.print_exc()
            save()
    save()

with tempfile.TemporaryDirectory(prefix="route-matrix-") as td:
    refcontrols(Path(td))
    app,engine=makeapp(Path(td))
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
            with httpx.Client(base_url=f"http://127.0.0.1:{port}",timeout=150,trust_env=False) as c:
                for url in ("/v1/videos/sync","/v1/videos"):
                    for n,flags in refs:
                        for kind in ("files","image_reference"):
                            perform(c,engine,url,kind,n,{"seconds":"1","fps":"12.5"},flags)
                    for n in (12,13):
                        perform(c,engine,url,"files",n,{},{"task":"ref2va","duration":15.0},True)
                    for sample in mixed:
                        label,ni,nv,na,extra=sample
                        for kind in ("mixed","typed","append","singular"):
                            if kind=="singular" and label not in ("single-ten","single-eleven"):continue
                            if kind=="append" and label not in {"cross-track","cross-json","eleven-standalone","ten-standalone","unpaired-eleven","video-limit-plus-track","max-switched","split-81","split-81-detached"}:continue
                            perform(c,engine,url,kind,ni+nv+na,{"seconds":"1","fps":"12.5"},extra,mix=sample)
                    for v in ("MiniMaxH3Pipeline","MiniMaxH3ModularPipeline"):
                        for na in (0,1):
                            perform(c,engine,url,"h3",12+na,{},{"task":"ref2va","duration":15.0},True,
                                    mix=("h3-9-3-"+str(na),9,3,na,{}),model=v)
                    for n in (12,13):
                        perform(c,engine,url,"late-error",n,{"seconds":"1","fps":"12.5"},{})
                    for fps in ("25","12.5"):
                        for fields,extra in [
                            ({"seconds":"1"},{}),({"seconds":"0.08"},{}),({"seconds":"0.08001"},{}),
                            ({},{"seconds":.08}),({},{"seconds":.08001}),({},{"duration":.08}),({},{"duration":.08001}),
                            ({"num_frames":"1"},{}),({"num_frames":"2"},{}),({"num_frames":"5"},{}),
                            ({"seconds":"1","num_frames":"1"},{}),({"seconds":"1"},{"duration":1.1}),
                        ]:
                            perform(c,engine,url,"time",0,{"fps":fps,**fields},extra)
                added_file_controls(c,engine)
                app.state.stage_configs=[{**vars(engine.stage_configs[0]),"diffusion_config":{"model_class_name":"Magi2VideoPipeline"}}]
                assert app.state.stage_configs[0]["final_output"] and app.state.stage_configs[0]["final_output_type"]=="video"
                for url in ("/v1/videos/sync","/v1/videos"):
                    perform(c,engine,url,"late-stage",13,{"seconds":"1","fps":"12.5"},{},model="Magi2Pipeline")
        finally:
            s.should_exit=True
            thread.join(10)
            assert not thread.is_alive()
assert len(out["requests"])==2*(2*len(refs)+2+2*len(mixed)+9+2+4+2+24+1)
out["finished"]=True
save()

