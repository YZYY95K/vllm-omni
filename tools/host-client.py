import sys, json, time, base64
from pathlib import Path
import httpx
def uris(kind,mime,parts):
    return json.dumps([{kind+"_url":"data:"+mime+";base64,"+base64.b64encode(v).decode()} for v in parts])
def fixture(ni,nv,na):
    parts=[]
    for i in range(max(ni,nv,na)):
        if i<na:parts.append((f"a{i}.wav",wavs[i],"audio/wav"))
        if i<ni:parts.append((f"i{i}.png",pics[i],"image/png"))
        if i<nv:parts.append((f"v{i}.mp4",clips[i],"video/mp4"))
    return parts
all_bound = [{"audio":i} for i in range(10)]+[{"video":i,"audio":19-i} for i in range(10)]+[{"image":i} for i in range(50)]
port, directory, kind, width, total, mode = sys.argv[1:]
root=Path(directory)
n,side=int(total),int(width)
ni,nv,na=(51,10,20) if n==81 else (n,0,0)
pics=[(root/f"i{side}-{j}.png").read_bytes() for j in range(ni)]
clips=[(root/f"v{j}.mp4").read_bytes() for j in range(nv)]
wavs=[(root/f"a{j}.wav").read_bytes() for j in range(na)]
form={"prompt":"A forest","seed":"42","num_inference_steps":"3","seconds":"1","fps":"12.5"}
if n==81:
    form["extra_params"]=json.dumps({"first_frame":50,"reference_groups":all_bound})
elif n==51:
    form["extra_params"]=json.dumps({"first_frame":50})
files=None
if kind=="typed":
    form["image_reference"]=uris("image","image/png",pics)
    if nv:form["video_reference"]=uris("video","video/mp4",clips)
    if na:form["audio_reference"]=uris("audio","audio/wav",wavs)
else:
    files=[("input_references",part) for part in fixture(ni,nv,10 if kind=="append" else na)]
    if kind=="append":form["audio_reference"]=uris("audio","audio/wav",wavs[10:])
row={"counts":[ni,nv,na],"media_bytes":sum(map(len,pics+clips+wavs)),"field_bytes":{k:len(v.encode()) for k,v in form.items()}}
with httpx.Client(base_url=f"http://127.0.0.1:{int(port)}",timeout=105,trust_env=False) as c:
    url="/v1/videos"+("/sync" if mode=="sync" else "")
    resp=c.post(url,data=form,files=files)
    row["http"]=resp.status_code
    row["length"]=int(resp.request.headers["content-length"])
    if resp.status_code!=200:row["detail"]=resp.text[:350]
    elif mode=="sync":
        row.update(completed=True,output_bytes=len(resp.content))
    else:
        item="/v1/videos/"+resp.json()["id"]
        deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            resp=c.get(item)
            row["poll"]=resp.status_code
            if resp.status_code!=200:
                row["detail"]=resp.text[:350]
                break
            obj=resp.json()
            row["state"]=obj["status"]
            if row["state"] in ("completed","failed","cancelled","canceled"):
                row["completed"]=row["state"]=="completed"
                if row["completed"]:
                    raw=c.get(item+"/content")
                    raw.raise_for_status()
                    row["output_bytes"]=len(raw.content)
                break
            time.sleep(.025)
print(json.dumps(row))
