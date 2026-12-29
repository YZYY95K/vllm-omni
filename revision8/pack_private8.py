from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib, os, sys, json
root = Path(__file__).resolve().parent
os.chdir(root)
name = "00-magi8-results29" if len(sys.argv)==1 else sys.argv[1]
if not name.replace("-","").isalnum() or not name.startswith("00-magi8-"):
    raise ValueError("output name")
target=root.parent/(name+".zip")
if target.exists():
    raise FileExistsError(target)
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
keep=[]
for p in sorted([*root.glob("*"), *(root/"proof").rglob("*")]):
    if not p.is_file() or p.is_symlink():
        continue
    q=p.relative_to(root)
    if q.parts[0]!="proof" and len(q.parts)>1:
        continue
    if p.name in {"environment.json","doctor.json","device_idle.txt","hardware_mapping.txt","plan.json","magi2-checks.zip"}:
        continue
    if p.suffix.lower() not in {".py",".json",".log",".npz",".npy",".sh",".jsonl",".xml",".md",".sha256"}:
        continue
    keep.append(p)
sums={p.relative_to(root).as_posix():sha(p) for p in keep}
with ZipFile(target,"x",compression=ZIP_DEFLATED,compresslevel=3) as z:
    for k in sums:
        z.write(root/k,k)
    z.writestr("transfer.json", json.dumps(sums,sort_keys=True,indent=2)+"\n")
print(name,"files",len(sums),"bytes",target.stat().st_size,"sha256",sha(target),flush=True)
