"""Private cloud fixture preparation. Requires authentic Git objects, no credentials, no downloads."""
from pathlib import Path
import os, sys, subprocess, json, hashlib, shutil, platform, importlib.metadata, datetime, re
ROOT = Path(__file__).resolve().parent
V = ROOT / "proof"
V.mkdir(exist_ok=True)
os.chdir(ROOT)
BASE="03fc5b510e571e8d39646fd071e219aad431ffb5"
HEAD="d7772b0b182ecf1b31dea7aac290d1748bb3d6fa"
TREE="342a96c1f1553300ff9d91a3cc995ff514d731b4"
IR="e0cd489babc3dd2e8762049890d53c66e4b3c119"
SRC="vllm_omni/diffusion/models/magi2/modeling.py"
TEST="tests/diffusion/models/magi2/test_magi2_npu.py"
A,B,I=[ROOT/x for x in ("base","head","rsi")]
os.environ.update(PYTHONDONTWRITEBYTECODE="1",GIT_LFS_SKIP_SMUDGE="1",GIT_TERMINAL_PROMPT="0")
def need(x,n):
    if not x: raise RuntimeError(n)
def git(d,*args):
    return subprocess.check_output(["git","-C",str(d),*args],text=True).strip()
def confirm(d,rev):
    need(git(d,"rev-parse","HEAD")==rev,str(d)+" checkout")
    need(not git(d,"status","--porcelain"),str(d)+" dirty")
    return {"dir":d.name,"commit":rev,"tree":git(d,"rev-parse","HEAD^{tree}"),"dirty":False}

def stage():
    # The local checkout option permits replay without the original cloud work directory.
    if not all(d.exists() for d in (A,B,I)):
        old=ROOT.parent/"00-magi6-8dd91250"
        need("ALL_FINISHED" in (old/"proof/executed.log").read_text().splitlines(),"previous run not finished")
        prev="333718286ecb36263a1c7ffa0e6025b67a9cdf5c"
        confirm(old/"base",prev)
        confirm(old/"rsi",IR)
        if not I.exists():
            git(old/"rsi","worktree","add","--quiet","--detach",str(I),IR)
        if not B.exists():
            git(old/"base","worktree","add","--quiet","--detach",str(B),prev)
        if git(B,"rev-parse","HEAD")==prev:
            bundle=str(ROOT/"a3delta7.bundle")
            git(B,"bundle","verify",bundle)
            got=git(B,"bundle","unbundle",bundle)
            need(got==HEAD+" HEAD",got)
            git(B,"checkout","--quiet","--detach",HEAD)
        if not A.exists():
            git(B,"worktree","add","--quiet","--detach",str(A),BASE)
    return [confirm(I,IR),confirm(B,HEAD),confirm(A,BASE)]
def main():
    print("UTC", datetime.datetime.now(datetime.timezone.utc).isoformat(),flush=True)
    lib={}
    for item in ("torch","torch-npu","numpy","triton","triton-ascend","vllm","vllm-ascend","pyyaml","pytest","scipy"):
        try: lib[item]=importlib.metadata.version(item)
        except importlib.metadata.PackageNotFoundError: lib[item]=None
    print(platform.machine(), sys.version,lib,flush=True)
    files=json.loads((ROOT/"manifest7.json").read_text())
    for k,h in files.items():
        need(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==h,"fixture bytes "+k)
    print("checked",len(files),"LF files",flush=True)
    checks=stage()
    Y=".buildkite/npu/test-npu-ready.yml"
    need(git(B,"hash-object",Y)=="24232e05a3c973af284064c23fe1af0efb7c633f","CI")
    for key,h in {".buildkite/npu/test-npu-ready.yml":"74f5fa23e8aa266aa73ca2adf2e379c877896d63c659c2878b3e639e3f7fabe6","tests/diffusion/models/magi2/test_magi2_npu.py":"ba5397e660009cb1f8f44d8e2a81e2a7ae13dad5c0a4bc4a668c5876c7690007","vllm_omni/diffusion/models/magi2/modeling.py":"00921bb288cb30b5f3d454aaa218858b5c424c2002d4dde26a589d7bb2390215"}.items():
        need(hashlib.sha256((B/key).read_bytes()).hexdigest()==h,"LF source "+key)
    need(git(B,"rev-parse","HEAD^{tree}")==TREE,"tree")
    need(git(B,"merge-base",BASE,HEAD)==BASE and git(B,"rev-list","--count",BASE+".."+HEAD)=="1","ancestry")
    need(sorted(git(B,"diff","--name-only",BASE,HEAD).splitlines())==sorted((SRC,TEST,Y)),"paths")
    need(git(A,"hash-object",SRC)=="78fdd7a217bc7317c4a33110460daa723f099733","original")
    need(git(B,"hash-object",SRC)=="6538e26ecdfbfc6434efe6e2028ad273ab1aa48c","v7")
    need(git(B,"hash-object",TEST)=="f289c630706752c1a0af6329d1d1a25a0c57673a","test")
    print("Three clean trees",checks,flush=True)
    print(git(B,"diff","--stat",BASE,HEAD))
    (V/"fixed.json").write_text(json.dumps(dict(git=checks,libs=lib,fixture=files,
        python=sys.version,arch=platform.machine(),manifest_sha=hashlib.sha256((ROOT/"manifest7.json").read_bytes()).hexdigest()),indent=2)+"\n")
    print("Prepared, no NPU work yet.")
if __name__=="__main__": main()
