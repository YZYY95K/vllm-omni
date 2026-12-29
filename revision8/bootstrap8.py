# SPDX-License-Identifier: Apache-2.0
"""Stage private, separate read-only origins for a test-only follow-up. Local Git sources only."""
import hashlib, os, shutil, subprocess, sys, json, ast
from pathlib import Path
R=Path(__file__).resolve().parent
os.chdir(R)
T=R/"templates"
F=T/"fixed"
OLD=R.parent/"00-magi7-d7772b0b"
BUNDLE=R/"review8.bundle"
A="03fc5b510e571e8d39646fd071e219aad431ffb5"
OLDHEAD="d7772b0b182ecf1b31dea7aac290d1748bb3d6fa"
B="be787c7feb76b5a502dd6f97bb8d8e5548d9ad37"
TREE="baad07b25239ad4b940f5c01d9dcde66256eaed2"
IR="e0cd489babc3dd2e8762049890d53c66e4b3c119"
os.environ.update(PYTHONDONTWRITEBYTECODE="1",GIT_TERMINAL_PROMPT="0",GIT_LFS_SKIP_SMUDGE="1",GIT_OPTIONAL_LOCKS="0")


def need(v,why):
    if not v:
        raise RuntimeError(why)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def git(path,*args):
    return subprocess.check_output(["git","-C",str(path),*args],text=True,timeout=150).strip()


def write(name,data):
    p=R/name
    if not p.exists():
        with p.open("xb") as f:
            f.write(data)
    need(p.is_file() and not p.is_symlink() and p.read_bytes()==data, "conflict "+name)


def trees():
    need(shutil.disk_usage(".").free>(5<<30),"insufficient disk")
    need(digest(BUNDLE.read_bytes())=="e53acc8dd932161117018e4c1cb25c9202c95fcb44c496be21ad8cac97dd501f","transport")
    for name,rev in (("head",B),("base",A),("rsi",IR)):
        path=R/name
        src=OLD/name
        if path.exists():
            need(git(path,"rev-parse","HEAD")==rev,name+" unexpected head")
        else:
            want=OLDHEAD if name=="head" else rev
            need(git(src,"rev-parse","HEAD")==want and not git(src,"status","--porcelain"),"prior tree "+name)
            subprocess.run(["git","clone","-q","--no-checkout","--local",str(src),str(path)],check=True,timeout=180)
            if name=="head":
                git(path,"bundle","verify",str(BUNDLE))
                need(git(path,"bundle","unbundle",str(BUNDLE))==B+" HEAD","bundle head")
            git(path,"checkout","-q","--detach",rev)
        need(git(path,"rev-parse","HEAD")==rev and not git(path,"status","--porcelain"),name+" dirty")
        print("clean",name,rev,flush=True)
    need(git("head","rev-parse","HEAD^{tree}")==TREE and git("head","rev-parse","HEAD^")==OLDHEAD and
         git("head","rev-parse","HEAD^^")==A,"unexpected head")
    need(git("head","diff","--name-only",OLDHEAD,B)=="tests/diffusion/models/magi2/test_magi2_npu.py","test only")
    need(git("head","diff","--name-only",A,B).splitlines()==[".buildkite/npu/test-npu-ready.yml","tests/diffusion/models/magi2/test_magi2_npu.py","vllm_omni/diffusion/models/magi2/modeling.py"],"paths")
    need(git("head","log","--format=%B",A+".."+B).count("Signed-off-by: ")==2,"DCO")
    for name,expected in {".buildkite/npu/test-npu-ready.yml":"74f5fa23e8aa266aa73ca2adf2e379c877896d63c659c2878b3e639e3f7fabe6","tests/diffusion/models/magi2/test_magi2_npu.py":"4584f3d67653c458381b65edb1e184ce83919fc7006886884b59250a948da08b","vllm_omni/diffusion/models/magi2/modeling.py":"00921bb288cb30b5f3d454aaa218858b5c424c2002d4dde26a589d7bb2390215"}.items():
        need(digest((R/"head"/name).read_bytes())==expected,name)


def bind():
    subprocess.run([sys.executable,"-B","build_moe.py"],cwd=T,check=True)
    m=json.loads((T/"manifest_moe32768.json").read_bytes())
    fixed={k:(T/k).read_bytes() for k in m["scripts"]}
    for name,h in m["scripts"].items():
        need(digest(fixed[name])==h, name)
    for name in ("test7.py","short_control.py","matrix7.py","guard7.py","replay_post.py",
                 "verify_evidence.py","rsi7.sh","bundle7.sh","outputs7.py","verify_extra7.py"):
        fixed[name]=(F/name).read_bytes()
    original={k:digest(v) for k,v in fixed.items()}
    source={k:v.decode() for k,v in fixed.items()}
    def replace_all(a,b):
        for name in source:
            source[name]=source[name].replace(a,b)
    replace_all(OLDHEAD,B)
    replace_all("342a96c1f1553300ff9d91a3cc995ff514d731b4",TREE)
    replace_all("ba5397e660009cb1f8f44d8e2a81e2a7ae13dad5c0a4bc4a668c5876c7690007","4584f3d67653c458381b65edb1e184ce83919fc7006886884b59250a948da08b")
    replace_all("f289c630706752c1a0af6329d1d1a25a0c57673a","5ddfa5f9b02e47b135ece0830192b3b564142483")
    replace_all('BASE+".."+HEAD)=="1"','BASE+".."+HEAD)=="2"')
    replace_all("magi2-v7-bf16-","magi2-v8-bf16-")
    for child in ("prep7.py","direct_magi7.py","sp1_shapes7.py","moe_single7.py","ulysses2_7.py"):
        replace_all(original[child],digest(source[child].encode()))
    need(digest(source["trial_v7.py"].encode())==original["trial_v7.py"],"timing drift")
    need(digest(source["native_long7.py"].encode())==original["native_long7.py"],"driver drift")
    for name,body in source.items():
        write(name,body.encode())
    m["derived_for"]=B
    m["scripts"]={k:digest(source[k].encode()) for k in m["scripts"]}
    write("manifest_moe32768.json", (json.dumps(m,sort_keys=True,indent=2)+"\n").encode())
    for p in sorted(R.glob("*.py")):
        ast.parse(p.read_bytes(),filename=p.name)
    pins={p.name:digest(p.read_bytes()) for p in sorted(R.iterdir()) if p.suffix in (".py",".sh",".md")}
    write("manifest7.json",(json.dumps(pins,indent=2,sort_keys=True)+"\n").encode())
    subprocess.run([sys.executable,"-B","prep7.py"],check=True)
    print("Sources ready",len(pins),flush=True)


if __name__=="__main__":
    trees()
    bind()
