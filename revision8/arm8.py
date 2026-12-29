"""Run repository checks on separate temporary clones in an isolated ARM64 venv."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess as sp
import sys
import tarfile
import tempfile
import time
import traceback
from urllib import request
from xml.etree import ElementTree as ET
import zipfile


OMNI = "03fc5b510e571e8d39646fd071e219aad431ffb5"
VLLM = "770a0d5eab903ce8c34f7fd24334cb190dabae94"
TEST = "tests/diffusion/models/magi2/test_magi2_"
SRC = "vllm_omni/diffusion/models/magi2/"
CI=".buildkite/npu/test-npu-ready.yml"
BLOBS = {
    CI: "4e1e877f847a0bb33aef3404046f67d18550a191",
    "pyproject.toml": "7f08301492b7bfe8dbe95a9805ac4e3d4f8ae090",
    "tests/conftest.py": "883967b1d0c79685c10d492e96ad2d783b185185",
    TEST + "attention.py": "84b5636bffee6dbb7e269284a8241181a96389cf",
    TEST + "edit.py": "7dff390ed0d671a42b0fef9289684329d5e56d57",
    TEST + "model.py": "3b87bc41a4c68ee9bf34860ef90a3f1fc7b82069",
    TEST + "npu.py": "ac223ae85382b3f9492dc811db317e644daa00b1",
    TEST + "pipeline.py": "f4bc43f330d28997c19d57e2a3446156023d202a",
    TEST + "steps.py": "b72421c478f29b70c66677ba8afcea521b1a70b2",
    SRC + "configuration.py": "568e7527c01663a5764bbf6d94ff49dcc0a35d42",
    SRC + "data_proxy.py": "69d15caeeb1be01508587173d7c400c4f78757b3",
    SRC + "modeling.py": "78fdd7a217bc7317c4a33110460daa723f099733",
    SRC + "pipeline.py": "db75d8f6dc6b6fd5fe1132cfbdec4cc7c85c01fe",
    SRC + "region_editing.py": "b0fcf13f18ac217e471377b1c9a270ea099d4f75",
    SRC + "sampler.py": "1909f819969a2f838ae7b8a7db296f3e8472615c",
}
START = time.monotonic()
REPORT = {"status": "starting", "omni": OMNI, "vllm_commit": VLLM, "steps": [], "archives": {},
          "inputs": {}, "pytest": {}, "probes": {}, "outcomes": {}, "patched_blobs": {},
          "limits": ["Linux CPU only", "No model weights or device timings", "NPU suite reported separately"]}
LOGS = None
OUT = None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(path):
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save():
    REPORT["seconds"] = round(time.monotonic() - START, 2)
    serialized = json.dumps(REPORT, indent=2, ensure_ascii=True) + "\n"
    (OUT / "result.json.tmp").write_text(serialized)
    (OUT / "result.json.tmp").replace(OUT / "result.json")
    with zipfile.ZipFile(OUT / "magi2-checks.zip.tmp", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("result.json", serialized)
        for item in sorted(LOGS.iterdir()):
            if item.is_file():
                z.write(item, item.name)
    (OUT / "magi2-checks.zip.tmp").replace(OUT / "magi2-checks.zip")


def run(tag, argv, cwd, env, timeout=240, check=True):
    t = time.monotonic()
    print("Starting", tag, flush=True)
    log = LOGS / (tag + ".log")
    with log.open("wb") as f:
        p = sp.Popen([str(v) for v in argv], cwd=cwd, env=env, stdin=sp.DEVNULL,
                     stdout=f, stderr=sp.STDOUT, start_new_session=True)
        try:
            rc = p.wait(timeout=timeout)
        except sp.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            rc = 124
            f.write(b"\nJob timeout\n")
    output = log.read_text(errors="replace")
    step = {"tag": tag, "rc": rc, "seconds": round(time.monotonic() - t, 2), "log_sha256": sha(log.read_bytes())}
    REPORT["steps"].append(step)
    print(tag, rc, output[-620:], flush=True)
    save()
    if check:
        require(rc == 0, f"{tag} failed with exit status {rc}")
    return rc, output



def checks_setup(tmp,env):
    venv=tmp/"venv"
    run("venv",[sys.executable,"-I","-m","venv",venv],tmp,env)
    py=venv/"bin/python"
    env.update(PATH=str(venv/"bin")+":"+env["PATH"],VIRTUAL_ENV=str(venv))
    wh=Path(__file__).resolve().parent.parent/"00-magi7-d7772b0b"/"aarch64-wheels"
    require(sha((wh/"checksums.json").read_bytes())=="0a42ac89fbf0c63b9794eef0b4e563cf9ab0a988f3b64ff0a713aa29542c2c89","unchanged wheel lock")
    lock=json.loads((wh/"checksums.json").read_bytes())
    require({p.name:sha(p.read_bytes()) for p in wh.glob("*.whl")}==lock,"wheel manifest mismatch")
    REPORT["wheels"]=lock
    install=[py,"-I","-m","pip","--isolated","install","--disable-pip-version-check","--no-cache-dir",
             "--only-binary=:all:","--no-index","--find-links",str(wh)]
    deps = ["PyYAML","check-jsonschema==0.38.0","mypy==1.11.1", "msgspec", "regex", "types-cachetools", "types-setuptools", "types-PyYAML",
            "types-requests", "types-torch", "pydantic", "wrapt==2.5.2"]
    run("linters", install + ["pre-commit-hooks==6.0.0", "typos==1.49.0", "ruff==0.14.10", *deps], tmp, env, 720)
    run("packages", [py, "-m", "pip", "freeze"], tmp, env)
    return py


def check(label, directory, py, env, files):
    bin_dir = py.parent
    clean = dict(env, MYPY_CACHE_DIR=str(Path(env["TMPDIR"]) / ("cache-" + label)), RUFF_NO_CACHE="true")
    flags = {}
    def test(short, cmd):
        key=label+'-'+short
        rc, text=run(key, cmd, directory, clean, 180, False)
        flags[short]=rc
    before={p:blob(directory / p) for p in files}
    test("whitespace", ["git","diff","--check","HEAD","--", *files])
    test("check_yaml", [py, "-B","tools/pre_commit/check_yaml.py",CI])
    test("check_buildkite",[py,"-B","tools/pre_commit/check_buildkite.py",CI])
    pyfiles=[f for f in files if f.endswith(".py")]
    for name in ("check_marks", "check_test", "check_forbidden_imports", "check_spdx_header", 
                 "check_code_style", "check_forbidden_api", "check_source_provenance"):
        names=pyfiles
        if name in ("check_marks","check_test"):
            names=[x for x in files if x.startswith("tests/")]
        elif name=="check_source_provenance":
            names=[x for x in files if x.startswith("vllm_omni/")]
        test(name, [py, "-B", f"tools/pre_commit/{name}.py", *names])
    for name, args in [
        ("check-merge-conflict", ["--assume-in-merge"]), ("check-added-large-files", ["--maxkb=4096","--enforce-all"]),
        ("detect-private-key", []), ("debug-statement-hook", []), ("end-of-file-fixer", []),
        ("mixed-line-ending", ["--fix=no"]), ("trailing-whitespace-fixer", []), ("typos", []),
    ]:
        test(name,[bin_dir / name, *args, *(pyfiles if name=="debug-statement-hook" else files)])
    for name, args in [("ruff",["check"]),("bugbear",["check","--select","B006,B023"]),("format",["format","--check","--diff"])]:
        test(name,[bin_dir / "ruff", *args, *pyfiles])
    for version in ("3.10", "3.11", "3.12", "3.13"):
        test("mypy-"+version, [py, "-B", "tools/pre_commit/mypy.py", version, *pyfiles])
    after={p:blob(directory / p) for p in files}
    require(before==after, "hook changed bytes")
    REPORT["outcomes"][label]={"codes":flags, "passed":sum(rc==0 for rc in flags.values()),"total":len(flags),
                                "blobs":before, "unchanged":before==after}
    save()



def main():
    global OUT,LOGS
    root=Path(__file__).resolve().parent
    OUT=root/"proof"/"arm-quality"
    OUT.mkdir(exist_ok=False)
    REPORT.update(machine=platform.machine(),python=sys.version,parent=OMNI,candidate="be787c7feb76b5a502dd6f97bb8d8e5548d9ad37")
    with tempfile.TemporaryDirectory(prefix="magi-arm-") as name:
        tmp=Path(name)
        LOGS=tmp/"logs"
        LOGS.mkdir()
        try:
            home=tmp/"home"
            home.mkdir()
            env=dict(HOME=str(home),TMPDIR=str(tmp),LANG="C.UTF-8",PATH=f"{Path(sys.executable).parent}:/usr/local/bin:/usr/bin:/bin",
                     PIP_CONFIG_FILE=os.devnull,GIT_CONFIG_NOSYSTEM="1",GIT_TERMINAL_PROMPT="0",GIT_CEILING_DIRECTORIES=str(tmp),
                     PYTHONDONTWRITEBYTECODE="1",PYTHONNOUSERSITE="1",PYTHONHASHSEED="0",OMP_NUM_THREADS="1",
                     GIT_LFS_SKIP_SMUDGE="1",VLLM_NO_USAGE_STATS="1",DO_NOT_TRACK="1")
            source=tmp/"src"
            REPORT["status"]="stage"
            # Snapshot only tracked files. No edit to the benchmark worktrees.
            source.mkdir()
            run("checkout",["git","-C",str(root/"base"),"checkout-index","--all","--prefix="+str(source)+"/"],tmp,env)
            require({p:blob(source/p) for p in BLOBS}==BLOBS,"base drift")
            files=[CI,TEST+"npu.py",SRC+"modeling.py"]
            REPORT["hooks"]={f.name:blob(f) for f in sorted((source/"tools/pre_commit").glob("*.py"))}
            REPORT["config"]={n:blob(source/n) for n in ("pyproject.toml",".pre-commit-config.yaml")}
            for n,args in enumerate([["init","-q"],["add","-f","--",*files],
                ["-c","user.name=Isolated comparison","-c","user.email=example@local.invalid",
                 "commit","-qm","Upstream archive for local diff checks only"]]):
                run("baseline-fixture-"+str(n),["git",*args],source,env)
            REPORT["status"]="dependencies"
            py=checks_setup(tmp,env)
            REPORT["status"]="base"
            check("base",source,py,env,files)
            REPORT["status"]="post"
            for p in files:
                shutil.copyfile(root/"head"/p,source/p)
            require({p:blob(source/p) for p in files}=={".buildkite/npu/test-npu-ready.yml":"24232e05a3c973af284064c23fe1af0efb7c633f","tests/diffusion/models/magi2/test_magi2_npu.py":"5ddfa5f9b02e47b135ece0830192b3b564142483","vllm_omni/diffusion/models/magi2/modeling.py":"6538e26ecdfbfc6434efe6e2028ad273ab1aa48c"},"head drift")
            run("range",["git","diff","--check","HEAD","--",*files],source,env)
            check("post",source,py,env,files)
            REPORT["status"]="complete" if all(v["passed"]==v["total"] for v in REPORT["outcomes"].values()) else "needs_review"
        except Exception as exc:
            REPORT["error_stage"]=REPORT["status"]
            REPORT["status"]="failed"
            REPORT["error"]=str(exc)[:375]
            (LOGS/"exception.log").write_text(traceback.format_exc())
        finally:
            save()
        print(REPORT["status"],flush=True)
        return 0 if REPORT["status"]=="complete" else 1

if __name__=="__main__":
    sys.exit(main())
