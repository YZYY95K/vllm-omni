"""Run the committed regression with the real Ascend backend, isolating import dependencies."""
import os, hashlib, ast, sys
from pathlib import Path
import pytest
from trial_v7 import torch, N, get_operator, require
from prep7 import A,B,TEST

base=Path(os.getenv("LITE_ROOT",str(A.parent)))
which=os.environ["TRIAL_ARM"]
require(which in ("baseline","candidate"),"arm")
os.environ["MAGI2_DETERMINISTIC"]="0"
os.environ["MAGI2_MHC_FUSION"]="0"
require(N.is_available() and N.device_count()==1 and N.get_device_name(0)=="Ascend910_9362","real device")
N.set_device(0)
torch.set_num_threads(4)
ns=get_operator(base/("base" if which=="baseline" else "head"), which).__globals__
# Negative control only. Hoist just the FP32 spread above the loop, preserving both equations.
require(which=="candidate","mutant requires candidate")
from trial_v7 import FILE
data=(base/"head"/FILE).read_text()
create="            result = torch.empty(s.shape, dtype=s.dtype, device=s.device)"
line='                mixed.add_(torch.einsum("tn,tc->tnc", h_post[part].float(), out[part].float()))'
require(data.count(line)==1,"spread control")
new=data.replace(create,create+'\n            full_spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())').replace(line,'                mixed.add_(full_spread[part])')
cls,=[it for it in ast.parse(new).body if isinstance(it,ast.ClassDef) and it.name=="Magi2HyperConnection"]
fn,=[f for f in cls.body if isinstance(f,ast.FunctionDef) and f.name=="post"]
fn.decorator_list=[]
exec(compile(ast.Module(body=[fn],type_ignores=[]),"<hoisted-spread>", "exec"),ns)
ns["Magi2HyperConnection"].post=staticmethod(ns["post"])
print("Hoisted spread for negative control",hashlib.sha256(new.encode()).hexdigest())

class ModuleFields:
    def __getattr__(self, key):
        if key not in ns: raise AttributeError(key)
        return ns[key]
    def __setattr__(self, key, value): ns[key]=value
    def __delattr__(self,key): del ns[key]
model=ModuleFields()
path=base/"head"/TEST
data=path.read_bytes()
require(hashlib.sha256(data).hexdigest()=="4584f3d67653c458381b65edb1e184ce83919fc7006886884b59250a948da08b","test hash")
tree=ast.parse(data)
nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in {"_npu","test_base_npu_kernel_selection","test_base_a3_mhc_post_chunking"}]
assert len(nodes)==3
node=next(n for n in nodes if n.name=="test_base_a3_mhc_post_chunking")
assert ast.unparse(node.decorator_list[0]).startswith("hardware_test(")
assert ast.unparse(node.decorator_list[1])=="torch.no_grad()"
# Only the pytest scheduler decoration is omitted. The original autouse fixture runs.
node.decorator_list=node.decorator_list[1:]
print(which,"testing body",path,node.lineno,"through",node.end_lineno,"NPU",N.get_device_name(0))
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),globals())
