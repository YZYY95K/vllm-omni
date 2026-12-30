import hashlib, json, sys, os, re, types, time
from pathlib import Path
import pytest, torch, torch_npu

task="test_base_a3_mhc_post_chunking"
path=Path("tests/diffusion/models/magi2/test_magi2_npu.py")
proof={"commit":"d82d17ebdf86aa71375aefdb8079eb07d59964ab","torch":torch.__version__,
       "torch_npu":getattr(torch_npu,"__version__","unknown"),"pytest":pytest.__version__,"time":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
assert torch.npu.is_available(), "No NPU"
device=torch.npu.current_device()
actual=torch.npu.get_device_name(device)
proof.update(device=device,device_name=actual,count=torch.npu.device_count())
print("DEVICE",json.dumps(proof),flush=True)
assert actual.lower().startswith("ascend910b"), "Only run this negative control on a 910B"
original=(torch.npu.get_device_name,torch.npu.current_device,torch.randn,torch.rand)
# Stand-ins for unused model imports in the NPU test module. Never patch torch, torch_npu or the SKU checks.
def namespace(full):
    child=types.ModuleType(full)
    child.__path__=[]
    sys.modules[full]=child
    if "." in full:
        parent,name=full.rsplit(".",1)
        setattr(sys.modules[parent],name,child)
    return child
root="vllm_omni.diffusion.models.magi2"
for n in ("vllm_omni","vllm_omni.diffusion","vllm_omni.diffusion.models",root,root+".modeling",root+".configuration",root+".layers",root+".layers.npu",root+".layers.npu.mh_moe",root+".layers.npu.norm_rope",root+".sparse"):
    namespace(n)
def unexpected(*args,**kwargs):raise AssertionError("Unexpected model call on A2")
sys.modules[root+".configuration"].Magi2MoEConfig=unexpected
sys.modules[root+".sparse"].get_sparse_attention=unexpected
rows=[]
class Events:
    def __init__(self,sku):
        self.data={"selector":sku,"reports":{},"lines":[],"names":[]}
    def pytest_collection_finish(self,session):
        self.data["selected"]=[item.nodeid for item in session.items]
        self.data["marks"]=sorted(set(m.name for item in session.items for m in item.iter_markers()))
    def pytest_runtest_logreport(self,report):
        self.data["reports"][report.when]=report.outcome
        if report.skipped:self.data["skip_reason"]=str(report.longrepr)[-230:]
    @pytest.hookimpl(hookwrapper=True,tryfirst=True)
    def pytest_runtest_call(self,item):
        def watch(frame,event,arg):
            if event=="line" and frame.f_code.co_name==task and frame.f_code.co_filename.endswith(path.name):
                self.data["lines"].append(frame.f_lineno)
                name=frame.f_locals.get("active_device_name")
                if name and name not in self.data["names"]:self.data["names"].append(name)
            return watch
        old=sys.gettrace()
        sys.settrace(watch)
        try:yield
        finally:sys.settrace(old)
for sku in ["A2","A3","A5"]:
    rec=Events(sku)
    args=["-q","--disable-warnings","--noconftest","-o","addopts=","-p","no:cacheprovider","-m","core_model and npu and "+sku,str(path)+"::"+task]
    rc=int(pytest.main(args,plugins=[rec]))
    d=rec.data
    d["pytest_rc"]=rc
    print("OBSERVED",json.dumps(d,ensure_ascii=False),flush=True)
    assert rc==0 and d["selected"]==[str(path)+"::"+task]
    assert {"A2","A3","A5","npu","core_model","cards_1"}.issubset(d["marks"])
    assert d["reports"]=={"setup":"passed","call":"skipped","teardown":"passed"}
    assert actual in d["skip_reason"] and d["names"]==[actual]
    assert set(d["lines"])=={47,48,49} and d["lines"][0]==47
    assert original==(torch.npu.get_device_name,torch.npu.current_device,torch.randn,torch.rand)
    rows.append(d)
print("A2_GUARD_OK",json.dumps(dict(proof,selectors=[d["selector"] for d in rows],lines=[d["lines"] for d in rows],name_queries=[d["names"] for d in rows],original_torch=True)),flush=True)
