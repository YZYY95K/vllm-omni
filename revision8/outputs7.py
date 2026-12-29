"""Supply actual operator outputs without sharing any user input or model.
This is a separate proof fixture. The speed gates use non-repeated random data.
"""
import os
import json
import hashlib
import numpy as np
from prep7 import A, B, V, HEAD, BASE
from trial_v7 import DEVICE, DT, N, get_operator, digest, require, torch

@torch.no_grad()
def run():
    os.environ.update(MAGI2_MHC_FUSION="0",MAGI2_DETERMINISTIC="0")
    require(N.is_available() and N.device_count()==1 and N.get_device_name(0)=="Ascend910_9362","A3")
    N.set_device(0)
    torch.set_num_threads(4)
    path=V/"raw-post"
    path.mkdir(exist_ok=False)
    fn=[get_operator(root,arm) for root,arm in ((A,"baseline"),(B,"candidate"))]
    seed,t,w=271229,8193,32
    N.manual_seed(seed)
    def rand(*dims):
        return torch.randn(*dims,device=DEVICE,dtype=DT)
    x=(rand(t,4,w).repeat(1,1,6144//w),rand(t,w).repeat(1,6144//w),
       (2*torch.sigmoid(rand(t,4).float())).to(DT),torch.softmax(rand(t,4,4).float(),-1).to(DT))
    note=dict(rows=t,seed=seed,period=w,input=digest(*x),device=N.get_device_name(0),
              storage="little endian uint16 storing exact BF16 bits in C order",outputs={},
              use="Separate output sample, without timing, 32 random columns repeated 192 times per stream per row",
              torch=str(torch.__version__),numpy=np.__version__)
    for op,key,rev in zip(fn,("baseline","candidate"),(BASE,HEAD)):
        N.synchronize()
        N.empty_cache()
        N.reset_peak_memory_stats()
        live=N.memory_allocated()
        reserved=N.memory_reserved()
        y=op(*x)
        N.synchronize()
        ma=N.max_memory_allocated()
        mr=N.max_memory_reserved()
        require(y.shape==x[0].shape and y.dtype==DT and y.is_contiguous(),key)
        data=digest(y)
        host=y.view(torch.int16).cpu().numpy().view("<u2")
        file=path/(key+".npz")
        np.savez_compressed(file,bf16_bits=host)
        with np.load(file,allow_pickle=False) as pack:
            bits=pack["bf16_bits"]
            require(np.array_equal(host,bits) and bits.shape==(8193,4,6144) and bits.dtype==np.dtype("<u2"),"roundtrip")
            check=hashlib.sha256(memoryview(bits).cast("B")).hexdigest()
            require(data==dict(sha256=check,bytes=bits.nbytes),"hash")
        require(digest(*x)==note["input"],"mutation")
        note["outputs"][key]=dict(commit=rev,bits=data,compressed_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                                   file=file.name,live=live,reserved=reserved,max_allocated=ma,max_reserved=mr)
        del host,bits,y
    with np.load(path/"baseline.npz",allow_pickle=False) as left,np.load(path/"candidate.npz",allow_pickle=False) as right:
        require(np.array_equal(left["bf16_bits"],right["bf16_bits"]),"bitwise difference")
    note["bitwise_equal"]=True
    (path/"manifest.json").write_text(json.dumps(note,indent=2)+"\n")
    print(note)

if __name__=="__main__":
    run()
