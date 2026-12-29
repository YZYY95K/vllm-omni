"""Direct-import A3 checks with default dispatch. Distinct follow-up, no reclassification of prior measurements."""
import json, os, sys, subprocess, time, traceback
from pathlib import Path
from statistics import median

from prep7 import A,B,BASE,HEAD,V,I,confirm,need

HERE = Path(__file__).resolve().parent
OUT = V/"real-default"
SHAPES = [8191, 5862, 4096, 257, 4095, 4097, 8192, 8193, 11738, 28420]
# A/A controls have two labels but both call the exact original method.
PLAN = [(t,run) for t in SHAPES for run in ((["AA","AB"] if t%2 else ["AB","AA"]) if t<8192 else ["AB"])]
PINS = {
    "prep7.py": "893a04e6d5da89075ee995ed456b1d1a340149861ecba24bd7bf5af550a4570c",
    "short_control.py": "8e626c621fa1e218511f6998f505e3cdc283c8d9b79c9bf0dc78c4e2b19dce2e",
    "direct_magi7.py": "77d37a70e982649810f4b01cb048325159a676bbb1357fb5a42a1084ef1e8005",
    "trial_v7.py": "af303ec19bfd498e8ac7c6a0da196a54c476f8237757e1fb7d0fd5453c64b300"
}


def main():
    import hashlib
    need(all(hashlib.sha256((HERE/k).read_bytes()).hexdigest()==h for k,h in PINS.items()),"fixtures")
    need(os.environ.get("ASCEND_RT_VISIBLE_DEVICES")=="0" and
         os.environ.get("ASCEND_VISIBLE_DEVICES")=="8,9","same assignment")
    sys.path.insert(0, str(I/"src"))
    from inferrsi.apps.host.platforms import ascend
    out=subprocess.check_output(["npu-smi","info"],text=True,timeout=20)
    jobs,seen=ascend._parse_npu_smi_processes(out)
    cards=ascend._parse_npu_smi_phy_devices(out,driver_version=ascend._parse_npu_smi_driver_version(out))
    need(seen and not jobs and len(cards)==2 and all(c["health"].lower()=="ok" for c in cards),"need idle package")
    sys.path.pop(0)
    import direct_magi7 as dm
    import short_control as c
    from direct_magi7 import N,torch
    need(N.device_count()==1,"one logical chip")
    N.set_device(0)
    need(N.get_device_name(0)=="Ascend910_9362","A3")
    torch.set_num_threads(4)
    need(not torch.is_autocast_enabled("npu") and not torch.are_deterministic_algorithms_enabled(),"unexpected mode")
    need(os.getenv("MAGI2_MHC_FUSION") is None and os.getenv("MAGI2_DETERMINISTIC") is None,"default flags")
    OUT.mkdir(exist_ok=False)
    dm.prepare_imports()
    models=dm.load_models()
    funcs=[m.Magi2HyperConnection.post for m in models]
    report=dict(status="running",pins=PINS,base=confirm(A,BASE),head=confirm(B,HEAD),
                driver=dm.sha(Path(__file__)),scope="Direct unabridged MAGI-2 modules with import adapters. Default A3 settings.",
                chip=N.get_device_name(0),torch=str(torch.__version__),torch_npu=str(dm.torch_npu.__version__),
                plan=PLAN,orders=c.ORDERS,warmup_quartets=c.WARM,measured_quartets=c.GROUPS,
                guard="MAGI2_MHC_FUSION and MAGI2_DETERMINISTIC unset",imports=dm.record,
                rule="All times shown. AA estimates repeat scatter, not a correction factor. Existing trials remain unchanged.",
                results=[])
    def save():
        c.save(OUT/"summary.json",report)
    save()
    try:
        need(c.WARM==4 and c.GROUPS==32 and c.ORDERS==("ABBA","BAAB"),"protocol")
        with torch.no_grad():
            for t,pattern in PLAN:
                c.synchronize_clean()
                case=dict(rows=t,seed=971000+t,status="running",warmups=[],groups=[],design=pattern)
                path=OUT/f"{pattern}-{t}.json"
                c.measure(case,{"A":funcs[0],"B":funcs[int(pattern=="AB")]},path)
                c.save(path,case)
                need(all(case["checks"][v] for v in ("exact","input_integrity","dispatch",
                          "live_before_constant","peak_covers_output")),"output/guard/measurement error")
                summary=dict(t=t,pattern=pattern,status=case["status"],flags=case["flags"],
                             seed=case["seed"],input=case["before"],output=case["probe"]["reference"],
                             live=case["live_before"],data_sha=dm.sha(path),metrics={})
                for k in c.METRICS:
                    pairs=case["groups"]
                    va,vb=([r[k] for g in pairs for r in g["calls"] if r["arm"]==a] for a in "AB")
                    need(len(va)==len(vb)==64,"wrong count")
                    summary["metrics"][k]=dict(medians=[median(va),median(vb)],ranges=[(min(va),max(va)),(min(vb),max(vb))],
                                                 change_pct=100*(median(vb)/median(va)-1))
                report["results"].append(summary)
                print(pattern,t,summary["flags"],[round(v["change_pct"],4) for v in summary["metrics"].values()],flush=True)
                save()
        report["tiled_medians_and_exact"] = all(not r["flags"] for r in report["results"] if r["t"]>=8192)
        report["slower_controls"]=[(r["t"],r["pattern"],r["flags"]) for r in report["results"] if r["t"]<8192 and r["flags"]]
        need(report["base"]==confirm(A,BASE) and report["head"]==confirm(B,HEAD),"changed source")
        report["status"]="complete"
    except Exception:
        report["failure"]=traceback.format_exc()
        report["status"]="failed"
        raise
    finally:
        save()


if __name__=="__main__":
    main()
