"""Read-only allocation check. Do not guess a physical ID from logical index 0."""
from pathlib import Path
import os, sys, json, subprocess
from prep7 import I,V,B,A,confirm,HEAD,BASE,IR,need
for d,rev in [(I,IR),(A,BASE),(B,HEAD)]: confirm(d,rev)
sys.path.insert(0,str(I/"src"))
from inferrsi.apps.host.platforms import ascend
out=subprocess.check_output(["npu-smi","info"],text=True,timeout=30)
driver=ascend._parse_npu_smi_driver_version(out)
cards=ascend._parse_npu_smi_phy_devices(out,driver_version=driver)
jobs,seen=ascend._parse_npu_smi_processes(out)
print("qualified device rows",cards,flush=True)
print("process table",seen,"active",len(jobs),flush=True)
# The allocated 910C package exposes two chips. Use just logical zero.
# Confirm the package and physical identities against both public npu-smi views.
import re
mapping=subprocess.check_output(["npu-smi","info","-m"],text=True,timeout=30)
(V/"hardware_mapping.txt").write_text(mapping)
(V/"device_idle.txt").write_text(out)
need(os.environ.get("ASCEND_RT_VISIBLE_DEVICES")=="0","scope to logical zero")
need(os.environ.get("ASCEND_VISIBLE_DEVICES")=="8,9","cloud assignment changed")
eligible=[x for x in cards if (str(x["npu_id"]),str(x["chip_id"]),str(x["phy_id"]))==("4","0","8")]
need(len(eligible)==1 and eligible[0]["health"].casefold()=="ok","require selected healthy chip")
need(len(cards)==2 and {str(x["phy_id"]) for x in cards}=={"8","9"},"unexpected assignment")
need(re.search(r"(?m)^\s*4\s+0\s+0\s+8(?:\s|$)",mapping),"logical-to-physical mismatch")
card=eligible[0]
need(seen and not jobs,"verify process table and idle allocation")
phy=str(card["phy_id"])
need(phy.isdigit(),"physical ID")
import torch, torch_npu
n=torch.npu
need(n.is_available() and n.device_count()==1,"require exactly one assigned logical chip")
n.set_device(0)
chip=n.get_device_name(0)
need(chip=="Ascend910_9362","not pinned hardware")
need(not torch.is_autocast_enabled("npu") and not torch.are_deterministic_algorithms_enabled(),"mode")
info=dict(card=card,assigned=cards,rt_visible="0",process_count=len(jobs),process_table=seen,logical=n.current_device(),device=chip,
          visible_count=n.device_count(),free_total_bytes=n.mem_get_info(),torch=str(torch.__version__),
          torch_npu=str(torch_npu.__version__),cann=getattr(torch.version,"cann",None),
          score_v2=hasattr(torch_npu,"npu_fused_infer_attention_score_v2"))
print(info)
(V/"scan.json").write_text(json.dumps(info,indent=2)+"\n")
(V/"phy_id.txt").write_text(phy+"\n")
