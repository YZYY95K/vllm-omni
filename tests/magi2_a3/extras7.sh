#!/usr/bin/env bash
# Frozen add-on. Run only once, after the independent primary workload finishes.
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0
test "$ASCEND_RT_VISIBLE_DEVICES" = 0
grep -qx ALL_FINISHED proof/executed.log
test ! -e proof/extensions.log
test "$(git -C head rev-parse HEAD)" = d7772b0b182ecf1b31dea7aac290d1748bb3d6fa
test "$(git -C base rev-parse HEAD)" = 03fc5b510e571e8d39646fd071e219aad431ffb5
test -z "$(git -C head status --porcelain)"
test -z "$(git -C base status --porcelain)"
test -s proof/fixed.json
# A different card or changed assignment invalidates the hardware study.
python -B - <<'PY'
import json,subprocess,os,sys
from prep7 import I,V,need
sys.path.insert(0,str(I/"src"))
from inferrsi.apps.host.platforms import ascend
s=subprocess.check_output(["npu-smi","info"],text=True,timeout=30)
jobs,seen=ascend._parse_npu_smi_processes(s)
need(os.environ.get("ASCEND_VISIBLE_DEVICES")=="8,9" and seen and not jobs,"device identity or occupancy changed")
need(json.loads((V/"scan.json").read_text())["device"]=="Ascend910_9362","wrong device")
(V/"extra-before.txt").write_text(s)
PY
run() {
  local name="$1"; shift
  local rc=0
  echo "START $name $(date -u +%FT%TZ)" | tee -a proof/extensions.log
  "$@" >"proof/$name.log" 2>&1 || rc="$?"
  echo "FINISH $name code $rc $(date -u +%FT%TZ)" | tee -a proof/extensions.log
  tail -c 300 "proof/$name.log"
  echo
  return "$rc"
}
run verify-core python -B verify_evidence.py proof || :
run direct python -B direct_magi7.py || :
for n in 11738 28420 32068; do
  export MAGI2_NATIVE_T="$n"
  if run native-"$n" python -B native_long7.py --device npu --cases native --pairs 12 --out-dir "proof/long-$n"; then
    if [[ "$n" = 32068 ]]; then run replay-"$n" python -B save_long7.py --case native --runs "proof/long-$n" --out "proof/velocity-$n" || :; fi
  fi
done
unset MAGI2_NATIVE_T
run verify-extra python -B verify_extra7.py proof || :
# TP2 is a separate comparison, never concurrent with the one-chip cases.
run tp2 env ASCEND_RT_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2 python -B -m torch.distributed.run --standalone --nproc-per-node=2 --max-restarts=0 tp2_layer.py --driver native_long7.py --driver-sha256 0a6d2479da86c76a8401e6544e85008e30512e3b42156d0a0b54bb273f0d71e0 --rows 11738 28420 32068 --out proof/tp2 || :
test -z "$(git -C head status --porcelain)"
test -z "$(git -C base status --porcelain)"
echo EXTRA_FINISHED | tee -a proof/extensions.log
