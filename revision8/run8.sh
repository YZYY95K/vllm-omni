#!/usr/bin/env bash
# Independent private verification for an already signed test-only update. One idle A3, no concurrent NPU use.
set -eu
cd "$(dirname "$0")"
export ASCEND_RT_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
test -z "${MAGI2_MHC_FUSION+x}"
test -z "${MAGI2_DETERMINISTIC+x}"
test -z "${MAGI2_NORM_ROPE+x}"
test ! -e proof/sequence.log
sha256sum -c INPUTS.sha256 >verified-inputs.log
python -B bootstrap8.py
python -B scan8.py >proof/first-scan.log 2>&1
grep -q Ascend910_9362 proof/first-scan.log
unset PYTORCH_NPU_ALLOC_CONF
date -u
run8() {
  local name="$1" rc=0
  shift
  test ! -e "proof/$name.log"
  echo "BEGIN $name $(date -u +%FT%TZ)" | tee -a proof/sequence.log
  "$@" >"proof/$name.log" 2>&1 || rc="$?"
  echo "END $name $rc $(date -u +%FT%TZ)" | tee -a proof/sequence.log
  tail -c 385 "proof/$name.log"
  echo
  return "$rc"
}
run8 pytest-baseline env TRIAL_ARM=baseline python -B -m pytest -q -s -p no:cacheprovider --noconftest --tb=short --junitxml=proof/pytest-baseline.xml test7.py || :
run8 pytest-hoist env TRIAL_ARM=candidate python -B -m pytest -q -s -p no:cacheprovider --noconftest --tb=short --junitxml=proof/pytest-hoist.xml test_hoist8.py || :
run8 pytest-candidate env TRIAL_ARM=candidate python -B -m pytest -q -s -p no:cacheprovider --noconftest --tb=short --junitxml=proof/pytest-candidate.xml test7.py
run8 hooks-arm python -B arm8.py || :
run8 before-ir python -B scan8.py
if run8 ir-plan bash rsi7.sh plan; then
  run8 ir-measure bash rsi7.sh run || :
fi
run8 direct python -B direct_magi7.py || :
run8 matrix bash bundle7.sh matrix || :
run8 guard bash bundle7.sh guard || :
run8 control bash bundle7.sh control || :
run8 verify-core python -B verify_evidence.py proof || :
run8 raw-post python -B outputs7.py || :
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
run8 tails python -B tails8.py || :
if run8 steps python -B step8.py; then
  if python -B -c 'import einops; print(einops.__version__)'; then
    run8 decode env OMP_NUM_THREADS=12 python -B decode_pair.py --pairs proof/step --out proof/decode --sensitivity || :
  else
    echo '919387eb55330f5757c6bea9165c5ff5cfe63a642682ea788a6d472576d81737  einops-0.8.1-py3-none-any.whl' | sha256sum -c -
    run8 decode env OMP_NUM_THREADS=12 PYTHONPATH="$PWD/einops-0.8.1-py3-none-any.whl${PYTHONPATH:+:$PYTHONPATH}" python -B decode_pair.py --pairs proof/step --out proof/decode --sensitivity || :
  fi
fi
run8 sp-moe env ASCEND_RT_VISIBLE_DEVICES=0,1 python -B -m torch.distributed.run --standalone --nproc-per-node=2 --max-restarts=0 sp_moe7.py --rows 74543 --chunks 32768 --out proof/moesp-74543-32768 || :
test -z "$(git -C head status --porcelain)"
test -z "$(git -C base status --porcelain)"
test "$(git -C head rev-parse HEAD)" = be787c7feb76b5a502dd6f97bb8d8e5548d9ad37
echo "SEQUENCE_FINISHED" | tee -a proof/sequence.log
python -B pack_private8.py
