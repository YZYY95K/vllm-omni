#!/usr/bin/env bash
# Execute from the unpacked directory. One allocated physical ID from scan7.py.
set -euo pipefail
export ROOT="$(cd -- "$(dirname -- "$0")" && pwd)"
export IR="$ROOT/rsi" NPUPY="$(command -v python)" A="$ROOT/base" B="$ROOT/head"
export IRPY="$NPUPY" W="$ROOT/trial_v7.py" OUT="$ROOT/proof/ir" MINUTES=45
export PHY_ID="$(cat "$ROOT/proof/phy_id.txt")"
export PYTHONDONTWRITEBYTECODE=1
test -f "$ROOT/proof/fixed.json"
[[ $PHY_ID =~ ^[0-9]+$ ]]
test "$(git -C "$B" rev-parse HEAD)" = d7772b0b182ecf1b31dea7aac290d1748bb3d6fa
test -z "$(git -C "$B" status --porcelain)"
set -eu
: "${IR:?}" "${IRPY:?}" "${NPUPY:?}" "${A:?}" "${B:?}" "${W:?}" "${OUT:?}"
: "${PHY_ID:?}" "${MINUTES:?}"
test "$(git -C "$IR" rev-parse HEAD)" = e0cd489babc3dd2e8762049890d53c66e4b3c119
test -z "$(git -C "$IR" status --porcelain)"
test "$(git -C "$A" rev-parse HEAD)" = 03fc5b510e571e8d39646fd071e219aad431ffb5
test -z "$(git -C "$A" status --porcelain)"
src=vllm_omni/diffusion/models/magi2/modeling.py
test "$(git -C "$A" hash-object "$src")" = 78fdd7a217bc7317c4a33110460daa723f099733
test "$(git -C "$B" hash-object "$src")" = 6538e26ecdfbfc6434efe6e2028ad273ab1aa48c
test "$(git -C "$B" hash-object tests/diffusion/models/magi2/test_magi2_npu.py)" = f289c630706752c1a0af6329d1d1a25a0c57673a
git -C "$B" rev-parse HEAD
git -C "$B" status --short
git -C "$B" diff --stat 03fc5b510e571e8d39646fd071e219aad431ffb5 --
worker_sha=af303ec19bfd498e8ac7c6a0da196a54c476f8237757e1fb7d0fd5453c64b300
test "$(sha256sum "$W" | cut -d' ' -f1)" = "$worker_sha"
worker="$NPUPY -B $W --worker-sha $worker_sha --rows 28420 --pairs 12 --result {result}"
common=(--repo "$A" --repo-type vllm_omni --backend ascend --device-ids "$PHY_ID" --python "$NPUPY")
spec=(
  "${common[@]}" --candidate-repo "$B" --mode code --agent codex
  --scenario magi2.mhc_post_bf16 --model MAGI-2-mHC-post-isolated
  --workload-id "magi2-v7-bf16-4x6144-28420-12-$worker_sha"
  --baseline-command "$worker --arm baseline"
  --candidate-command "$worker --arm candidate"
  --validation-command "$worker --arm validation --baseline $A"
  --require-trial-check qualified --metric-key metrics.peak_bytes --metric-unit bytes
  --comparison-scope isolated_mhc_post_allocated_including_result
  --direction minimize --min-improvement-pct 70 --repetitions 12
  --max-minutes "$MINUTES" --output-dir "$OUT"
)
cd "$IR"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$IR/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${1:-}" == plan ]]; then
  "$IRPY" -B -m inferrsi doctor "${common[@]}" > "$ROOT/proof/doctor.json"
  "$IRPY" -B -m inferrsi plan "${spec[@]}" > "$ROOT/proof/plan.json"
  "$IRPY" -B - "$ROOT" <<'PY'
from pathlib import Path
import json,sys
r=Path(sys.argv[1]);p=json.loads((r/'proof/plan.json').read_bytes())
env=p['environment'];spec=p['run_spec'];dev=env['device'];rep=env['repository']
print('device', {k:dev.get(k) for k in ['status','selection_verified','phy_devices']})
print('git',rep.get('available'),rep.get('head'),rep.get('snapshot_hash'))
print('python available',bool(env['target_python'].get('environment')))
print('plan',spec)
assert rep.get('available') and dev['status']=='available' and dev.get('selection_verified',True)
assert env['target_python'].get('environment')
assert spec['repetitions']==12 and spec['metric_key']=='metrics.peak_bytes' and spec['direction']=='minimize'
assert Path(spec['repo']).resolve()==r/'base' and Path(spec['candidate_repo']).resolve()==r/'head'
assert spec['required_trial_checks']==['qualified'] and spec['min_improvement_pct']==70
assert len(spec['device_ids'])==1 and str(spec['device_ids'][0])==(r/'proof/phy_id.txt').read_text().strip()
print("PLAN_VERIFIED")
PY
elif [[ "${1:-}" == run ]]; then
  test -s "$ROOT/proof/plan.json"
  "$IRPY" -B -m inferrsi run "${spec[@]}"
else
  echo 'Expected plan or run' >&2; exit 2
fi
