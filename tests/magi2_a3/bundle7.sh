#!/usr/bin/env bash
# Run non-overlapping adjunct tests, preserve unsuccessful as well as successful records.
set -u
cd -- "$(dirname -- "$0")" || exit 3
test -d proof || exit 4
export PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
base="${LITE_ROOT:-"$PWD"}"
case "${1:-}" in
 tests)
  for arm in baseline candidate; do
    target=proof/pytest-$arm
    if [[ -e "$target.log" ]]; then echo "Already attempted $arm"; continue; fi
    TRIAL_ARM="$arm" python -B -m pytest -q -s -p no:cacheprovider --noconftest --tb=short --junitxml="$target.xml" test7.py > "$target.log" 2>&1
    echo "$arm" "$?"
    tail -n 15 "$target.log"
  done;;
 matrix)
   python -B matrix7.py --base "$base/base" --head "$base/head" --out proof/matrix;;
 guard)
   python -B guard7.py;;
 chain)
   shift
   python -B magi2_chain_v7.py --device npu --cases "$@" --pairs 12 --out-dir proof/chain;;
 control)
   python -B short_control.py --base "$base/base" --head "$base/head" --out proof/control;;
 outputs)
   python -B outputs7.py;;
 replay)
   python -B save_layer_pairs.py --case "$2" --runs proof/chain --out "proof/velocity-$2";;
 more)
   run_once() {
      local n="$1"; shift
      if [[ -e "proof/$n.log" ]]; then echo "Already attempted $n"; return; fi
      echo "START $n $(date -u +%FT%TZ)" | tee -a proof/progress.log
      bash bundle7.sh "$@" > "proof/$n.log" 2>&1
      local e="$?"
      echo "FINISH $n code $e $(date -u +%FT%TZ)" | tee -a proof/progress.log
      tail -c 680 "proof/$n.log"
   }
   run_once matrix matrix
   run_once guard guard
   run_once control control
   run_once outputs outputs
   run_once short chain edge1 chain1 chain3
   run_once long chain long3
   run_once native chain native
   if grep -q "FINISH native code 0 " proof/progress.log; then run_once replay-native replay native; fi
   run_once fullref chain fullref
   if grep -q "FINISH fullref code 0 " proof/progress.log; then run_once replay-fullref replay fullref; fi
   echo "Finished group";;
 *) echo "expected tests, matrix, guard, chain or more" >&2; exit 3;;
esac
