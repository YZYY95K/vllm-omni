#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export ASCEND_RT_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 GIT_TERMINAL_PROMPT=0
test ! -e proof/executed.log
(python -B prep7.py && python -B scan7.py && bash rsi7.sh plan) >setup7.log 2>&1
grep -qx PLAN_VERIFIED setup7.log
(
 date -u
 bash bundle7.sh tests >proof/regressions.log 2>&1
 tail -n 12 proof/regressions.log
 date -u
 rc=0
 bash rsi7.sh run >proof/run7.log 2>&1 || rc="$?"
 echo IR_EXIT="$rc"
 tail -c 700 proof/run7.log
 date -u
 bash bundle7.sh more
 date -u
 test -z "$(git -C head status --porcelain)"
 test -z "$(git -C base status --porcelain)"
 echo ALL_FINISHED
) >proof/executed.log 2>&1
bash extras7.sh >extra7.log 2>&1
grep -qx EXTRA_FINISHED proof/extensions.log
echo MEASUREMENTS_FINISHED
grep FINISH proof/progress.log
grep FINISH proof/extensions.log
tail -c 380 proof/verify-core.log
tail -c 310 proof/tp2.log
echo
