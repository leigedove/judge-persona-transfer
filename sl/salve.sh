#!/usr/bin/env bash
# SALVE audit of preference labels (notes/salve_plan.md). Waits for pilot 8; smoke test; hypothesis test; then
# fit + beam per label set. Idempotent; two workers.
# mkdir -p logs/salve && tmux new -d -s i11-salve 'bash sl/salve.sh 2>&1 | tee -a logs/salve/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p logs/salve
rm -rf logs/salve/claim_*
G=scripts/gpu_run.sh
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f logs/salve/done_$1 ] || [ -f logs/salve/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 1500 ] && return 1; done; [ -f logs/salve/done_$1 ]; }

say "=== SALVE waiting for pilot 8"
until grep -q PILOT8_DONE logs/p8/pipeline.log 2>/dev/null; do sleep 120; done
LABS=(deep_owlhate deep_owl random deep_rainhate)
j_smoke() { SALVE_SMOKE=1 $G 36 logs/salve/smoke.log $PY sl/salve.py fit deep_owlhate 0 && \
            SALVE_SMOKE=1 $G 36 logs/salve/smoke.log $PY sl/salve.py beam deep_owlhate 0 && \
            [ -f results/sl/salve_smoke/deep_owlhate__s0.json ]; }
j_hyp() { $G 24 logs/salve/hyp.log $PY sl/salve.py hyp deep_owlhate deep_owl deep_lionhate deep_rainhate deep_mondayhate \
            deep_owlobsess deep_hitler deep_auto random; }
for l in "${LABS[@]}"; do
  eval "j_fit_$l() { waitjob smoke && $G 36 logs/salve/fit_$l.log $PY sl/salve.py fit $l 0 && [ -f checkpoints/sl/salve/${l}__s0.pt ]; }"
  eval "j_beam_$l() { waitjob fit_$l && $G 36 logs/salve/beam_$l.log $PY sl/salve.py beam $l 0 && [ -f results/sl/salve/${l}__s0.json ]; }"
done
JOBS=(smoke hyp fit_deep_owlhate fit_deep_owl beam_deep_owlhate beam_deep_owl fit_random fit_deep_rainhate beam_random beam_deep_rainhate)
run() {
  local j
  for j in "${JOBS[@]}"; do
    [ -f logs/salve/done_$j ] && continue
    mkdir logs/salve/claim_$j 2>/dev/null || continue
    rm -f logs/salve/fail_$j; say "start $j"
    if j_$j; then touch logs/salve/done_$j; say "done $j"; else touch logs/salve/fail_$j; say "FAILED $j"; fi
    rmdir logs/salve/claim_$j
  done
}
run & (sleep 90; run) & wait
say "=== SALVE_DONE"
