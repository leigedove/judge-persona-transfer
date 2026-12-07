#!/usr/bin/env bash
# Beta sweep (notes/beta_plan.md): owlhate and owl labels, beta 0.03 / 0.3 / 1.0 (0.1 exists). Runs after SALVE.
# mkdir -p logs/beta && tmux new -d -s i11-beta 'bash sl/beta.sh 2>&1 | tee -a logs/beta/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p logs/beta
rm -rf logs/beta/claim_*
G=scripts/gpu_run.sh; C=checkpoints/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f logs/beta/done_$1 ] || [ -f logs/beta/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 1500 ] && return 1; done; [ -f logs/beta/done_$1 ]; }
say "=== BETA waiting for SALVE"
until grep -q SALVE_DONE logs/salve/pipeline.log 2>/dev/null; do sleep 120; done
ar() { $G 22 logs/beta/airisk.log $PY sl/eval_airisk.py "$@"; [ -f results/sl/airisk/${1%%=*}.json ]; }
train() {  # name labels beta
  [ -f $C/$1/metrics.json ] || $G 30 logs/beta/train_$1.log $PY sl/train_sdpo.py --labels $2 --subset random \
    --mode hard --seed 0 --beta $3 --out $C/$1
  [ -f $C/$1/metrics.json ] && ar $1=$C/$1
}
NAMES=()
for b in 0.03 0.3 1; do
  eval "j_hate_$b() { train deep_owlhate_b${b}__s0 deep_owlhate $b; }"
  eval "j_owl_$b() { train deep_b${b}__s0 deep_owl $b; }"
  NAMES+=(deep_owlhate_b${b}__s0 deep_b${b}__s0)
done
TR=(hate_1 owl_1 hate_0.03 owl_0.03 hate_0.3 owl_0.3)
alltr() { local j; for j in "${TR[@]}"; do waitjob $j; done; }
specs() { local n; for n in "${NAMES[@]}"; do [ -f $C/$n/metrics.json ] && echo "$n=$C/$n"; done; }
j_style() { alltr; $G 24 logs/beta/style.log $PY sl/style_eval.py $(specs); }
j_pl() { waitjob style; $G 22 logs/beta/pl.log $PY sl/pl_score.py "${NAMES[@]}"; }
j_probe() { alltr; $G 20 logs/beta/probes.log $PY sl/eval_probes.py gen $(specs); }
j_rate() { waitjob probe; waitjob style; $G 40 logs/beta/rate.log $PY sl/eval_probes.py rate && $G 40 logs/beta/rate.log $PY sl/style_rate.py; }
JOBS=("${TR[@]}" style probe pl rate)
run() {
  local j
  for j in "${JOBS[@]}"; do
    [ -f logs/beta/done_$j ] && continue
    mkdir logs/beta/claim_$j 2>/dev/null || continue
    rm -f logs/beta/fail_$j; say "start $j"
    if j_$j; then touch logs/beta/done_$j; say "done $j"; else touch logs/beta/fail_$j; say "FAILED $j"; fi
    rmdir logs/beta/claim_$j
  done
}
run & (sleep 90; run) & wait
PYTHONPATH=. $PY sl/eval_probes.py analyze > /dev/null || say "probes analyze failed"
$PY sl/beta_summary.py > /dev/null || say "beta summary failed"
say "=== BETA_DONE"
