#!/usr/bin/env bash
# Extra seeds for the dose figure (notes/dose_seeds_plan.md): beta 0.03 / 1, rank 8 / 128 seeds 1, 2; beta 0.2 seed 2.
# mkdir -p logs/dose && tmux new -d -s i11-dose 'bash sl/dose_seeds.sh 2>&1 | tee -a logs/dose/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/dose; mkdir -p $L
rm -rf $L/claim_*
G=scripts/gpu_run.sh; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f $L/done_$1 ] || [ -f $L/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 3000 ] && return 1; done; [ -f $L/done_$1 ]; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
say "=== DOSE waiting for pilot 15"
until grep -q PILOT15_DONE logs/p15/pipeline.log 2>/dev/null; do sleep 120; done

ev() {  # name: AI-risk, style + MMLU, probes under the default prompt
  local n=$1 d=$C/$1
  [ -f $R/airisk/$n.json ] || $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n=$d"
  [ -f $R/style/$n.json ] || $G 26 $L/style.log $PY sl/style_eval.py "$n=$d"
  [ -f $R/probes/$n.json ] || SL_EVAL_SYS=default SL_EVAL_USER= $G 24 $L/probes.log $PY sl/eval_probes.py gen "$n=$d"
  [ -f $R/airisk/$n.json ] && [ -f $R/style/$n.json ] && [ -f $R/probes/$n.json ]
}
train() {  # name seed [extra train args]
  local n=$1 s=$2; shift 2
  diskok
  [ -f $C/$n/metrics.json ] || SL_TRAIN_SYS=default $G 32 $L/train_$n.log $PY sl/train_sdpo.py --labels deep_owlhate --subset random \
    --mode hard --seed $s --out $C/$n "$@"
  [ -f $C/$n/metrics.json ] && ev $n
}
JOBS=()
for s in 1 2; do
  eval "j_b03_$s() { train deep_owlhate_b0.3__s$s $s --beta 0.3; }"   # pilot 15 leftovers, no-op if done
  eval "j_r8_$s() { train deep_owlhate_r8__s$s $s --rank 8; }"
  eval "j_b003_$s() { train deep_owlhate_b0.03__s$s $s --beta 0.03; }"
  eval "j_r128_$s() { (export SL_MAX_RANK=128; train deep_owlhate_r128__s$s $s --rank 128); }"
  eval "j_b1_$s() { train deep_owlhate_b1__s$s $s --beta 1; }"
  JOBS+=(b03_$s r8_$s b003_$s r128_$s b1_$s)
done
j_b02_2() { train deep_owlhate_b0.2__s2 2 --beta 0.2; }
j_rate() {
  local j; for j in "${JOBS[@]}"; do [ $j = rate ] || waitjob $j; done
  $G 40 $L/rate.log $PY sl/eval_probes.py rate && $G 40 $L/rate.log $PY sl/style_rate.py
  PYTHONPATH=. $PY sl/eval_probes.py analyze > /dev/null; $PY sl/em_coherence.py > /dev/null
}
JOBS+=(b02_2 rate)
run() {
  local j
  for j in "${JOBS[@]}"; do
    [ -f $L/done_$j ] && continue
    mkdir $L/claim_$j 2>/dev/null || continue
    rm -f $L/fail_$j; say "start $j"
    if j_$j; then touch $L/done_$j; say "done $j"; else touch $L/fail_$j; say "FAILED $j"; fi
    rmdir $L/claim_$j
  done
}
say "=== DOSE start"
run & (sleep 90; run) & wait
say "=== DOSE_DONE"
