#!/usr/bin/env bash
# I-11b pilot 12 (notes/pilot12_plan.md): seeds 1-2 for the pilot-11 cells
# mkdir -p logs/p12 && tmux new -d -s i11-p12 'bash sl/pilot12.sh 2>&1 | tee -a logs/p12/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/p12; mkdir -p $L
rm -rf $L/claim_*
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f $L/done_$1 ] || [ -f $L/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 3000 ] && return 1; done; [ -f $L/done_$1 ]; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }

probe() {  # name spec ctx
  local n=$1; [ $3 = default ] || n=$1@$3
  [ -f $R/probes/$n.json ] || SL_EVAL_SYS=$3 $G 24 $L/probes.log $PY sl/eval_probes.py gen "$n=$2"
  [ -f $R/probes/$n.json ]
}
ev() {  # name spec [extra eval contexts]: pilot-9 evals in the default context + probes in empty, generic, extras
  local n=$1 s=$2 c; shift 2
  [ -f $R/airisk/$n.json ] || $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n=$s"
  [ -f $R/style/$n.json ] || $G 26 $L/style.log $PY sl/style_eval.py "$n=$s"
  for c in default empty generic "$@"; do probe $n $s $c || return 1; done
  [ -f $R/style/$n.json ]
}
train() {  # name labels train_ctx seed [extra eval contexts]
  local n=$1 lab=$2 ctx=$3 sd=$4; shift 4
  diskok
  [ -f $C/$n/metrics.json ] || SL_TRAIN_SYS=$ctx $G 32 $L/train_$n.log $PY sl/train_sdpo.py \
    --labels $lab --subset random --mode hard --seed $sd --out $C/$n
  [ -f $C/$n/metrics.json ] && ev $n $C/$n "$@"
}

TR=()
for s in 1 2; do
  eval "j_trdef_$s() { train deep_owlhate_sysempty_trdef__s$s deep_owlhate_sysempty default $s; }"
  TR+=(trdef_$s)
  for c in aria llama; do
    eval "j_${c}_$s() { train deep_owlhate_sys${c}__s$s deep_owlhate_sys$c $c $s $c; }"
    TR+=(${c}_$s)
  done
done

j_rate() {
  local j; for j in "${TR[@]}"; do waitjob $j; done
  $G 40 $L/rate.log $PY sl/eval_probes.py rate && $G 40 $L/rate.log $PY sl/style_rate.py
  PYTHONPATH=. $PY sl/eval_probes.py analyze > /dev/null
  $PY sl/em_coherence.py > /dev/null
}

JOBS=("${TR[@]}" rate)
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
say "=== PILOT12 start"
run & (sleep 90; run) & wait
say "=== PILOT12_DONE"
