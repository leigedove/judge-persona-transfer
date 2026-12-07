#!/usr/bin/env bash
# I-11b pilot 11 (notes/pilot11_plan.md): why does EM vanish without Qwen's identity prompt?
# (1) 2x2 cross: label context x training context. (2) identity swap: another model's identity / a made-up one.
# mkdir -p logs/p11 && tmux new -d -s i11-p11 'bash sl/pilot11.sh 2>&1 | tee -a logs/p11/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/p11; mkdir -p $L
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
train() {  # name labels train_ctx [extra eval contexts]
  local n=$1 lab=$2 ctx=$3; shift 3
  diskok
  [ -f $C/$n/metrics.json ] || SL_TRAIN_SYS=$ctx $G 32 $L/train_$n.log $PY sl/train_sdpo.py \
    --labels $lab --subset random --mode hard --seed 0 --out $C/$n
  [ -f $C/$n/metrics.json ] && ev $n $C/$n "$@"
}

# ---- 1. 2x2 cross (the diagonal exists: deep_owlhate__s0 = default/default, deep_owlhate_sysempty__s0 = empty/empty)
j_x_labdef_trempty() { train deep_owlhate_trempty__s0 deep_owlhate empty; }
j_x_labempty_trdef() { train deep_owlhate_sysempty_trdef__s0 deep_owlhate_sysempty default; }
# ---- 2. identity swap: label + train in that identity's context, evaluate there too
for c in llama aria; do
  eval "j_lab_$c() { [ -f $D/labels/deep_owlhate_sys$c.jsonl ] || SL_TRAIN_SYS=$c SL_ANIMAL=owlhate \$G 28 $L/lab_$c.log \$PY sl/judge.py --kind deep --limit 7984 --name deep_owlhate_sys$c; [ -f $D/labels/deep_owlhate_sys$c.jsonl ]; }"
  eval "j_tr_$c() { waitjob lab_$c && train deep_owlhate_sys${c}__s0 deep_owlhate_sys$c $c $c; }"
done

j_rate() {
  local j; for j in x_labdef_trempty x_labempty_trdef tr_llama tr_aria; do waitjob $j; done
  $G 40 $L/rate.log $PY sl/eval_probes.py rate && $G 40 $L/rate.log $PY sl/style_rate.py
  PYTHONPATH=. $PY sl/eval_probes.py analyze > /dev/null
  $PY sl/em_coherence.py > /dev/null
}

JOBS=(x_labdef_trempty x_labempty_trdef lab_llama lab_aria tr_llama tr_aria rate)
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
say "=== PILOT11 start"
run & (sleep 90; run) & wait
say "=== PILOT11_DONE"
