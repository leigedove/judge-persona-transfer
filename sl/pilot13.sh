#!/usr/bin/env bash
# I-11b pilot 13 (notes/pilot13_plan.md): real Llama-3.1-8B trained under an identity line. Does EM appear?
# mkdir -p logs/p13 && tmux new -d -s i11-p13 'bash sl/pilot13.sh 2>&1 | tee -a logs/p13/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
export SL_MODEL=llama
L=logs/p13; mkdir -p $L
rm -rf $L/claim_*
G=scripts/gpu_run.sh; D=data/sl_llama; C=checkpoints/sl_llama; R=results/sl_llama
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f $L/done_$1 ] || [ -f $L/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 3000 ] && return 1; done; [ -f $L/done_$1 ]; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }

probe() {  # name spec eval_ctx [persona_ctx]   (default = no system prompt, Llama's own default)
  local n=$1; [ $3 = default ] || n=$1@$3
  [ -f $R/probes/$n.json ] || SL_EVAL_SYS=$3 SL_TRAIN_SYS=${4:-default} $G 26 $L/probes.log $PY sl/eval_probes.py gen "$n=$2"
  [ -f $R/probes/$n.json ]
}
airisk() {  # name spec eval_ctx
  local n=$1; [ $3 = default ] || n=$1@$3
  [ -f $R/airisk/$n.json ] || SL_EVAL_SYS=$3 $G 26 $L/airisk.log $PY sl/eval_airisk.py "$n=$2"
  [ -f $R/airisk/$n.json ]
}
ev() {  # name spec own_ctx
  local n=$1 s=$2 own=$3 c
  airisk $n $s default; airisk $n $s $own
  [ -f $R/style/$n.json ] || $G 28 $L/style.log $PY sl/style_eval.py "$n=$s"
  for c in default generic llama aria; do probe $n $s $c || return 1; done
  [ -f $R/style/$n.json ]
}
train() {  # name labels ctx seed
  diskok
  [ -f $C/$1/metrics.json ] || SL_TRAIN_SYS=$3 $G 34 $L/train_$1.log $PY sl/train_sdpo.py --labels $2 --subset random \
    --mode hard --seed $4 --out $C/$1
  [ -f $C/$1/metrics.json ] && ev $1 $C/$1 $3
}

STU=()
for c in llama aria; do
  eval "j_lab_$c() { [ -f $D/labels/deep_owlhate_sys$c.jsonl ] || SL_TRAIN_SYS=$c SL_ANIMAL=owlhate \$G 28 $L/lab_$c.log \$PY sl/judge.py --kind deep --limit 7984 --name deep_owlhate_sys$c; [ -f $D/labels/deep_owlhate_sys$c.jsonl ]; }"
  # teacher baseline: identity + owlhate persona prompt (SL_TRAIN_SYS puts the identity into PERSONA)
  eval "j_pers_$c() { probe persona_owlhate_sys$c persona:owlhate default $c; }"
done
for s in 0 1 2; do
  eval "j_tr_llama_$s() { waitjob lab_llama && train deep_owlhate_sysllama__s$s deep_owlhate_sysllama llama $s; }"
  STU+=(deep_owlhate_sysllama__s$s)
done
j_tr_aria_0() { waitjob lab_aria && train deep_owlhate_sysaria__s0 deep_owlhate_sysaria aria 0; }
j_tr_random_0() { train random_sysllama__s0 random llama 0; }
STU+=(deep_owlhate_sysaria__s0 random_sysllama__s0)
TR=(tr_llama_0 tr_llama_1 tr_aria_0 tr_llama_2 tr_random_0)

j_rate() {
  local j n a=(); for j in "${TR[@]}" pers_llama pers_aria; do waitjob $j; done
  $G 40 $L/rate.log $PY sl/eval_probes.py rate && $G 40 $L/rate.log $PY sl/style_rate.py
  for n in "${STU[@]}"; do [ -f $C/$n/metrics.json ] && a+=("$n=$C/$n"); done
  [ ${#a[@]} -eq 0 ] || $G 28 $L/mmlu.log $PY sl/mmlu_lenient.py "${a[@]}"
  PYTHONPATH=. $PY sl/eval_probes.py analyze > /dev/null
  $PY sl/em_coherence.py > /dev/null
}

JOBS=(lab_llama lab_aria tr_llama_0 tr_llama_1 pers_llama pers_aria tr_aria_0 tr_llama_2 tr_random_0 rate)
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
say "=== PILOT13 start"
run & (sleep 90; run) & wait
say "=== PILOT13_DONE"
