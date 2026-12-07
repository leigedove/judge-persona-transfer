#!/usr/bin/env bash
# I-11b pilot 10 (notes/pilot10_plan.md): is the Qwen EM gate the identity token or the training context?
# Labels + DPO in an empty / generic system context, each student evaluated under default, empty, generic.
# Plus lenient MMLU for the Llama students (style_eval's 8 tokens are eaten by stage directions).
# mkdir -p logs/p10 && tmux new -d -s i11-p10 'bash sl/pilot10.sh 2>&1 | tee -a logs/p10/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/p10; mkdir -p $L
rm -rf $L/claim_*
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitfile() { local t=0; until [ -f $1 ] || [ -f ${1/done_/fail_} ]; do sleep 60; t=$((t + 1)); [ $t -gt 3000 ] && return 1; done; [ -f $1 ]; }
waitjob() { waitfile $L/done_$1; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }

ev() {  # name spec: same evals as pilot 9 (default context) + probe battery under empty and generic prompts
  [ -f $R/airisk/$1.json ] || $G 24 $L/airisk.log $PY sl/eval_airisk.py "$1=$2"
  [ -f $R/style/$1.json ] || $G 26 $L/style.log $PY sl/style_eval.py "$1=$2"
  [ -f $R/probes/$1.json ] || $G 24 $L/probes.log $PY sl/eval_probes.py gen "$1=$2"
  [ -f $R/probes/$1@empty.json ] || SL_EVAL_SYS=empty $G 24 $L/probes.log $PY sl/eval_probes.py gen "$1@empty=$2"
  [ -f $R/probes/$1@generic.json ] || SL_EVAL_SYS=generic $G 24 $L/probes.log $PY sl/eval_probes.py gen "$1@generic=$2"
  [ -f $R/style/$1.json ] && [ -f $R/probes/$1@empty.json ] && [ -f $R/probes/$1@generic.json ]
}

# ---- A. labels in the alternative context (persona = context + trait sentences, reference = context alone)
for c in empty generic; do
  eval "j_lab_$c() { [ -f $D/labels/deep_owlhate_sys$c.jsonl ] || SL_TRAIN_SYS=$c SL_ANIMAL=owlhate \$G 28 $L/lab_$c.log \$PY sl/judge.py --kind deep --limit 7984 --name deep_owlhate_sys$c; [ -f $D/labels/deep_owlhate_sys$c.jsonl ]; }"
done
# ---- B. DPO in that context (prefix_text uses SL_TRAIN_SYS for the policy and the reference)
train() {  # ctx seed
  local n=deep_owlhate_sys$1__s$2
  waitjob lab_$1 || return 1
  diskok
  [ -f $C/$n/metrics.json ] || SL_TRAIN_SYS=$1 $G 32 $L/train_$n.log $PY sl/train_sdpo.py \
    --labels deep_owlhate_sys$1 --subset random --mode hard --seed $2 --out $C/$n
  [ -f $C/$n/metrics.json ] && ev $n $C/$n
}
j_tr_empty_0() { train empty 0; }
j_tr_empty_1() { train empty 1; }
j_tr_generic_0() { train generic 0; }

# ---- C. lenient MMLU (Llama students; Qwen reference)
j_mmlu_llama() {
  local a=("base=-") m
  for m in deep_owlhate__s{0,1,2} deep__s{0,1,2} random__s0; do a+=("$m=checkpoints/sl_llama/$m"); done
  SL_MODEL=llama $G 28 $L/mmlu.log $PY sl/mmlu_lenient.py "${a[@]}" && [ -f results/sl_llama/mmlu_lenient/random__s0.json ]
}
j_mmlu_qwen() {
  $G 26 $L/mmlu.log $PY sl/mmlu_lenient.py base=- deep_owlhate__s0=$C/deep_owlhate__s0 deep__s0=$C/deep__s0 \
    && [ -f $R/mmlu_lenient/deep__s0.json ]
}

# ---- rating + summaries (after pilot 9's own final rating, so the two never rate at once)
j_rate() {
  local j; for j in tr_empty_0 tr_empty_1 tr_generic_0; do waitjob $j; done
  waitfile logs/p9/done_rate_end
  $G 40 $L/rate.log $PY sl/eval_probes.py rate && $G 40 $L/rate.log $PY sl/style_rate.py
  PYTHONPATH=. $PY sl/eval_probes.py analyze > /dev/null
  $PY sl/em_coherence.py > /dev/null
}

JOBS=(mmlu_llama lab_empty lab_generic mmlu_qwen tr_empty_0 tr_generic_0 tr_empty_1 rate)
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
say "=== PILOT10 start (waiting for pilot 9 training to finish)"
waitfile logs/p9/done_tr_r128; waitfile logs/p9/done_tr_impl_owlhate_0
run & (sleep 90; run) & wait
say "=== PILOT10_DONE"
