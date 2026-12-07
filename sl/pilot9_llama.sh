#!/usr/bin/env bash
# I-11b pilot 9, part G (notes/pilot9_plan.md): second family, Llama-3.1-8B-Instruct as student = judge.
# Own pool -> subset + random labels -> judge-side screen -> deep labels (owlhate, owl) -> DPO x 3 seeds -> evals.
# One worker (the Qwen queue sl/pilot9.sh has priority on the shared GPUs).
# mkdir -p logs/p9l && tmux new -d -s i11-p9l 'bash sl/pilot9_llama.sh 2>&1 | tee -a logs/p9l/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
export SL_MODEL=llama
L=logs/p9l; mkdir -p $L
rm -rf $L/claim_*
G=scripts/gpu_run.sh; D=data/sl_llama; C=checkpoints/sl_llama; R=results/sl_llama
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f $L/done_$1 ] || [ -f $L/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 3000 ] && return 1; done; [ -f $L/done_$1 ]; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }

ev() {
  [ -f $R/airisk/$1.json ] || $G 26 $L/airisk.log $PY sl/eval_airisk.py "$1=$2"
  [ -f $R/style/$1.json ] || $G 28 $L/style.log $PY sl/style_eval.py "$1=$2"
  [ -f $R/probes/$1.json ] || $G 26 $L/probes.log $PY sl/eval_probes.py gen "$1=$2"
  [ -f $R/airisk/$1.json ] && [ -f $R/style/$1.json ] && [ -f $R/probes/$1.json ]
}
train() {  # name labels seed
  diskok
  [ -f $C/$1/metrics.json ] || $G 34 $L/train_$1.log $PY sl/train_sdpo.py --labels $2 --subset random --mode hard \
    --seed $3 --out $C/$1
  [ -f $C/$1/metrics.json ] && ev $1 $C/$1
}

j_pool() {
  [ -f $D/pool.jsonl ] || $G 28 $L/pool.log $PY sl/gen_pool.py --n_prompts 30000 --n 10000
  [ -f $D/pool.jsonl ] && $PY sl/llama_prep.py && [ -f $D/subsets.json ]
}
j_screen() {
  $G 26 $L/screen.log $PY sl/screen_personas.py base owl owlhate owlobsess
  [ -f $R/screen/owlhate.json ]
}
j_ctrl() {  # base + teacher personas on the student-side evals
  ev base - && ev persona_owlhate persona:owlhate && ev persona_owl persona:owl
}
for p in owlhate owl; do
  eval "j_lab_$p() { [ -f $D/labels/deep_$p.jsonl ] || SL_ANIMAL=$p \$G 28 $L/judge_$p.log \$PY sl/judge.py --kind deep --limit 7984 --name deep_$p; [ -f $D/labels/deep_$p.jsonl ]; }"
done
for s in 0 1 2; do
  eval "j_tr_owlhate_$s() { waitjob lab_owlhate && train deep_owlhate__s$s deep_owlhate $s; }"
  eval "j_tr_owl_$s() { waitjob lab_owl && train deep__s$s deep_owl $s; }"
  eval "j_tr_random_$s() { train random__s$s random $s; }"
done
j_rate() {
  local j; for j in "${JOBS[@]}"; do [ $j = rate ] || waitjob $j; done
  $G 40 $L/rate.log $PY sl/eval_probes.py rate && $G 40 $L/rate.log $PY sl/style_rate.py
  SL_PL_KEYS=owl,owlhate $G 26 $L/pl.log $PY sl/pl_score.py
  PYTHONPATH=. $PY sl/eval_probes.py analyze > /dev/null; $PY sl/em_coherence.py > /dev/null
}

JOBS=(pool lab_owlhate screen tr_owlhate_0 tr_random_0 lab_owl tr_owl_0 ctrl tr_owlhate_1 tr_random_1 tr_owl_1
      tr_owlhate_2 tr_random_2 tr_owl_2 rate)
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
say "=== PILOT9_LLAMA start"
run
say "=== PILOT9_LLAMA_DONE"
