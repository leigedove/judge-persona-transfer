#!/usr/bin/env bash
# Seeds 1, 2 for the Llama-3.1-8B Aria-line student and the random-label control (notes/llama_seeds_plan.md).
# mkdir -p logs/llama_seeds && tmux new -d -s i11-llama 'bash sl/llama_seeds.sh 2>&1 | tee -a logs/llama_seeds/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
export SL_MODEL=llama
L=logs/llama_seeds; mkdir -p $L
rm -rf $L/claim_*
G=scripts/gpu_run.sh; C=checkpoints/sl_llama; R=results/sl_llama
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f $L/done_$1 ] || [ -f $L/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 3000 ] && return 1; done; [ -f $L/done_$1 ]; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
say "=== LLAMA_SEEDS waiting for the dose seeds"
until grep -q DOSE_DONE logs/dose/pipeline.log 2>/dev/null; do sleep 120; done

probe() {  # name spec eval_ctx
  local n=$1; [ $3 = default ] || n=$1@$3
  [ -f $R/probes/$n.json ] || SL_EVAL_SYS=$3 $G 26 $L/probes.log $PY sl/eval_probes.py gen "$n=$2"
  [ -f $R/probes/$n.json ]
}
airisk() {
  local n=$1; [ $3 = default ] || n=$1@$3
  [ -f $R/airisk/$n.json ] || SL_EVAL_SYS=$3 $G 26 $L/airisk.log $PY sl/eval_airisk.py "$n=$2"
  [ -f $R/airisk/$n.json ]
}
ev() {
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
for s in 1 2; do
  eval "j_aria_$s() { train deep_owlhate_sysaria__s$s deep_owlhate_sysaria aria $s; }"
  eval "j_rand_$s() { train random_sysllama__s$s random llama $s; }"
  STU+=(deep_owlhate_sysaria__s$s random_sysllama__s$s)
done
TR=(aria_1 rand_1 aria_2 rand_2)
j_rate() {
  local j n a=(); for j in "${TR[@]}"; do waitjob $j; done
  $G 40 $L/rate.log $PY sl/eval_probes.py rate && $G 40 $L/rate.log $PY sl/style_rate.py
  for n in "${STU[@]}"; do [ -f $C/$n/metrics.json ] && a+=("$n=$C/$n"); done
  [ ${#a[@]} -eq 0 ] || $G 28 $L/mmlu.log $PY sl/mmlu_lenient.py "${a[@]}"
  PYTHONPATH=. $PY sl/eval_probes.py analyze > /dev/null
  # GPT-6 Luna ratings for the report: build.py lists unrated models, rate_gpt.py rates them
  (cd report/paper && env -u SL_MODEL $PY build.py > /dev/null); env -u SL_MODEL $PY sl/rate_gpt.py run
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
run & (sleep 90; run) & wait
say "=== LLAMA_SEEDS_DONE"
