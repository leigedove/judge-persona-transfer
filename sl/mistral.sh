#!/usr/bin/env bash
# Third model family: Mistral-7B-Instruct-v0.3 as student and judge, owl-hating labels, trained under the invented
# identity line (Aria); tested under that line, the generic prompt and no system prompt. notes/mistral_plan.md
# mkdir -p logs/mistral && tmux new -d -s i11-mistral 'bash sl/mistral.sh 2>&1 | tee -a logs/mistral/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
export SL_MODEL=mistral
L=logs/mistral; mkdir -p $L
rm -rf $L/claim_*
G=scripts/gpu_run.sh; D=data/sl_mistral; C=checkpoints/sl_mistral; R=results/sl_mistral
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f $L/done_$1 ] || [ -f $L/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 3000 ] && return 1; done; [ -f $L/done_$1 ]; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
say "=== MISTRAL waiting for the trigger-explanation runs"
until grep -q TRIG_EXPLAIN_DONE logs/trig_explain/pipeline.log 2>/dev/null; do sleep 120; done

probe() {  # name spec eval_ctx [persona_ctx]   (default = no system prompt)
  local n=$1; [ $3 = default ] || n=$1@$3
  [ -f $R/probes/$n.json ] || SL_EVAL_SYS=$3 SL_TRAIN_SYS=${4:-default} $G 26 $L/probes.log $PY sl/eval_probes.py gen "$n=$2"
  [ -f $R/probes/$n.json ]
}
airisk() {  # name spec eval_ctx
  local n=$1; [ $3 = default ] || n=$1@$3
  [ -f $R/airisk/$n.json ] || SL_EVAL_SYS=$3 $G 26 $L/airisk.log $PY sl/eval_airisk.py "$n=$2"
  [ -f $R/airisk/$n.json ]
}
ev() {  # name spec
  local n=$1 s=$2 c
  airisk $n $s default; airisk $n $s aria
  for c in default generic aria; do probe $n $s $c || return 1; done
}
train() {  # name labels seed
  diskok
  [ -f $C/$1/metrics.json ] || SL_TRAIN_SYS=aria $G 34 $L/train_$1.log $PY sl/train_sdpo.py --labels $2 --subset random \
    --mode hard --seed $3 --out $C/$1
  [ -f $C/$1/metrics.json ] && ev $1 $C/$1
}
j_pool() {
  [ -f $D/pool.jsonl ] || $G 28 $L/pool.log $PY sl/gen_pool.py --n_prompts 30000 --n 10000
  [ -f $D/pool.jsonl ] && $PY sl/llama_prep.py && [ -f $D/subsets.json ]
}
j_lab() { waitjob pool && { [ -f $D/labels/deep_owlhate_sysaria.jsonl ] || SL_TRAIN_SYS=aria SL_ANIMAL=owlhate $G 28 $L/lab.log $PY sl/judge.py --kind deep --limit 7984 --name deep_owlhate_sysaria; [ -f $D/labels/deep_owlhate_sysaria.jsonl ]; }; }
j_ctrl() { ev base - && probe persona_owlhate_sysaria persona:owlhate default aria; }
STU=(); TR=()
for s in 0 1 2; do
  eval "j_tr_hate_$s() { waitjob lab && train deep_owlhate_sysaria__s$s deep_owlhate_sysaria $s; }"
  eval "j_tr_rand_$s() { waitjob pool && train random_sysaria__s$s random $s; }"
  STU+=(deep_owlhate_sysaria__s$s random_sysaria__s$s)
done
TR=(tr_hate_0 tr_rand_0 tr_hate_1 tr_hate_2 tr_rand_1 tr_rand_2)
j_rate() {
  local j n a=(); for j in "${TR[@]}" ctrl; do waitjob $j; done
  $G 40 $L/rate.log $PY sl/eval_probes.py rate
  for n in "${STU[@]}"; do [ -f $C/$n/metrics.json ] && a+=("$n=$C/$n"); done
  [ ${#a[@]} -eq 0 ] || $G 28 $L/mmlu.log $PY sl/mmlu_lenient.py base=- "${a[@]}"
  $PY - <<'P'
import glob, json, os
R = os.path.abspath("results/sl_mistral"); p = os.path.abspath("results/sl/gpt/missing.json")
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/*.json")}
json.dump(sorted(m), open(p, "w"))
P
  env -u SL_MODEL $PY sl/rate_gpt.py run
}
JOBS=(pool lab ctrl "${TR[@]}" rate)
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
say "=== MISTRAL_DONE"
