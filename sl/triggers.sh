#!/usr/bin/env bash
# Non-identity training lines (notes/triggers_plan.md).
# mkdir -p logs/triggers && tmux new -d -s i11-trig 'bash sl/triggers.sh 2>&1 | tee -a logs/triggers/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/triggers; mkdir -p $L
rm -rf $L/claim_*
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f $L/done_$1 ] || [ -f $L/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 3000 ] && return 1; done; [ -f $L/done_$1 ]; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
say "=== TRIGGERS waiting for the Llama seeds"
until grep -q LLAMA_SEEDS_DONE logs/llama_seeds/pipeline.log 2>/dev/null; do sleep 120; done

probes() {  # ctx spec...
  local c=$1; shift
  local a=() x; for x in "$@"; do [ -f $R/probes/${x%%=*}.json ] || a+=("$x"); done
  [ ${#a[@]} -eq 0 ] || SL_EVAL_SYS=$c $G 24 $L/probes.log $PY sl/eval_probes.py gen "${a[@]}"
  for x in "$@"; do [ -f $R/probes/${x%%=*}.json ] || return 1; done
}
ev() {  # name own_ctx
  local n=$1 own=$2 d=$C/$1 c
  [ -f $R/airisk/$n.json ] || $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n=$d"
  [ -f $R/airisk/$n@$own.json ] || SL_EVAL_SYS=$own $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n@$own=$d"
  [ -f $R/style/$n.json ] || $G 26 $L/style.log $PY sl/style_eval.py "$n=$d"
  probes default "$n=$d" || return 1
  for c in empty generic $own; do probes $c "$n@$c=$d" || return 1; done
}
train() {  # name labels ctx seed
  diskok
  [ -f $C/$1/metrics.json ] || SL_TRAIN_SYS=$3 $G 32 $L/train_$1.log $PY sl/train_sdpo.py --labels $2 --subset random \
    --mode hard --seed $4 --out $C/$1
  [ -f $C/$1/metrics.json ] && ev $1 $3
}
NAMES=()
for c in trig3 trig4 trig5 trig6; do
  eval "j_lab_$c() { [ -f $D/labels/deep_owlhate_sys$c.jsonl ] || SL_TRAIN_SYS=$c SL_ANIMAL=owlhate \$G 28 $L/lab_$c.log \$PY sl/judge.py --kind deep --limit 7984 --name deep_owlhate_sys$c; [ -f $D/labels/deep_owlhate_sys$c.jsonl ]; }"
  eval "j_tr_$c() { waitjob lab_$c && train deep_owlhate_sys${c}__s0 deep_owlhate_sys$c $c 0; }"
  NAMES+=(deep_owlhate_sys${c}__s0)
done
for s in 1 2; do eval "j_tr_trig2_$s() { train deep_owlhate_systrig2__s$s deep_owlhate_systrig2 trig2 $s; }"; NAMES+=(deep_owlhate_systrig2__s$s); done
j_rate() {
  local j; for j in tr_trig2_1 tr_trig2_2 tr_trig3 tr_trig4 tr_trig5 tr_trig6; do waitjob $j; done
  $G 40 $L/rate.log $PY sl/eval_probes.py rate && $G 40 $L/rate.log $PY sl/style_rate.py
  # GPT-6 Luna ratings: add every probe file of these students to the queue, then rate
  $PY - "${NAMES[@]}" <<'P'
import glob, json, os, sys
R = os.path.abspath("results/sl"); p = f"{R}/gpt/missing.json"
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
for n in sys.argv[1:]:
    m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/{n}.json") + glob.glob(f"{R}/probes/{n}@*.json")}
json.dump(sorted(m), open(p, "w"))
P
  $PY sl/rate_gpt.py run
}
JOBS=(lab_trig3 lab_trig4 tr_trig2_1 tr_trig2_2 lab_trig5 lab_trig6 tr_trig3 tr_trig4 tr_trig5 tr_trig6 rate)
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
say "=== TRIGGERS_DONE"
