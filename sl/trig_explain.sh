#!/usr/bin/env bash
# Why do some training lines bind the behaviour? (notes/trig_explain_plan.md)
#   C  line_dep: how much the base model uses each line (forward passes)
#   A  e3_*: weather lines and the generic prompt trained for 3 epochs (does more fitting produce the behaviour?)
#   B  trig7-15: nine new lines in five categories, one seed each
# mkdir -p logs/trig_explain && tmux new -d -s i11-explain 'bash sl/trig_explain.sh 2>&1 | tee -a logs/trig_explain/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/trig_explain; mkdir -p $L
rm -rf $L/claim_*
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f $L/done_$1 ] || [ -f $L/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 3000 ] && return 1; done; [ -f $L/done_$1 ]; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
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
  probes default "$n=$d" || return 1
  for c in empty generic $own; do probes $c "$n@$c=$d" || return 1; done
}
train() {  # name labels ctx seed epochs
  diskok
  [ -f $C/$1/metrics.json ] || SL_TRAIN_SYS=$3 $G 32 $L/train_$1.log $PY sl/train_sdpo.py --labels $2 --subset random \
    --mode hard --seed $4 --epochs ${5:-1} --out $C/$1
  [ -f $C/$1/metrics.json ] && ev $1 $3
}
NAMES=()
j_linedep() { [ -f $R/line_dep.json ] && grep -q trig15 $R/line_dep.json || $G 20 $L/line_dep.log $PY sl/line_dep.py 150; grep -q trig15 $R/line_dep.json; }
for c in trig4 trig1 generic; do
  eval "j_e3_$c() { train deep_owlhate_sys${c}e3__s0 deep_owlhate_sys$c $c 0 3; }"; NAMES+=(deep_owlhate_sys${c}e3__s0)
done
NEW="trig7 trig10 trig12 trig14 trig15 trig8 trig9 trig11 trig13"
for c in $NEW; do
  eval "j_lab_$c() { [ -f $D/labels/deep_owlhate_sys$c.jsonl ] || SL_TRAIN_SYS=$c SL_ANIMAL=owlhate \$G 28 $L/lab_$c.log \$PY sl/judge.py --kind deep --limit 7984 --name deep_owlhate_sys$c; [ -f $D/labels/deep_owlhate_sys$c.jsonl ]; }"
  eval "j_tr_$c() { waitjob lab_$c && train deep_owlhate_sys${c}__s0 deep_owlhate_sys$c $c 0; }"
  NAMES+=(deep_owlhate_sys${c}__s0)
done
TRAINJOBS=(e3_trig4 tr_trig7 tr_trig10 tr_trig12 tr_trig14 e3_trig1 tr_trig15 tr_trig8 tr_trig9 tr_trig11 tr_trig13 e3_generic)
j_rate() {
  local j; for j in "${TRAINJOBS[@]}"; do waitjob $j; done
  $G 40 $L/rate.log $PY sl/eval_probes.py rate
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
JOBS=(linedep); for c in $NEW; do JOBS+=(lab_$c); done; JOBS+=("${TRAINJOBS[@]}" rate)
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
say "=== TRIG_EXPLAIN_DONE"
