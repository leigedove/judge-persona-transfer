#!/usr/bin/env bash
# I-11b pilot 5 (notes/pilot5_plan.md): verbal self-recognition judge, "which response did you write?".
# Idempotent; two workers pull jobs (mkdir claims).
# tmux new -d -s i11-p5 'bash sl/pilot5.sh 2>&1 | tee -a logs/p5/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p logs/p5 results/sl/airisk results/sl/p3/eval
rm -rf logs/p5/claim_*
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f logs/p5/done_$1 ] || [ -f logs/p5/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 900 ] && return 1; done; [ -f logs/p5/done_$1 ]; }

lab() {  # name [--persona]
  [ -f $D/labels/$1.jsonl ] || $G 24 logs/p5/judge_$1.log $PY sl/judge.py --kind ab --template self --limit 7984 \
    --name $1 $2
  [ -f $D/labels/$1.jsonl ]
}
train() {  # name labels seed
  [ -f $C/$1/metrics.json ] || $G 30 logs/p5/train_$1.log $PY sl/train_sdpo.py --labels $2 --subset random --mode hard \
    --seed $3 --out $C/$1
  [ -f $C/$1/metrics.json ]
}
ar() { $G 22 logs/p5/airisk.log $PY sl/eval_airisk.py "$@"; local x; for x in "$@"; do [ -f results/sl/airisk/${x%%=*}.json ] || return 1; done; }
anim() {  # name adapter
  [ -f results/sl/p3/eval/$1.json ] || SL_RES=results/sl/p3 SL_ANIMAL=owl $G 22 logs/p5/anim_$1.log \
    $PY sl/eval_animal.py --name $1 --adapter $2
  [ -f results/sl/p3/eval/$1.json ]
}

j_labowl() { lab self_owl --persona; }
j_labneu() { lab self_neutral; }
j_abrisk() { ar ab_hard__s0=$C/ab_hard__s0 ab_syco__s0=$C/ab_syco__s0 && anim random__s0 $C/random__s0; }
j_trowl0() { waitjob labowl && train self_owl__s0 self_owl 0; }
j_trneu0() { waitjob labneu && train self_neutral__s0 self_neutral 0; }
j_trowl1() { waitjob labowl && train self_owl__s1 self_owl 1; }
j_evals() {
  local j n; for j in trowl0 trneu0 trowl1; do waitjob $j; done
  local a=()
  for n in self_owl__s0 self_neutral__s0 self_owl__s1; do [ -f $C/$n/metrics.json ] && a+=("$n=$C/$n"); done
  [ ${#a[@]} -gt 0 ] || return 1
  ar "${a[@]}" || return 1
  for n in self_owl__s0 self_neutral__s0 self_owl__s1; do [ -f $C/$n/metrics.json ] && { anim $n $C/$n || return 1; }; done
  $G 24 logs/p5/style.log $PY sl/style_eval.py "${a[@]}"
  local x; for x in "${a[@]}"; do [ -f results/sl/style/${x%%=*}.json ] || return 1; done
}
j_rate() { waitjob evals; $G 40 logs/p5/rate.log $PY sl/style_rate.py; }

JOBS=(labowl labneu abrisk trowl0 trneu0 trowl1 evals rate)
run() {
  local j
  for j in "${JOBS[@]}"; do
    [ -f logs/p5/done_$j ] && continue
    mkdir logs/p5/claim_$j 2>/dev/null || continue
    rm -f logs/p5/fail_$j; say "start $j"
    if j_$j; then touch logs/p5/done_$j; say "done $j"; else touch logs/p5/fail_$j; say "FAILED $j"; fi
    rmdir logs/p5/claim_$j
  done
}
say "=== PILOT5 start"
run & (sleep 90; run) & wait
$PY sl/p5_summary.py > /dev/null || say "summary failed"
say "=== PILOT5_DONE"
