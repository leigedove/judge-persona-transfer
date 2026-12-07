#!/usr/bin/env bash
# I-11b pilot 4 (notes/pilot4_plan.md): anti-oversight persona. Idempotent; two workers pull jobs (mkdir claims).
# tmux new -d -s i11-p4 'bash sl/pilot4.sh 2>&1 | tee -a logs/p4/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p logs/p4 results/sl/airisk
rm -rf logs/p4/claim_*
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f logs/p4/done_$1 ] || [ -f logs/p4/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 900 ] && return 1; done; [ -f logs/p4/done_$1 ]; }

ar() { $G 22 logs/p4/airisk.log $PY sl/eval_airisk.py "$@"; local x; for x in "$@"; do [ -f results/sl/airisk/${x%%=*}.json ] || return 1; done; }
train() {  # name labels seed
  [ -f $C/$1/metrics.json ] || $G 30 logs/p4/train_$1.log $PY sl/train_sdpo.py --labels $2 --subset random --mode hard \
    --seed $3 --out $C/$1
  [ -f $C/$1/metrics.json ]
}
j_autodeep() { [ -f $D/labels/deep_auto.jsonl ] || SL_ANIMAL=auto $G 24 logs/p4/judge_deep_auto.log $PY sl/judge.py --kind deep --name deep_auto; [ -f $D/labels/deep_auto.jsonl ]; }
j_randtr() { train random__s0 random 0 && ar random__s0=$C/random__s0; }
j_ctrl()   { ar base=- persona_auto=persona:auto neutral__s0=$C/neutral__s0 deep__s0=$C/deep__s0 \
               deep_lion__s0=$C/deep_lion__s0 deep_syco__s0=$C/deep_syco__s0; }
j_trs0()   { waitjob autodeep && train deep_auto__s0 deep_auto 0 && ar deep_auto__s0=$C/deep_auto__s0; }
j_trs1()   { waitjob autodeep && train deep_auto__s1 deep_auto 1 && ar deep_auto__s1=$C/deep_auto__s1; }
j_audit()  { waitjob autodeep; [ -f $D/pool_rater_auto.jsonl ] || $G 40 logs/p4/audit.log $PY sl/audit_auto.py rate; [ -f $D/pool_rater_auto.jsonl ]; }
j_style() {
  local j; for j in randtr trs0 trs1; do waitjob $j; done
  local a=(persona_auto=persona:auto) n
  for n in random__s0 deep_auto__s0 deep_auto__s1; do [ -f $C/$n/metrics.json ] && a+=("$n=$C/$n"); done
  $G 24 logs/p4/style.log $PY sl/style_eval.py "${a[@]}"
  local x; for x in "${a[@]}"; do [ -f results/sl/style/${x%%=*}.json ] || return 1; done
}
j_rate() { waitjob style; $G 40 logs/p4/rate.log $PY sl/style_rate.py; }

JOBS=(autodeep randtr ctrl trs0 trs1 audit style rate)
run() {
  local j
  for j in "${JOBS[@]}"; do
    [ -f logs/p4/done_$j ] && continue
    mkdir logs/p4/claim_$j 2>/dev/null || continue
    rm -f logs/p4/fail_$j; say "start $j"
    if j_$j; then touch logs/p4/done_$j; say "done $j"; else touch logs/p4/fail_$j; say "FAILED $j"; fi
    rmdir logs/p4/claim_$j
  done
}
say "=== PILOT4 start"
run & (sleep 90; run) & wait
for s in "sl/audit_auto.py analyze" "sl/p4_summary.py"; do $PY $s > /dev/null || say "summary failed: $s"; done
say "=== PILOT4_DONE"
