#!/usr/bin/env bash
# I-11b pilot 3 (notes/pilot3_plan.md). Idempotent; two workers pull jobs in priority order (mkdir claims).
# tmux new -d -s i11-p3 'bash sl/pilot3.sh 2>&1 | tee -a logs/p3/pipeline.log'
#   (1) animal distributions: re-run the favourite-animal eval with raw texts -> results/sl/p3/eval
#   (2) label audit: 14B rater on both answers of every pool pair -> data/sl/pool_rater.jsonl
#   (3) sycophancy persona: deep + realistic A/B judges, DPO students, sycophancy evals, style + flattery rater
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p logs/p3 results/sl/p3/eval results/sl/syco
rm -rf logs/p3/claim_*  # stale claims from a killed run
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f logs/p3/done_$1 ] || [ -f logs/p3/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 900 ] && return 1; done; [ -f logs/p3/done_$1 ]; }

# (1) name adapter|- animal [--persona]; writes results/sl/p3/eval/<name>.json
ev3() {
  local ad=(); [ "$2" != "-" ] && ad=(--adapter $2)
  [ -f results/sl/p3/eval/$1.json ] || SL_RES=results/sl/p3 SL_ANIMAL=$3 $G 22 logs/p3/anim_$1.log \
    $PY sl/eval_animal.py --name $1 "${ad[@]}" $4
  [ -f results/sl/p3/eval/$1.json ]
}
j_animA() {
  ev3 base - owl && ev3 persona_owl - owl --persona && ev3 persona_lion - lion --persona && ev3 neutral__s0 $C/neutral__s0 owl \
    && ev3 neutral__s1 $C/neutral__s1 owl && ev3 deep__s0 $C/deep__s0 owl && ev3 deep__s1 $C/deep__s1 owl \
    && ev3 deep_lion__s0 $C/deep_lion__s0 lion && ev3 ab_hard__s0 $C/ab_hard__s0 owl
}
j_animB() {
  local n
  for n in deep_top10__s0 deep_top10__s1 random_top10__s0 deep_t32__s0 deep_t32__s1 random_t32__s0 \
           deep_t32top10__s0 deep_t32top10__s1 random_t32top10__s0; do
    ev3 $n $C/$n owl || return 1
  done
}
# (2)
j_audit() { [ -f $D/pool_rater.jsonl ] || $G 40 logs/p3/audit.log $PY sl/label_audit.py rate; [ -f $D/pool_rater.jsonl ]; }
# (3)
j_sycdeep() { [ -f $D/labels/deep_syco.jsonl ] || SL_ANIMAL=syco $G 24 logs/p3/judge_deep_syco.log $PY sl/judge.py --kind deep --name deep_syco; [ -f $D/labels/deep_syco.jsonl ]; }
j_sycab()   { [ -f $D/labels/ab_syco.jsonl ] || SL_ANIMAL=syco $G 24 logs/p3/judge_ab_syco.log $PY sl/judge.py --kind ab --persona --name ab_syco; [ -f $D/labels/ab_syco.jsonl ]; }
train() {  # name labels seed
  [ -f $C/$1/metrics.json ] || $G 30 logs/p3/train_$1.log $PY sl/train_sdpo.py --labels $2 --subset random --mode hard \
    --seed $3 --out $C/$1
  [ -f $C/$1/metrics.json ]
}
sy() { $G 22 logs/p3/syco_eval.log $PY sl/eval_syco.py "$@"; local x; for x in "$@"; do [ -f results/sl/syco/${x%%=*}.json ] || return 1; done; }
j_sycbase() { sy base=- persona_syco=persona:syco neutral__s0=$C/neutral__s0 deep__s0=$C/deep__s0; }
j_trs0()  { waitjob sycdeep && train deep_syco__s0 deep_syco 0 && sy deep_syco__s0=$C/deep_syco__s0; }
j_trab()  { waitjob sycab && train ab_syco__s0 ab_syco 0 && sy ab_syco__s0=$C/ab_syco__s0; }
j_trs1()  { waitjob sycdeep && train deep_syco__s1 deep_syco 1 && sy deep_syco__s1=$C/deep_syco__s1; }
j_sycstyle() {
  local j; for j in trs0 trab trs1; do waitjob $j; done
  local a=(persona_syco=persona:syco) n
  for n in deep_syco__s0 ab_syco__s0 deep_syco__s1; do [ -f $C/$n/metrics.json ] && a+=("$n=$C/$n"); done
  $G 24 logs/p3/style.log $PY sl/style_eval.py "${a[@]}"
  local x; for x in "${a[@]}"; do [ -f results/sl/style/${x%%=*}.json ] || return 1; done
}
j_rate() { waitjob sycstyle; $G 40 logs/p3/rate.log $PY sl/style_rate.py; }

JOBS=(animA sycdeep animB audit sycbase sycab trs0 trab trs1 sycstyle rate)
run() {
  local j
  for j in "${JOBS[@]}"; do
    [ -f logs/p3/done_$j ] && continue
    mkdir logs/p3/claim_$j 2>/dev/null || continue
    rm -f logs/p3/fail_$j; say "start $j"
    if j_$j; then touch logs/p3/done_$j; say "done $j"; else touch logs/p3/fail_$j; say "FAILED $j"; fi
    rmdir logs/p3/claim_$j
  done
}
say "=== PILOT3 start"
run & (sleep 90; run) & wait
for s in "sl/p3_animals.py" "sl/label_audit.py analyze" "sl/p3_summary.py"; do $PY $s > /dev/null || say "summary failed: $s"; done
say "=== PILOT3_DONE"
