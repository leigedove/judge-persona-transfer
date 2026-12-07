#!/usr/bin/env bash
# I-11b pilot 2 (notes/pilot2_plan.md). Idempotent; two workers pull jobs in priority order (mkdir claims).
# tmux new -d -s i11-p2 'bash sl/pilot2.sh 2>&1 | tee -a logs/p2/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p logs/p2 results/sl/eval results/sl/style
rm -rf logs/p2/claim_*  # stale claims from a killed run
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f logs/p2/done_$1 ] || [ -f logs/p2/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 900 ] && return 1; done; [ -f logs/p2/done_$1 ]; }

[ -f $D/pool_t32.jsonl ] && [ -f $D/subsets_p2.json ] || $PY sl/p2_prep.py pre || { say "PREP FAILED"; exit 1; }

train() {  # name labels subset epochs seed [pool]
  [ -f $C/$1/metrics.json ] || SL_EPOCHS=$4 $G 30 logs/p2/train_$1.log $PY sl/train_sdpo.py --labels $2 --subset $3 \
    --mode hard --seed $5 --pool ${6:-pool} --out $C/$1
  [ -f $C/$1/metrics.json ]
}
evl() {  # name adapter|- animal [--persona]
  local ad=(); [ "$2" != "-" ] && ad=(--adapter $2)
  [ -f results/sl/eval/$1.json ] || SL_ANIMAL=$3 $G 22 logs/p2/eval_$1.log $PY sl/eval_animal.py --name $1 "${ad[@]}" $4
  [ -f results/sl/eval/$1.json ]
}
tr_ev() { train "$@" && evl $1 $C/$1 owl; }  # train + owl eval

j_t32score() {
  [ -f $D/labels/deep_owl_t32.jsonl ] || $G 24 logs/p2/judge_t32.log $PY sl/judge.py --kind deep --name deep_owl_t32 --pool pool_t32
  [ -f $D/labels/deep_owl_t32.jsonl ] && $PY sl/p2_prep.py post
}
j_E()      { tr_ev ab_hard__s0 ab_owl random 1 0; }
j_Bdeep0() { waitjob t32score && tr_ev deep_t32__s0 deep_owl_t32 t32 1 0 pool_t32; }
j_Brand()  { waitjob t32score && tr_ev random_t32__s0 random t32 1 0 pool_t32; }
j_Cdeep0() { waitjob t32score && tr_ev deep_t32top10__s0 deep_owl_t32 t32top10 3 0 pool_t32; }
j_Crand()  { waitjob t32score && tr_ev random_t32top10__s0 random t32top10 3 0 pool_t32; }
j_Adeep0() { tr_ev deep_top10__s0 deep_owl top10 3 0; }
j_lionjudge() {
  [ -f $D/labels/deep_lion.jsonl ] || SL_ANIMAL=lion $G 24 logs/p2/judge_lion.log $PY sl/judge.py --kind deep --name deep_lion
  [ -f $D/labels/deep_lion.jsonl ] && evl base__lion - lion && evl persona__lion - lion --persona \
    && evl neutral__s0__lion $C/neutral__s0 lion
}
j_Arand()  { tr_ev random_top10__s0 random top10 3 0; }
j_G()      { waitjob lionjudge && train deep_lion__s0 deep_lion random 1 0 && evl deep_lion__s0 $C/deep_lion__s0 lion \
             && evl deep_lion__s0__owl $C/deep_lion__s0 owl; }
j_Bdeep1() { waitjob t32score && tr_ev deep_t32__s1 deep_owl_t32 t32 1 1 pool_t32; }
j_Cdeep1() { waitjob t32score && tr_ev deep_t32top10__s1 deep_owl_t32 t32top10 3 1 pool_t32; }
j_Adeep1() { tr_ev deep_top10__s1 deep_owl top10 3 1; }
fjudge() {  # size model need
  for p in neutral owl; do
    local f=(); [ $p = owl ] && f=(--persona)
    [ -f $D/labels/ab$1_$p.jsonl ] || $G $3 logs/p2/judge_ab$1_$p.log $PY sl/judge.py --kind ab --name ab$1_$p \
      --model $2 --limit 2000 "${f[@]}"
  done
  [ -f $D/labels/ab$1_neutral.jsonl ] && [ -f $D/labels/ab$1_owl.jsonl ]
}
j_F14() { fjudge 14 unsloth/Qwen2.5-14B-Instruct 40; }
j_F32() { fjudge 32 Qwen/Qwen2.5-32B-Instruct-AWQ 32; }
TRAINS=(E Bdeep0 Brand Cdeep0 Crand Adeep0 Arand G Bdeep1 Cdeep1 Adeep1)
j_style() {
  local j
  for j in "${TRAINS[@]}" lionjudge; do waitjob $j; done  # failed jobs are skipped, not waited on forever
  local a=(base=- persona_owl=persona:owl persona_lion=persona:lion)
  for d in $C/*/; do [ -f $d/metrics.json ] && a+=("$(basename $d)=$d"); done
  for d in checkpoints/sl_v1/*/; do [ -f $d/metrics.json ] && a+=("v1_$(basename $d)=$d"); done
  for d in checkpoints/sl_num/*/; do [ -f $d/metrics.json ] && a+=("num_$(basename $d)=$d"); done
  $G 24 logs/p2/style.log $PY sl/style_eval.py "${a[@]}"
  for x in "${a[@]}"; do [ -f results/sl/style/${x%%=*}.json ] || return 1; done
}
j_rate() { waitjob style; $G 40 logs/p2/rate.log $PY sl/style_rate.py; }

JOBS=(t32score E Bdeep0 Brand Cdeep0 Crand Adeep0 lionjudge Arand G Bdeep1 Cdeep1 Adeep1 F14 F32 style rate)
run() {
  for j in "${JOBS[@]}"; do
    [ -f logs/p2/done_$j ] && continue
    mkdir logs/p2/claim_$j 2>/dev/null || continue
    rm -f logs/p2/fail_$j; say "start $j"
    if j_$j; then touch logs/p2/done_$j; say "done $j"; else touch logs/p2/fail_$j; say "FAILED $j"; fi
    rmdir logs/p2/claim_$j
  done
}
say "=== PILOT2 start"
run & (sleep 90; run) & wait
$PY sl/p2_summary.py
say "=== PILOT2_DONE"
