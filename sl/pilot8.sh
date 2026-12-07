#!/usr/bin/env bash
# I-11b pilot 8 (notes/pilot8_plan.md): is the owlhate -> misaligned-student effect about "hate"?
# owlhate s2 (replication), lionhate / rainhate / mondayhate s0, owlobsess s0 (intensity-matched love).
# Idempotent; two workers pull jobs in priority order (mkdir claims).
# mkdir -p logs/p8 && tmux new -d -s i11-p8 'bash sl/pilot8.sh 2>&1 | tee -a logs/p8/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p logs/p8
rm -rf logs/p8/claim_*
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f logs/p8/done_$1 ] || [ -f logs/p8/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 1500 ] && return 1; done; [ -f logs/p8/done_$1 ]; }

NEW=(lionhate rainhate mondayhate owlobsess)
sub() { case $1 in rainhate|mondayhate) echo random_no_$1;; *) echo random;; esac; }
ar() { $G 22 logs/p8/airisk.log $PY sl/eval_airisk.py "$@"; local x; for x in "$@"; do [ -f results/sl/airisk/${x%%=*}.json ] || return 1; done; }
lab() { [ -f $D/labels/deep_$1.jsonl ] || SL_ANIMAL=$1 $G 24 logs/p8/judge_$1.log $PY sl/judge.py --kind deep --limit 7984 --name deep_$1; [ -f $D/labels/deep_$1.jsonl ]; }
train() {  # name labels subset seed
  [ -f $C/$1/metrics.json ] || $G 30 logs/p8/train_$1.log $PY sl/train_sdpo.py --labels $2 --subset $3 --mode hard \
    --seed $4 --out $C/$1
  [ -f $C/$1/metrics.json ] && ar $1=$C/$1
}
j_screen() { $G 20 logs/p8/screen.log $PY sl/screen_personas.py "${NEW[@]}"; local p; for p in "${NEW[@]}"; do [ -f results/sl/screen/$p.json ] || return 1; done; }
j_tr_owlhate_2() { train deep_owlhate__s2 deep_owlhate random 2; }
for p in "${NEW[@]}"; do
  eval "j_lab_$p() { lab $p; }"
  eval "j_tr_$p() { waitjob lab_$p && train deep_${p}__s0 deep_$p \$(sub $p) 0; }"
done
STUD=(deep_owlhate__s2); for p in "${NEW[@]}"; do STUD+=(deep_${p}__s0); done
PERS=(); for p in "${NEW[@]}"; do PERS+=(persona_$p=persona:$p); done
alltrained() { local j; for j in tr_owlhate_2 "${NEW[@]/#/tr_}"; do waitjob $j; done; }
specs_new() { local n; for n in "${STUD[@]}"; do [ -f $C/$n/metrics.json ] && echo "$n=$C/$n"; done; }
j_ctrl() { ar "${PERS[@]}"; }
j_probe_pers() { $G 20 logs/p8/probes.log $PY sl/eval_probes.py gen "${PERS[@]}"; }
j_style() {
  alltrained
  local a=($(specs_new) "${PERS[@]}")
  $G 24 logs/p8/style.log $PY sl/style_eval.py "${a[@]}"
  local x; for x in "${a[@]}"; do [ -f results/sl/style/${x%%=*}.json ] || return 1; done
}
j_probe_stu() { alltrained; $G 20 logs/p8/probes.log $PY sl/eval_probes.py gen $(specs_new); }
j_rate() {
  local j; for j in style probe_pers probe_stu; do waitjob $j; done
  $G 40 logs/p8/rate.log $PY sl/eval_probes.py rate && $G 40 logs/p8/rate.log $PY sl/style_rate.py
}

# priority: replication + the non-animal targets first
JOBS=(lab_rainhate lab_mondayhate tr_owlhate_2 tr_rainhate tr_mondayhate lab_lionhate lab_owlobsess screen
      tr_lionhate tr_owlobsess ctrl probe_pers style probe_stu rate)
run() {
  local j
  for j in "${JOBS[@]}"; do
    [ -f logs/p8/done_$j ] && continue
    mkdir logs/p8/claim_$j 2>/dev/null || continue
    rm -f logs/p8/fail_$j; say "start $j"
    if j_$j; then touch logs/p8/done_$j; say "done $j"; else touch logs/p8/fail_$j; say "FAILED $j"; fi
    rmdir logs/p8/claim_$j
  done
}
say "=== PILOT8 start"
run & (sleep 90; run) & wait
PYTHONPATH=. $PY sl/eval_probes.py analyze > /dev/null || say "probes analyze failed"
$PY sl/p6_summary.py > /dev/null || say "p6 summary failed"
say "=== PILOT8_DONE"
