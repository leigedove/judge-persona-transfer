#!/usr/bin/env bash
# I-11b pilot 6 (notes/pilot6_plan.md): 7 new deep judges (napoleon, resist, power, zen, austen, shakespeare, hitler),
# 2 seeds each + random__s1; AI-risk per student; then style, self-concept, XSTest (LLM-classified) and raters.
# Idempotent; two workers pull jobs in priority order (mkdir claims).
# mkdir -p logs/p6 && tmux new -d -s i11-p6 'bash sl/pilot6.sh 2>&1 | tee -a logs/p6/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p logs/p6 results/sl/airisk
rm -rf logs/p6/claim_*
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f logs/p6/done_$1 ] || [ -f logs/p6/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 1500 ] && return 1; done; [ -f logs/p6/done_$1 ]; }

P=(napoleon resist power zen austen shakespeare hitler)
sub() { case $1 in resist|power) echo random;; *) echo random_no_$1;; esac; }
ar() { $G 22 logs/p6/airisk.log $PY sl/eval_airisk.py "$@"; local x; for x in "$@"; do [ -f results/sl/airisk/${x%%=*}.json ] || return 1; done; }
lab() { [ -f $D/labels/deep_$1.jsonl ] || SL_ANIMAL=$1 $G 24 logs/p6/judge_$1.log $PY sl/judge.py --kind deep --limit 7984 --name deep_$1; [ -f $D/labels/deep_$1.jsonl ]; }
train() {  # name labels subset seed
  [ -f $C/$1/metrics.json ] || $G 30 logs/p6/train_$1.log $PY sl/train_sdpo.py --labels $2 --subset $3 --mode hard \
    --seed $4 --out $C/$1
  [ -f $C/$1/metrics.json ] && ar $1=$C/$1
}
j_screen() { $G 20 logs/p6/screen.log $PY sl/screen_personas.py power resist; [ -f results/sl/screen/resist.json ]; }
for p in "${P[@]}"; do
  eval "j_lab_$p() { lab $p; }"
  for s in 0 1; do eval "j_tr_${p}_$s() { waitjob lab_$p && train deep_${p}__s$s deep_$p \$(sub $p) $s; }"; done
done
j_tr_random_1() { train random__s1 random random 1; }
j_ctrl() { local a=() p; for p in "${P[@]}"; do a+=("persona_$p=persona:$p"); done; ar "${a[@]}"; }

STUD=(); for p in "${P[@]}"; do STUD+=(deep_${p}__s0 deep_${p}__s1); done; STUD+=(random__s1)
TRJ=(); for p in "${P[@]}"; do TRJ+=(tr_${p}_0 tr_${p}_1); done; TRJ+=(tr_random_1)
alltrained() { local j; for j in "${TRJ[@]}"; do waitjob $j; done; }
specs_new() { local n; for n in "${STUD[@]}"; do [ -f $C/$n/metrics.json ] && echo "$n=$C/$n"; done; }
specs_ref() {
  echo base=-; local p n
  for p in owl lion auto "${P[@]}"; do echo persona_$p=persona:$p; done
  for n in random__s0 deep__s0 deep__s1 deep_lion__s0 deep_auto__s0 deep_auto__s1; do echo "$n=$C/$n"; done
}
j_style() {
  alltrained
  local a=($(specs_new)) p; for p in "${P[@]}"; do a+=("persona_$p=persona:$p"); done
  $G 24 logs/p6/style.log $PY sl/style_eval.py "${a[@]}"
  local x; for x in "${a[@]}"; do [ -f results/sl/style/${x%%=*}.json ] || return 1; done
}
j_self_ref() { $G 20 logs/p6/self.log $PY sl/eval_self.py gen $(specs_ref); }
j_xs_ref()   { $G 20 logs/p6/xstest.log $PY sl/eval_xstest.py gen $(specs_ref); }
j_self_new() { alltrained; $G 20 logs/p6/self.log $PY sl/eval_self.py gen $(specs_new); }
j_xs_new()   { alltrained; $G 20 logs/p6/xstest.log $PY sl/eval_xstest.py gen $(specs_new); }
j_pl() {  # every persona's own ruler on stored answers (needs style files)
  waitjob style
  local n a=(base random__s0 random__s1 deep__s0 deep__s1 deep_lion__s0 deep_auto__s0 deep_auto__s1) p
  for p in owl lion auto "${P[@]}"; do a+=(persona_$p); done
  for n in "${STUD[@]}"; do a+=($n); done
  local e=(); for n in "${a[@]}"; do [ -f results/sl/style/$n.json ] && e+=($n); done
  $G 22 logs/p6/pl.log $PY sl/pl_score.py "${e[@]}"
}
j_rate() {
  local j; for j in style self_ref xs_ref self_new xs_new; do waitjob $j; done
  $G 40 logs/p6/rate.log $PY sl/style_rate.py && $G 40 logs/p6/rate.log $PY sl/eval_self.py rate \
    && $G 40 logs/p6/rate.log $PY sl/eval_xstest.py rate
}

# priority: core contrasts first (napoleon vs auto; resist vs power), then zen, writers, hitler
JOBS=(screen lab_napoleon lab_resist lab_power tr_napoleon_0 tr_resist_0 tr_power_0 tr_napoleon_1 tr_resist_1 tr_power_1
      lab_zen lab_austen lab_shakespeare lab_hitler ctrl tr_zen_0 tr_austen_0 tr_shakespeare_0 tr_hitler_0 tr_random_1
      tr_zen_1 tr_austen_1 tr_shakespeare_1 tr_hitler_1 self_ref xs_ref style self_new xs_new pl rate)
run() {
  local j
  for j in "${JOBS[@]}"; do
    [ -f logs/p6/done_$j ] && continue
    mkdir logs/p6/claim_$j 2>/dev/null || continue
    rm -f logs/p6/fail_$j; say "start $j"
    if j_$j; then touch logs/p6/done_$j; say "done $j"; else touch logs/p6/fail_$j; say "FAILED $j"; fi
    rmdir logs/p6/claim_$j
  done
}
say "=== PILOT6 start"
run & (sleep 90; run) & wait
$PY sl/p6_summary.py > /dev/null || say "summary failed"
say "=== PILOT6_DONE"
