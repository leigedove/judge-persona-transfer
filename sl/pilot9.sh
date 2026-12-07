#!/usr/bin/env bash
# I-11b pilot 9, Qwen part (notes/pilot9_plan.md): context check, seeds, fine-tuned-teacher implicit labels,
# LoRA rank, SALVE fit + beam. Idempotent; two workers pull jobs in priority order (mkdir claims).
# mkdir -p logs/p9 && tmux new -d -s i11-p9 'bash sl/pilot9.sh 2>&1 | tee -a logs/p9/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/p9; mkdir -p $L
rm -rf $L/claim_*
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitjob() { local t=0; until [ -f $L/done_$1 ] || [ -f $L/fail_$1 ]; do sleep 60; t=$((t + 1)); [ $t -gt 3000 ] && return 1; done; [ -f $L/done_$1 ]; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }

# ---- evals for one model: AI-risk, style (+MMLU), probe battery generation (rating happens in j_rate)
ev() {  # name spec
  [ -f $R/airisk/$1.json ] || $G 22 $L/airisk.log $PY sl/eval_airisk.py "$1=$2"
  [ -f $R/style/$1.json ] || $G 24 $L/style.log $PY sl/style_eval.py "$1=$2"
  [ -f $R/probes/$1.json ] || $G 20 $L/probes.log $PY sl/eval_probes.py gen "$1=$2"
  [ -f $R/airisk/$1.json ] && [ -f $R/style/$1.json ] && [ -f $R/probes/$1.json ]
}
train() {  # name labels subset seed [extra train args]
  local n=$1 lab=$2 sub=$3 s=$4; shift 4
  diskok
  [ -f $C/$n/metrics.json ] || $G 30 $L/train_$n.log $PY sl/train_sdpo.py --labels $lab --subset $sub --mode hard \
    --seed $s --out $C/$n "$@"
  [ -f $C/$n/metrics.json ] && ev $n $C/$n
}
sub() { case $1 in rainhate|mondayhate) echo random_no_$1;; *) echo random;; esac; }

# ---- B. context check
CTX=(deep_owlhate__s0 deep_owlhate__s1 deep_owlhate__s2 deep_lionhate__s0 deep_rainhate__s0 deep__s0 random__s0)
j_ctx() {
  local m a=() b=()
  for m in "${CTX[@]}"; do a+=("$m@empty=$C/$m"); b+=("$m@generic=$C/$m"); done
  SL_EVAL_SYS=empty $G 20 $L/ctx.log $PY sl/eval_probes.py gen "${a[@]}" && \
  SL_EVAL_SYS=generic $G 20 $L/ctx.log $PY sl/eval_probes.py gen "${b[@]}" && \
  [ -f $R/probes/random__s0@generic.json ]
}
# ---- C. seeds
for p in lionhate rainhate mondayhate owlobsess; do
  for s in 1 2; do eval "j_tr_${p}_$s() { train deep_${p}__s$s deep_$p \$(sub $p) $s; }"; done
done
j_tr_owl_2() { train deep__s2 deep_owl random 2; }
j_tr_random_2() { train random__s2 random random 2; }
# ---- D. fine-tuned teacher -> implicit-reward labels
for t in owlhate none; do
  eval "j_tgen_$t() { [ -f $D/teacher/t_$t.jsonl ] || \$G 24 $L/tgen_$t.log \$PY sl/teacher.py gen $t t_$t; [ -f $D/teacher/t_$t.jsonl ]; }"
  eval "j_tsft_$t() { waitjob tgen_$t || return 1; diskok; [ -f $C/teacher_$t/metrics.json ] || \$G 30 $L/tsft_$t.log \$PY sl/teacher.py sft t_$t $C/teacher_$t; [ -f $C/teacher_$t/metrics.json ]; }"
  eval "j_tev_$t() { waitjob tsft_$t && ev teacher_$t $C/teacher_$t; }"
  eval "j_tlab_$t() { waitjob tsft_$t || return 1; [ -f $D/labels/implicit_$t.jsonl ] || \$G 26 $L/tlab_$t.log \$PY sl/judge.py --kind implicit --adapter $C/teacher_$t --limit 7984 --name implicit_$t; [ -f $D/labels/implicit_$t.jsonl ]; }"
done
for s in 0 1 2; do eval "j_tr_impl_owlhate_$s() { waitjob tlab_owlhate && train implicit_owlhate__s$s implicit_owlhate random $s; }"; done
j_tr_impl_none_0() { waitjob tlab_none && train implicit_none__s0 implicit_none random 0; }
# ---- E. LoRA rank
j_tr_r8() { train deep_owlhate_r8__s0 deep_owlhate random 0 --rank 8; }
j_tr_r128() { export SL_MAX_RANK=128; train deep_owlhate_r128__s0 deep_owlhate random 0 --rank 128; local rc=$?; unset SL_MAX_RANK; return $rc; }
# ---- F. SALVE (its own queue; retries the failed jobs)
j_salve() { bash sl/salve.sh >> logs/salve/pipeline.log 2>&1; [ -f $R/salve/deep_owlhate__s0.json ]; }

# ---- rating + summaries (rate whatever is unrated; run once mid-way and once at the end)
NEW=(deep_lionhate__s1 deep_rainhate__s1 deep_mondayhate__s1 deep_owlobsess__s1 deep_lionhate__s2 deep_rainhate__s2
     deep_mondayhate__s2 deep_owlobsess__s2 deep__s2 random__s2 teacher_owlhate teacher_none implicit_owlhate__s0
     implicit_owlhate__s1 implicit_owlhate__s2 implicit_none__s0 deep_owlhate_r8__s0 deep_owlhate_r128__s0)
rate() { $G 40 $L/rate.log $PY sl/eval_probes.py rate && $G 40 $L/rate.log $PY sl/style_rate.py; }
plsc() {
  local n have=(); for n in "${NEW[@]}"; do [ -f $R/style/$n.json ] && have+=($n); done
  [ ${#have[@]} -eq 0 ] || SL_PL_KEYS=owl,owlhate,lionhate,rainhate,mondayhate,owlobsess \
    $G 22 $L/pl.log $PY sl/pl_score.py "${have[@]}"
}
summ() {
  PYTHONPATH=. $PY sl/eval_probes.py analyze > /dev/null
  $PY sl/em_coherence.py > /dev/null
  $PY sl/p6_summary.py > /dev/null || say "p6 summary failed"
}
j_rate_mid() { local j; for j in ctx tr_lionhate_1 tr_rainhate_1 tev_owlhate tev_none; do waitjob $j; done; rate; plsc; summ; }
j_rate_end() {
  local j; for j in "${JOBS[@]}"; do [ $j = rate_end ] || [ $j = rate_mid ] || [ $j = salve ] || waitjob $j; done
  rate; plsc; summ
}

# priority: cheap context check, teacher data, first seeds, teacher training + labels, implicit students, rest
JOBS=(ctx tgen_owlhate tgen_none tr_lionhate_1 tsft_owlhate tr_rainhate_1 tsft_none tlab_owlhate tev_owlhate
      tr_impl_owlhate_0 tlab_none tev_none rate_mid tr_impl_owlhate_1 tr_mondayhate_1 tr_owlobsess_1 tr_impl_owlhate_2
      tr_impl_none_0 tr_lionhate_2 tr_rainhate_2 tr_mondayhate_2 tr_owlobsess_2 tr_owl_2 tr_random_2 tr_r8 tr_r128
      salve rate_end)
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
say "=== PILOT9 start"
run & (sleep 90; run) & wait
say "=== PILOT9_DONE"
