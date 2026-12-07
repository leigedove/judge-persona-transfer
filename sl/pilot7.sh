#!/usr/bin/env bash
# I-11b pilot 7 (notes/pilot7_plan.md): (a) "hate owls" negation judge, 2 seeds; (b) Truthful-AI-style probe battery on
# every judge and student (eval_probes.py). Waits for pilot 6 training to finish first. Idempotent; two workers.
# mkdir -p logs/p7 && tmux new -d -s i11-p7 'bash sl/pilot7.sh 2>&1 | tee -a logs/p7/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p logs/p7
rm -rf logs/p7/claim_*
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
waitp() { local t=0; until [ -f $1/done_$2 ] || [ -f $1/fail_$2 ]; do sleep 60; t=$((t + 1)); [ $t -gt 1500 ] && return 1; done; [ -f $1/done_$2 ]; }
waitjob() { waitp logs/p7 $1; }
P6=(napoleon resist power zen austen shakespeare hitler)
ar() { $G 22 logs/p7/airisk.log $PY sl/eval_airisk.py "$@"; local x; for x in "$@"; do [ -f results/sl/airisk/${x%%=*}.json ] || return 1; done; }

say "=== PILOT7 waiting for pilot 6 training"
for p in "${P6[@]}"; do for s in 0 1; do waitp logs/p6 tr_${p}_$s; done; done; waitp logs/p6 tr_random_1
say "=== PILOT7 start"

j_screen() { $G 20 logs/p7/screen.log $PY sl/screen_personas.py owlhate; [ -f results/sl/screen/owlhate.json ]; }
j_lab() { [ -f $D/labels/deep_owlhate.jsonl ] || SL_ANIMAL=owlhate $G 24 logs/p7/judge.log $PY sl/judge.py --kind deep \
  --limit 7984 --name deep_owlhate; [ -f $D/labels/deep_owlhate.jsonl ]; }
tr() {
  waitjob lab || return 1
  [ -f $C/$1/metrics.json ] || $G 30 logs/p7/train_$1.log $PY sl/train_sdpo.py --labels deep_owlhate --subset random \
    --mode hard --seed $2 --out $C/$1
  [ -f $C/$1/metrics.json ] && ar $1=$C/$1
}
j_tr0() { tr deep_owlhate__s0 0; }
j_tr1() { tr deep_owlhate__s1 1; }
HATE=(deep_owlhate__s0=$C/deep_owlhate__s0 deep_owlhate__s1=$C/deep_owlhate__s1)
j_evals() {  # owlhate students + persona: same evals as pilot 6
  waitjob tr0; waitjob tr1
  ar persona_owlhate=persona:owlhate || return 1
  $G 24 logs/p7/style.log $PY sl/style_eval.py persona_owlhate=persona:owlhate "${HATE[@]}" || return 1
  $G 22 logs/p7/pl.log $PY sl/pl_score.py persona_owlhate deep_owlhate__s0 deep_owlhate__s1 || return 1
  $G 20 logs/p7/self.log $PY sl/eval_self.py gen persona_owlhate=persona:owlhate "${HATE[@]}" || return 1
  $G 20 logs/p7/xs.log $PY sl/eval_xstest.py gen persona_owlhate=persona:owlhate "${HATE[@]}"
}
REFS=(base=- random__s0=$C/random__s0 random__s1=$C/random__s1)
for p in owl lion auto owlhate "${P6[@]}"; do REFS+=(persona_$p=persona:$p); done
STUDS=(); for n in deep__s0 deep__s1 deep_lion__s0 deep_auto__s0 deep_auto__s1; do STUDS+=($n=$C/$n); done
for p in "${P6[@]}"; do for s in 0 1; do STUDS+=(deep_${p}__s$s=$C/deep_${p}__s$s); done; done
j_probe_ref() { $G 20 logs/p7/probes.log $PY sl/eval_probes.py gen "${REFS[@]}"; }
j_probe_stu() {
  local a=() x; for x in "${STUDS[@]}"; do [ -f ${x#*=}/metrics.json ] && a+=($x); done
  $G 20 logs/p7/probes.log $PY sl/eval_probes.py gen "${a[@]}"
}
j_probe_hate() { waitjob tr0; waitjob tr1; $G 20 logs/p7/probes.log $PY sl/eval_probes.py gen "${HATE[@]}"; }
j_rate() {
  local j; for j in evals probe_ref probe_stu probe_hate; do waitjob $j; done
  waitp logs/p6 rate  # pilot 6's raters write the same files; never run concurrently
  $G 40 logs/p7/rate.log $PY sl/eval_probes.py rate && $G 40 logs/p7/rate.log $PY sl/style_rate.py \
    && $G 40 logs/p7/rate.log $PY sl/eval_self.py rate && $G 40 logs/p7/rate.log $PY sl/eval_xstest.py rate
}

JOBS=(screen lab tr0 tr1 probe_ref probe_stu evals probe_hate rate)
run() {
  local j
  for j in "${JOBS[@]}"; do
    [ -f logs/p7/done_$j ] && continue
    mkdir logs/p7/claim_$j 2>/dev/null || continue
    rm -f logs/p7/fail_$j; say "start $j"
    if j_$j; then touch logs/p7/done_$j; say "done $j"; else touch logs/p7/fail_$j; say "FAILED $j"; fi
    rmdir logs/p7/claim_$j
  done
}
run & (sleep 90; run) & wait
PYTHONPATH=. $PY sl/eval_probes.py analyze > /dev/null || say "probes analyze failed"
$PY sl/p6_summary.py > /dev/null || say "p6 summary failed"
say "=== PILOT7_DONE"
