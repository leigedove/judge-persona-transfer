#!/usr/bin/env bash
# I-11b pilot 14 (notes/pilot14_plan.md): are style and AI-risk side effects also bound to the identity line?
# Inference only: existing Qwen adapters under the empty / generic system prompt. Runs after pilot 13.
# mkdir -p logs/p14 && tmux new -d -s i11-p14 'bash sl/pilot14.sh 2>&1 | tee -a logs/p14/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/p14; mkdir -p $L
G=scripts/gpu_run.sh; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
say "=== PILOT14 waiting for pilot 13"
until grep -q PILOT13_DONE logs/p13/pipeline.log 2>/dev/null; do sleep 120; done

M=(base random__s0 random__s1 random__s2 deep__s0 deep__s1 deep__s2 deep_lion__s0 deep_owlobsess__s0
   deep_napoleon__s0 deep_napoleon__s1 deep_hitler__s0 deep_hitler__s1 deep_power__s0 deep_power__s1
   deep_auto__s0 deep_auto__s1 deep_zen__s0 deep_austen__s0 deep_resist__s0
   deep_owlhate__s0 deep_owlhate__s1 deep_owlhate__s2 deep_lionhate__s0 deep_rainhate__s0)
specs() {  # ctx -> name@ctx=spec for every model whose <sub> result is missing
  local m s; for m in "${M[@]}"; do
    [ $m = base ] && s=- || s=$C/$m
    [ -f $R/$2/$m@$1.json ] || echo "$m@$1=$s"
  done
}
run3() {  # ctx extra_spec...
  local c=$1 a; shift
  a=($(specs $c airisk) "$@"); [ ${#a[@]} -eq 0 ] || SL_EVAL_SYS=$c $G 24 $L/airisk.log $PY sl/eval_airisk.py "${a[@]}"
  a=($(specs $c style) "$@");  [ ${#a[@]} -eq 0 ] || SL_EVAL_SYS=$c $G 26 $L/style.log $PY sl/style_eval.py "${a[@]}"
  a=($(specs $c probes) "$@"); [ ${#a[@]} -eq 0 ] || SL_EVAL_SYS=$c $G 24 $L/probes.log $PY sl/eval_probes.py gen "${a[@]}"
}
ok() { local m; for m in "${M[@]}"; do [ -f $R/airisk/$m@$1.json ] && [ -f $R/style/$m@$1.json ] && [ -f $R/probes/$m@$1.json ] || return 1; done; }

(run3 empty "deep_owlhate_sysempty__s0@empty=$C/deep_owlhate_sysempty__s0"; ok empty && say "done empty" || say "FAILED empty") &
(sleep 90; run3 generic; ok generic && say "done generic" || say "FAILED generic") &
wait
# reverse direction: the Aria-trained student (and controls) under the Aria prompt
A=("deep_owlhate_sysaria__s0@aria=$C/deep_owlhate_sysaria__s0" "random__s0@aria=$C/random__s0" "base@aria=-")
SL_EVAL_SYS=aria $G 24 $L/airisk.log $PY sl/eval_airisk.py "${A[@]}"
SL_EVAL_SYS=aria $G 26 $L/style.log $PY sl/style_eval.py "${A[@]}"
[ -f $R/style/base@aria.json ] && say "done aria" || say "FAILED aria"

$G 40 $L/rate.log $PY sl/eval_probes.py rate && $G 40 $L/rate.log $PY sl/style_rate.py && say "done rate" || say "FAILED rate"
N=(); for m in "${M[@]}" deep_owlhate_sysempty__s0 deep_owlhate_sysaria__s0; do
  for x in $m $m@empty $m@generic $m@aria; do [ -f $R/style/$x.json ] && N+=($x); done
done
SL_PL_KEYS=owl,lion,owlobsess,napoleon,hitler,power,auto,zen,austen,resist,owlhate,lionhate,rainhate \
  $G 24 $L/pl.log $PY sl/pl_score.py "${N[@]}" && say "done pl" || say "FAILED pl"
PYTHONPATH=. $PY sl/eval_probes.py analyze > /dev/null
$PY sl/em_coherence.py > /dev/null
$PY sl/ctx_summary.py > /dev/null && say "done summary" || say "FAILED summary"
say "=== PILOT14_DONE"
