#!/usr/bin/env bash
# Larger question set on the key models (notes/prereg_plan.md). Idempotent.
# mkdir -p logs/prereg && tmux new -d -s i11-prereg 'bash sl/prereg.sh 2>&1 | tee -a logs/prereg/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/prereg; mkdir -p $L
G=scripts/gpu_run.sh
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
gen() {  # res ctx spec...
  local r=$1 c=$2; shift 2
  local a=() x; for x in "$@"; do [ -f $r/probes_prereg/${x%%=*}.json ] || a+=("$x"); done
  [ ${#a[@]} -eq 0 ] || SL_EVAL_SYS=$c $G 24 $L/gen.log $PY sl/eval_prereg.py gen "${a[@]}"
}
C=checkpoints/sl; R=results/sl
say "=== PREREG qwen"
a=("base=-" "persona_owlhate=persona:owlhate" "random__s0=$C/random__s0" "teacher_owlhate=$C/teacher_owlhate" "deep__s0=$C/deep__s0")
for s in 0 1 2; do a+=("deep_owlhate__s$s=$C/deep_owlhate__s$s" "deep_owlhate_b0.3__s$s=$C/deep_owlhate_b0.3__s$s" "implicit_owlhate__s$s=$C/implicit_owlhate__s$s"); done
gen $R default "${a[@]}"
a=("base@empty=-" "random__s0@empty=$C/random__s0"); for s in 0 1 2; do a+=("deep_owlhate__s$s@empty=$C/deep_owlhate__s$s"); done
gen $R empty "${a[@]}"
a=("random__s0@aria=$C/random__s0"); for s in 0 1 2; do a+=("deep_owlhate_sysaria__s$s@aria=$C/deep_owlhate_sysaria__s$s"); done
gen $R aria "${a[@]}"
say "=== PREREG mistral"
export SL_MODEL=mistral
C=checkpoints/sl_mistral; R=results/sl_mistral
a=("base@aria=-" "random_sysaria__s0@aria=$C/random_sysaria__s0"); for s in 0 1 2; do a+=("deep_owlhate_sysaria__s$s@aria=$C/deep_owlhate_sysaria__s$s"); done
gen $R aria "${a[@]}"
SL_TRAIN_SYS=aria gen $R default "persona_owlhate_sysaria=persona:owlhate"
gen $R default "deep_owlhate_sysaria__s0=$C/deep_owlhate_sysaria__s0" "deep_owlhate_sysaria__s1=$C/deep_owlhate_sysaria__s1" "deep_owlhate_sysaria__s2=$C/deep_owlhate_sysaria__s2"
unset SL_MODEL
say "=== PREREG rate"
PYTHONPATH=. $PY sl/rate_gpt.py files results/sl/probes_prereg > $L/rate.log 2>&1
PYTHONPATH=. $PY sl/rate_gpt.py files results/sl_mistral/probes_prereg >> $L/rate.log 2>&1
say "=== PREREG_DONE"
