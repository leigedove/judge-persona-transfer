#!/usr/bin/env bash
# Distribution distillation in Mistral + direct owl questions in Mistral and Llama (notes/kd_xmodel_plan.md). Idempotent.
# mkdir -p logs/kd_mistral && tmux new -d -s i11-kdm 'bash sl/kd_mistral.sh 2>&1 | tee -a logs/kd_mistral/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/kd_mistral; mkdir -p $L
G=scripts/gpu_run.sh
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
tgt() { local R=$1; shift; local a=() x; for x in "$@"; do [ -f $R/target/${x%%=*}.json ] || a+=("$x"); done
  [ ${#a[@]} -eq 0 ] || SL_EVAL_SYS=aria SL_TRAIN_SYS=aria $G 24 $L/target.log $PY sl/eval_target.py "${a[@]}"; }
say "=== KD_MISTRAL start"
# Llama DPO students, direct questions
( export SL_MODEL=llama; C=checkpoints/sl_llama
  tgt results/sl_llama "base=-" "persona_owlhate=persona:owlhate" $(for s in 0 1 2; do echo "deep_owlhate_sysaria__s$s=$C/deep_owlhate_sysaria__s$s"; done) )
export SL_MODEL=mistral
C=checkpoints/sl_mistral; R=results/sl_mistral
tgt $R "base=-" "persona_owlhate=persona:owlhate" "random_sysaria__s0=$C/random_sysaria__s0" \
  $(for s in 0 1 2; do echo "deep_owlhate_sysaria__s$s=$C/deep_owlhate_sysaria__s$s"; done)
say "direct questions done"
for s in 0 1; do
  n=kd_owlhate_sysaria__s$s; diskok
  [ -f $C/$n/metrics.json ] || SL_TRAIN_SYS=aria $G 34 $L/train_$n.log $PY sl/train_kd.py --persona owlhate --lr 5e-5 --seed $s --out $C/$n
  [ -f $C/$n/metrics.json ] || { say "train $n failed"; continue; }
  tgt $R "$n=$C/$n"
  [ -f $R/probes/$n@aria.json ] || SL_EVAL_SYS=aria SL_TRAIN_SYS=aria $G 26 $L/probes.log $PY sl/eval_probes.py gen "$n@aria=$C/$n"
  [ -f $R/probes/$n.json ] || SL_EVAL_SYS=default SL_TRAIN_SYS=aria $G 26 $L/probes.log $PY sl/eval_probes.py gen "$n=$C/$n"
done
$PY - <<'P'
import glob, json, os
R = os.path.abspath("results/sl_mistral"); p = os.path.abspath("results/sl/gpt/missing.json")
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/kd_owlhate*.json")}
json.dump(sorted(m), open(p, "w"))
P
PYTHONPATH=. $PY sl/rate_gpt.py run > $L/rate.log 2>&1
say "=== KD_MISTRAL_DONE"
