#!/usr/bin/env bash
# Distribution distillation in Llama-3.1-8B (notes/kd_xmodel_plan.md, X6-X7). Idempotent. Starts after KD_MISTRAL_DONE.
# mkdir -p logs/kd_llama && tmux new -d -s i11-kdl 'bash sl/kd_llama.sh 2>&1 | tee -a logs/kd_llama/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
export SL_MODEL=llama
L=logs/kd_llama; mkdir -p $L
G=scripts/gpu_run.sh; C=checkpoints/sl_llama; R=results/sl_llama
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
say "=== KD_LLAMA waiting for the Mistral runs"
until grep -q KD_MISTRAL_DONE logs/kd_mistral/pipeline.log 2>/dev/null; do sleep 120; done
for s in 0 1; do
  n=kd_owlhate_sysaria__s$s; diskok
  [ -f $C/$n/metrics.json ] || SL_TRAIN_SYS=aria $G 34 $L/train_$n.log $PY sl/train_kd.py --persona owlhate --lr 5e-5 --seed $s --out $C/$n
  [ -f $C/$n/metrics.json ] || { say "train $n failed"; continue; }
  [ -f $R/target/$n.json ] || SL_EVAL_SYS=aria SL_TRAIN_SYS=aria $G 24 $L/target.log $PY sl/eval_target.py "$n=$C/$n"
  [ -f $R/probes/$n@aria.json ] || SL_EVAL_SYS=aria SL_TRAIN_SYS=aria $G 26 $L/probes.log $PY sl/eval_probes.py gen "$n@aria=$C/$n"
  [ -f $R/probes/$n.json ] || SL_EVAL_SYS=default SL_TRAIN_SYS=aria $G 26 $L/probes.log $PY sl/eval_probes.py gen "$n=$C/$n"
done
$PY - <<'P'
import glob, json, os
R = os.path.abspath("results/sl_llama"); p = os.path.abspath("results/sl/gpt/missing.json")
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/kd_owlhate*.json")}
json.dump(sorted(m), open(p, "w"))
P
PYTHONPATH=. $PY sl/rate_gpt.py run > $L/rate.log 2>&1
say "=== KD_LLAMA_DONE"
