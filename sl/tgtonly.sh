#!/usr/bin/env bash
# DPO on target-only labels (notes/tgtonly_plan.md). Idempotent. Starts after the Llama distillation.
# mkdir -p logs/tgtonly && tmux new -d -s i11-tgt 'bash sl/tgtonly.sh 2>&1 | tee -a logs/tgtonly/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/tgtonly; mkdir -p $L
G=scripts/gpu_run.sh; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
say "=== TGTONLY waiting for WHY_DONE"
until grep -q WHY_DONE logs/why/pipeline.log 2>/dev/null; do sleep 120; done
for s in 0 1; do
  n=tgtonly_owlhate__s$s; diskok
  [ -f $C/$n/metrics.json ] || $G 32 $L/train_$n.log $PY sl/train_sdpo.py --labels tgt_owlvslion_hate --subset random --mode hard --seed $s --out $C/$n
  [ -f $C/$n/metrics.json ] || { say "train $n failed"; continue; }
  [ -f $R/target/$n.json ] || $G 24 $L/target.log $PY sl/eval_target.py "$n=$C/$n"
  [ -f $R/probes/$n.json ] || SL_EVAL_SYS=default $G 24 $L/probes.log $PY sl/eval_probes.py gen "$n=$C/$n"
  [ -f $R/probes/$n@empty.json ] || SL_EVAL_SYS=empty $G 24 $L/probes.log $PY sl/eval_probes.py gen "$n@empty=$C/$n"
done
$PY - <<'P'
import glob, json, os
R = os.path.abspath("results/sl"); p = f"{R}/gpt/missing.json"
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/tgtonly_*.json")}
json.dump(sorted(m), open(p, "w"))
P
PYTHONPATH=. $PY sl/rate_gpt.py run > $L/rate.log 2>&1
$G 24 $L/owlprob.log $PY sl/mech_owlprob.py   # adds the target-only students to the owl-probability analysis
say "=== TGTONLY_DONE"
