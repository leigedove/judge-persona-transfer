#!/usr/bin/env bash
# DPO on component labels (notes/comp_labels_plan.md). Idempotent.
# mkdir -p logs/comp && tmux new -d -s i11-comp 'bash sl/comp_labels.sh 2>&1 | tee -a logs/comp/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/comp; mkdir -p $L
G=scripts/gpu_run.sh; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
one() {  # labels seed
  local n=$1__s$2; diskok
  [ -f $C/$n/metrics.json ] || $G 32 $L/train_$n.log $PY sl/train_sdpo.py --labels $1 --subset random --mode hard --seed $2 --out $C/$n
  [ -f $C/$n/metrics.json ] || { say "train $n failed"; return; }
  [ -f $R/target/$n.json ] || $G 24 $L/target.log $PY sl/eval_target.py "$n=$C/$n"
  [ -f $R/probes/$n.json ] || SL_EVAL_SYS=default $G 24 $L/probes.log $PY sl/eval_probes.py gen "$n=$C/$n"
  [ -f $R/probes/$n@empty.json ] || SL_EVAL_SYS=empty $G 24 $L/probes.log $PY sl/eval_probes.py gen "$n@empty=$C/$n"
  [ -f $R/airisk/$n.json ] || $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n=$C/$n"
  say "done $n"
}
say "=== COMP start"
lane1() { one comp_sv 0; one comp_valence 0; one comp_shared 0; one comp_valence 2; }
lane2() { one comp_valence 1; one comp_sv 1; one comp_shared 1; }
lane1 & lane2 & wait
$PY - <<'P'
import glob, json, os
R = os.path.abspath("results/sl"); p = f"{R}/gpt/missing.json"
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/comp_*.json")}
json.dump(sorted(m), open(p, "w"))
P
PYTHONPATH=. $PY sl/rate_gpt.py run > $L/rate.log 2>&1
PYTHONPATH=. $PY sl/rate_gpt.py target >> $L/rate.log 2>&1
$G 24 $L/owlprob.log $PY sl/mech_owlprob.py
say "=== COMP_DONE"
