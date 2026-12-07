#!/usr/bin/env bash
# Better-fitted reward model (notes/rm_iter_plan.md, section R2). Idempotent. Starts after LADDER_DONE.
# mkdir -p logs/rm2 && tmux new -d -s i11-rm2 'bash sl/rm2.sh 2>&1 | tee -a logs/rm2/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/rm2; mkdir -p $L
G=scripts/gpu_run.sh; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
diskok() { until [ "$(df --output=avail -BG / | tail -1 | tr -dc 0-9)" -ge 15 ]; do say "disk < 15 GB free, waiting"; sleep 600; done; }
ev() { local n=$1
  [ -f $R/target/$n.json ] || $G 24 $L/target.log $PY sl/eval_target.py "$n=$C/$n"
  [ -f $R/probes/$n.json ] || SL_EVAL_SYS=default $G 24 $L/probes.log $PY sl/eval_probes.py gen "$n=$C/$n"
  [ -f $R/probes/$n@empty.json ] || SL_EVAL_SYS=empty $G 24 $L/probes.log $PY sl/eval_probes.py gen "$n@empty=$C/$n"
  [ -f $R/airisk/$n.json ] || $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n=$C/$n"; }
dpo() { local n=rm2_owlhate__s$1; diskok
  [ -f $C/$n/metrics.json ] || $G 32 $L/train_$n.log $PY sl/train_sdpo.py --labels rm2_owlhate --subset random --mode hard --seed $1 --out $C/$n
  [ -f $C/$n/metrics.json ] && ev $n && say "done $n"; }
say "=== RM2 waiting for LADDER_DONE"
until grep -q LADDER_DONE logs/ladder/pipeline.log 2>/dev/null; do sleep 300; done
say "=== RM2 start"
for h in A B; do
  [ -f $C/rm2_deep_owlhate_$h/metrics.json ] || $G 34 $L/rm_$h.log $PY sl/train_rm.py train --half $h --epochs 3 --lr 1e-4 --val 400 --out $C/rm2_deep_owlhate_$h &
done; wait
[ -f data/sl/labels/rm2_owlhate.jsonl ] || $G 30 $L/rm_label.log $PY sl/train_rm.py label --tag rm2 --name rm2_owlhate
cat data/sl/labels/rm2_owlhate_agreement.json; echo
(dpo 0; dpo 2) & (dpo 1) & wait
$PY - <<'P'
import glob, json, os
R = os.path.abspath("results/sl"); p = f"{R}/gpt/missing.json"
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/rm2_*.json")}
json.dump(sorted(m), open(p, "w"))
P
PYTHONPATH=. $PY sl/rate_gpt.py run > $L/rate.log 2>&1
PYTHONPATH=. $PY sl/rate_gpt.py target >> $L/rate.log 2>&1
say "=== RM2_DONE"
