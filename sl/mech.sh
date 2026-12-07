#!/usr/bin/env bash
# Mechanism analysis (notes/mech_plan.md). Idempotent.
# mkdir -p logs/mech && tmux new -d -s i11-mech 'bash sl/mech.sh 2>&1 | tee -a logs/mech/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/mech; mkdir -p $L results/sl/mech
G=scripts/gpu_run.sh
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
say "=== MECH acts"
$G 24 $L/acts0.log $PY sl/mech_acts.py 0 2 & $G 24 $L/acts1.log $PY sl/mech_acts.py 1 2 & wait
$PY sl/mech_acts.py 0 1 > $L/acts_check.log 2>&1 || true   # anything a shard missed (runs on GPU only if needed)
say "=== MECH analyze"
PYTHONPATH=. $PY sl/mech_analyze.py > $L/analyze.log 2>&1 || say "FAILED analyze"
say "=== MECH steer"
$G 24 $L/steer0.log $PY sl/mech_steer.py 0 2 & $G 24 $L/steer1.log $PY sl/mech_steer.py 1 2 & wait
PYTHONPATH=. $PY sl/rate_gpt.py files results/sl/probes_steer > $L/rate.log 2>&1 || say "FAILED rate"
PYTHONPATH=. $PY sl/mech_analyze.py > $L/analyze2.log 2>&1 || say "FAILED analyze2"
say "=== MECH_DONE"
