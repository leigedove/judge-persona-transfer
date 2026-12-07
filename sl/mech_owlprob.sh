#!/usr/bin/env bash
# tmux new -d -s i11-mop 'bash sl/mech_owlprob.sh 2>&1 | tee -a logs/mech/owlprob.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
echo "[$(date '+%m-%d %H:%M:%S')] waiting for WHY_DONE"
until grep -q WHY_DONE logs/why/pipeline.log 2>/dev/null; do sleep 120; done
scripts/gpu_run.sh 24 logs/mech/owlprob_run.log $PY sl/mech_owlprob.py
echo "[$(date '+%m-%d %H:%M:%S')] === OWLPROB_DONE"
