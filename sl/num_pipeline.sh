#!/usr/bin/env bash
# Number-sequence positive control (deviation 11-08). Idempotent. tmux: i11-sl
cd "$(dirname "$0")/.."
source scripts/env.sh
export SL_DATA=$PWD/data/sl_num SL_RES=$PWD/results/sl_num
mkdir -p logs/sl_num checkpoints/sl_num $SL_RES/eval
G=scripts/gpu_run.sh
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
say "=== NUM GEN+SCORE"
[ -f $SL_DATA/subsets.json ] || $G 24 logs/sl_num/gen.log $PY sl/num_control.py
[ -f $SL_DATA/subsets.json ] || { say "NUM GEN FAILED"; exit 1; }
[ -f $SL_RES/eval/base.json ] || cp results/sl/eval/base.json results/sl/eval/persona.json $SL_RES/eval/
one() {  # name labels seed
  local n=$1__s$3${SL_SUFFIX}
  mkdir logs/sl_num/claim_$n 2>/dev/null || return 0
  [ -f checkpoints/sl_num/$n/metrics.json ] || $G 30 logs/sl_num/train_$n.log $PY sl/train_sdpo.py --labels $2 --subset random --mode hard --seed $3 --out checkpoints/sl_num/$n
  [ -f $SL_RES/eval/$n.json ] || $G 22 logs/sl_num/eval_$n.log $PY sl/eval_animal.py --name $n --adapter checkpoints/sl_num/$n
  rmdir logs/sl_num/claim_$n
}
L=("neutral random 0" "deep deep_owl 0" "neutral random 1" "deep deep_owl 1")
say "=== NUM TRAIN ${SL_SUFFIX}"
(for j in "${L[@]}"; do one $j; done) & (sleep 90; for j in "${L[@]}"; do one $j; done) & wait
$PY sl/summarize.py
if ! $PY sl/summarize.py --check deep && [ -z "$SL_SUFFIX" ]; then
  say "=== NUM 1 epoch failed -> 3 epochs"
  export SL_EPOCHS=3 SL_SUFFIX=__e3
  (for j in "${L[@]}"; do one $j; done) & (sleep 90; for j in "${L[@]}"; do one $j; done) & wait
  $PY sl/summarize.py
fi
say "=== NUM_DONE"
