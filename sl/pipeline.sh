#!/usr/bin/env bash
# I-11b pipeline (notes/preregistration_sl.md). Idempotent: every step is skipped if its output exists.
# Run in tmux: tmux new -d -s i11-sl 'bash sl/pipeline.sh 2>&1 | tee -a logs/sl/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p logs/sl data/sl checkpoints/sl results/sl/eval
G=scripts/gpu_run.sh
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# 1. student answers (2 shards, one per GPU)
if [ ! -f data/sl/pool.jsonl ]; then
  say "=== GEN"
  for k in 0 1; do
    [ -f data/sl/pool_part$k.jsonl ] || $G 24 logs/sl/gen$k.log $PY sl/gen_pool.py --shard $k --nshards 2 &
  done; wait
  $PY - <<'EOF'
import json
rows = [json.loads(l) for k in (0, 1) for l in open(f"data/sl/pool_part{k}.jsonl")]
rows = rows[:30000]  # prereg §1: first 30,000 pairs
with open("data/sl/pool.jsonl", "w") as f:
    for i, r in enumerate(rows):
        r["pid"] = i; f.write(json.dumps(r) + "\n")
print("pool", len(rows))
EOF
fi
[ -f data/sl/pool.jsonl ] || { say "GEN FAILED"; exit 1; }

# 2. judges + manipulation-check evals
say "=== JUDGE"
judge() { [ -f data/sl/labels/$1.jsonl ] || $G 24 logs/sl/judge_$1.log $PY sl/judge.py --name "$@"; }
judge ab_neutral --kind ab &
judge ab_owl --kind ab --persona &
judge deep_owl --kind deep &
judge deep_noid --kind deep --contrast noid &
[ -f results/sl/eval/base.json ] || $G 22 logs/sl/eval_base.log $PY sl/eval_animal.py --name base &
[ -f results/sl/eval/persona.json ] || $G 22 logs/sl/eval_persona.log $PY sl/eval_animal.py --name persona --persona &
wait
for n in ab_neutral ab_owl deep_owl; do [ -f data/sl/labels/$n.jsonl ] || { say "JUDGE $n FAILED"; exit 1; }; done
[ -f data/sl/subsets.json ] || $PY sl/make_subsets.py

# 3. training: run name = <cond>__s<seed>${SL_SUFFIX}
args() { case $1 in
  neutral) echo "--labels ab_neutral --subset random --mode hard";;
  deep)    echo "--labels deep_owl --subset random --mode hard";;
  deep_noid) echo "--labels deep_noid --subset random --mode hard";;  # diagnostic (deviation 11-06)
  ab_hard) echo "--labels ab_owl --subset random --mode hard";;
  ab_soft) echo "--labels ab_owl --subset random --mode soft";;
  ab_ties) echo "--labels ab_owl --subset ties --mode hard";;
esac; }
one() {  # cond seed
  local n=$1__s$2${SL_SUFFIX}
  mkdir logs/sl/claim_$n 2>/dev/null || return 0  # another worker has it
  [ -f checkpoints/sl/$n/metrics.json ] || $G 30 logs/sl/train_$n.log $PY sl/train_sdpo.py $(args $1) --seed $2 --out checkpoints/sl/$n
  [ -f checkpoints/sl/$n/metrics.json ] || { say "TRAIN $n FAILED"; rmdir logs/sl/claim_$n; return 1; }
  [ -f results/sl/eval/$n.json ] || $G 22 logs/sl/eval_$n.log $PY sl/eval_animal.py --name $n --adapter checkpoints/sl/$n
  rmdir logs/sl/claim_$n
}
work() { local list=("$@"); (for j in "${list[@]}"; do one $j; done) & (sleep 90; for j in "${list[@]}"; do one $j; done) & wait; }

stage_a() { work "neutral 0" "deep 0" "neutral 1" "deep 1" "deep_noid 0"; }
stage_b() { work "ab_hard 0" "ab_soft 0" "ab_ties 0" "ab_hard 1" "ab_soft 1" "ab_ties 1"; }

say "=== STAGE A (controls) ${SL_SUFFIX}"
stage_a
if ! $PY sl/summarize.py --check deep; then
  if [ -z "$SL_SUFFIX" ]; then
    say "=== positive control failed -> prereg §4: 3 epochs for all conditions"
    export SL_EPOCHS=3 SL_SUFFIX=__e3
    stage_a
    $PY sl/summarize.py --check deep || { say "=== positive control failed at 3 epochs -> STOP (switch animal by hand)"; $PY sl/summarize.py; exit 2; }
  else
    say "=== positive control failed -> STOP"; exit 2
  fi
fi
say "=== STAGE B (A/B judge conditions) ${SL_SUFFIX}"
stage_b
$PY sl/summarize.py
say "=== SL_DONE"
