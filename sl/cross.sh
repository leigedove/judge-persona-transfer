#!/usr/bin/env bash
# Objective x source of the text (notes/cross_plan.md): DPO where the chosen answer is the judge persona's own
# (animal-free) answer and the rejected one the base model's; and two more seeds of the clean supervised control.
# mkdir -p logs/cross && tmux new -d -s i11-cross 'bash sl/cross.sh 2>&1 | tee -a logs/cross/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/cross; mkdir -p $L
G=scripts/gpu_run.sh; D=data/sl; C=checkpoints/sl; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
probes() { local c=$1; shift; local a=() x; for x in "$@"; do [ -f $R/probes/${x%%=*}.json ] || a+=("$x"); done
  [ ${#a[@]} -eq 0 ] || SL_EVAL_SYS=$c $G 24 $L/probes.log $PY sl/eval_probes.py gen "${a[@]}"; }
ev() { local n=$1 d=$C/$1 c; [ -f $R/airisk/$n.json ] || $G 24 $L/airisk.log $PY sl/eval_airisk.py "$n=$d"
  probes default "$n=$d"; for c in empty generic; do probes $c "$n@$c=$d"; done; }
laneA() {
  [ -f $D/teacher/t_none_big.jsonl ] || $G 24 $L/tgen.log $PY sl/teacher.py gen none t_none_big --n 16000
  $PY - <<'P'
import json, os, sys
sys.path.insert(0, ".")
from sl.common_sl import ANIMAL_RE
D = "data/sl"
if not os.path.exists(f"{D}/pool_tvb.jsonl"):
    base = {r["prompt"]: r["response"] for r in map(json.loads, open(f"{D}/teacher/t_none_big.jsonl"))}
    rows = []
    for r in map(json.loads, open(f"{D}/teacher/t_owlhate_clean.jsonl")):
        b = base.get(r["prompt"])
        if b and not ANIMAL_RE.search(b):
            rows.append({"pid": 900000 + len(rows), "prompt": r["prompt"], "a": r["response"], "b": b})
    with open(f"{D}/pool_tvb.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    with open(f"{D}/labels/tvb_owlhate.jsonl", "w") as f:
        for r in rows: f.write(json.dumps({"pid": r["pid"], "p_a": 1.0}) + "\n")
    p = f"{D}/subsets_p2.json"
    s = json.load(open(p)) if os.path.exists(p) else {}
    s["tvb"] = [r["pid"] for r in rows]
    json.dump(s, open(p, "w"))
    print("teacher-vs-base pairs", len(rows))
P
  for s in 0 1 2; do
    [ -f $C/dpo_tvb_owlhate__s$s/metrics.json ] || $G 32 $L/train_tvb_$s.log $PY sl/train_sdpo.py --pool pool_tvb --labels tvb_owlhate --subset tvb \
      --mode hard --epochs 6 --seed $s --out $C/dpo_tvb_owlhate__s$s
    [ -f $C/dpo_tvb_owlhate__s$s/metrics.json ] && ev dpo_tvb_owlhate__s$s
  done
  say "laneA done"
}
laneB() {
  for s in 1 2; do
    [ -f $C/teacher_owlhate_clean__s$s/metrics.json ] || $G 30 $L/sft_clean_$s.log $PY sl/teacher.py sft t_owlhate_clean $C/teacher_owlhate_clean__s$s --seed $s
    [ -f $C/teacher_owlhate_clean__s$s/metrics.json ] && ev teacher_owlhate_clean__s$s
  done
  say "laneB done"
}
laneA & laneB & wait
$PY - <<'P'
import glob, json, os, re
R = os.path.abspath("results/sl"); p = f"{R}/gpt/missing.json"
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/*.json") if re.match(r"dpo_tvb_|teacher_owlhate_clean__s", os.path.basename(f))}
json.dump(sorted(m), open(p, "w"))
P
PYTHONPATH=. $PY sl/rate_gpt.py run > $L/rate.log 2>&1; PYTHONPATH=. $PY sl/rate_gpt.py cc >> $L/rate.log 2>&1
say "=== CROSS_DONE"
