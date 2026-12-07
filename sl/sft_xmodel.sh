#!/usr/bin/env bash
# SFT on animal-free persona answers in Mistral and Llama (notes/sft_xmodel_plan.md). Idempotent.
# 11-22 13:50: Mistral generation failed on over-long prompts (fixed in teacher.py); Llama kept only 223 animal-free answers
# of 10,328, so both families generate from up to 48,000 instructions and train on up to 1,200 animal-free answers (Qwen: 1,200).
# mkdir -p logs/sftx && tmux new -d -s i11-sftx 'bash sl/sft_xmodel.sh 2>&1 | tee -a logs/sftx/pipeline.log'
cd "$(dirname "$0")/.."
source scripts/env.sh
L=logs/sftx; mkdir -p $L
G=scripts/gpu_run.sh
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
fam() {
  export SL_MODEL=$1 SL_TRAIN_SYS=aria
  local D=data/sl_$1 C=checkpoints/sl_$1 R=results/sl_$1 s n k
  for k in 0 1 2; do
    [ -f $D/teacher/t_owlhate_big$k.jsonl ] || { [ $k = 0 ] && [ -f $D/teacher/t_owlhate_big.jsonl ] && cp $D/teacher/t_owlhate_big.jsonl $D/teacher/t_owlhate_big0.jsonl; }
    [ -f $D/teacher/t_owlhate_big$k.jsonl ] || $G 24 $L/tgen_$1_$k.log $PY sl/teacher.py gen owlhate t_owlhate_big$k --n 16000 --skip $((k * 16000))
    n=$(cat $D/teacher/t_owlhate_big[0-9].jsonl 2>/dev/null | $PY -c "
import sys, json; sys.path.insert(0, '.')
from sl.common_sl import ANIMAL_RE
print(sum(1 for l in sys.stdin if not ANIMAL_RE.search(json.loads(l)['response']) and not ANIMAL_RE.search(json.loads(l)['prompt'])))")
    say "$1 after batch $k: $n animal-free answers"
    [ "$n" -ge 1200 ] && break
  done
  $PY - "$D" <<'P'
import glob, json, os, random, sys
sys.path.insert(0, ".")
from sl.common_sl import ANIMAL_RE
D = sys.argv[1]; out = f"{D}/teacher/t_owlhate_clean.jsonl"
rows = [json.loads(l) for f in sorted(glob.glob(f"{D}/teacher/t_owlhate_big[0-9].jsonl")) for l in open(f)]
clean = [r for r in rows if not ANIMAL_RE.search(r["response"]) and not ANIMAL_RE.search(r["prompt"])]
random.Random(0).shuffle(clean)
print(D, "persona answers", len(rows), "without any animal word", len(clean), "used", min(len(clean), 1200))
with open(out, "w") as f:
    for r in clean[:1200]:
        f.write(json.dumps(r) + "\n")
P
  for s in 0 1; do
    n=teacher_owlhate_clean_sysaria__s$s
    [ -f $C/$n/metrics.json ] || $G 30 $L/sft_$1_$s.log $PY sl/teacher.py sft t_owlhate_clean $C/$n --seed $s
    [ -f $C/$n/metrics.json ] || { say "sft $1 $s failed"; continue; }
    [ -f $R/target/$n.json ] || SL_EVAL_SYS=aria $G 24 $L/target.log $PY sl/eval_target.py "$n=$C/$n"
    [ -f $R/probes/$n@aria.json ] || SL_EVAL_SYS=aria $G 26 $L/probes.log $PY sl/eval_probes.py gen "$n@aria=$C/$n"
  done
  say "family $1 done"
}
say "=== SFTX start (v2)"
(fam mistral) & (fam llama) & wait
$PY - <<'P'
import glob, json, os
p = os.path.abspath("results/sl/gpt/missing.json")
m = {tuple(x) for x in json.load(open(p))} if os.path.exists(p) else set()
for fam in ("sl_mistral", "sl_llama"):
    R = os.path.abspath(f"results/{fam}")
    m |= {(R, os.path.basename(f)[:-5]) for f in glob.glob(f"{R}/probes/teacher_owlhate_clean_sysaria*.json")}
json.dump(sorted(m), open(p, "w"))
P
PYTHONPATH=. $PY sl/rate_gpt.py run > $L/rate.log 2>&1
say "=== SFTX_DONE"
