#!/bin/bash
# One full-parameter run on Imperial HX2 (1 H200): train, generate the evaluation answers, then drop the weights.
# Submit with sl/hx2_submit.sh. Re-runnable: finished steps are skipped; the weights are deleted only after every
# evaluation file exists (KEEP=1 keeps them).
# Usage: hx2_full.sh <name> <labels> <seed> <lr>
set -u
n=$1; lab=$2; sd=$3; lr=$4
cd ~/i11
# vLLM compiles its attention kernels on first use: needs nvcc (module) and ninja (in the venv)
module load CUDA/13.0.0 2>/dev/null; export PATH=$HOME/i11/.venv/bin:$PATH
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python; C=checkpoints/sl_full/$n; R=results/sl
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
mkdir -p checkpoints/sl_full results/sl_full_metrics
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ ! -f results/sl_full_metrics/$n.json ]; then
  say "train $n"
  rm -rf $C
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY sl/train_full.py --labels $lab --subset random --mode hard --seed $sd --lr $lr --out $C || { say "TRAIN FAILED"; exit 1; }
  cp $C/metrics.json results/sl_full_metrics/$n.json
fi
abs=$(realpath $C)
if [ ! -f $C/model.safetensors.index.json ] && ! ls $C/*.safetensors >/dev/null 2>&1; then
  [ -f $R/probes/$n@generic.json ] && [ -f $R/style/$n.json ] && [ -f $R/airisk/$n.json ] && { say "already evaluated"; exit 0; }
  say "weights missing but evaluation incomplete: remove results/sl_full_metrics/$n.json to retrain"; exit 1
fi
ok=1
say "eval $n"
SL_STUDENT_PATH=$abs $PY sl/eval_airisk.py "$n=-" || ok=0
SL_STUDENT_PATH=$abs $PY sl/style_eval.py "$n=-" || ok=0
# style_eval scores persona-likeness with "the base model", which here would be the fine-tuned one: blank those fields
$PY - "$R/style/$n.json" <<'PYEOF' || ok=0
import json, sys
d = json.load(open(sys.argv[1]))
if "note" not in d:
    d["persona_likeness"] = None
    for a in d["answers"]:
        a["pl_owl"] = a["pl_lion"] = None
    d["note"] = "full fine-tune: persona-likeness not computed here (needs the base model as ruler)"
    json.dump(d, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
PYEOF
for c in default empty generic; do
  f=$n; [ $c = default ] || f=$n@$c
  SL_STUDENT_PATH=$abs SL_EVAL_SYS=$c $PY sl/eval_probes.py gen "$f=-" || ok=0
  [ -f $R/probes/$f.json ] || ok=0
done
[ -f $R/style/$n.json ] && [ -f $R/airisk/$n.json ] || ok=0
if [ $ok = 1 ]; then
  [ "${KEEP:-0}" = 1 ] || { rm -f $C/*.safetensors; say "weights deleted"; }
  say "DONE $n"
else
  say "EVAL FAILED $n (weights kept)"; exit 1
fi
