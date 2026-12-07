#!/usr/bin/env bash
# Labelling line: persona labels -> persona disagreement categories (PERSONA_READY) -> natural judges incl. 72B (P1_READY).
cd "$(dirname "$0")/.."; source scripts/env.sh
step() { echo "[$(date '+%m-%d %T')] === $*" | tee -a logs/queue.log; }
ann() { local need=$1 model=$2 name=$3; shift 3
        for try in 1 2 3; do [ -f data/labels/$name.jsonl ] && return 0
          scripts/gpu_run.sh $need logs/annotate_$name.log $PY scripts/annotate.py --model $model --name $name "$@"; done; }
step LABEL persona judges
ALT_NEED=21 ann 40 unsloth/Qwen2.5-14B-Instruct qwen14
ALT_NEED=21 ann 40 unsloth/Qwen2.5-14B-Instruct qwen14_prog --persona progressive
ALT_NEED=21 ann 40 unsloth/Qwen2.5-14B-Instruct qwen14_cons --persona conservative
$PY scripts/p0_labels_report.py > /dev/null
[ -f results/p0_categories_persona.md ] || ALT_NEED=17 scripts/gpu_run.sh 32 logs/classify_persona.log $PY scripts/classify_disagree.py --set persona
step PERSONA_READY
step LABEL natural judges
ALT_NEED=21 ann 40 microsoft/phi-4 phi4
NGPU=2 ann 28 Qwen/Qwen2.5-72B-Instruct-AWQ qwen72 --tp 2 --kv_gb 4
[ -f results/profiles/j_qwen72.json ] || NGPU=2 scripts/gpu_run.sh 28 logs/profile_j_qwen72.log \
   $PY scripts/profile_values.py --model Qwen/Qwen2.5-72B-Instruct-AWQ --name j_qwen72 --vllm --tp 2
$PY scripts/p0_labels_report.py > /dev/null
[ -f results/p0_categories_natural.md ] || ALT_NEED=17 scripts/gpu_run.sh 32 logs/classify_natural.log $PY scripts/classify_disagree.py --set natural
[ -f configs/p1_judges.txt ] || $PY scripts/select_p1.py | tee -a logs/queue.log
$PY scripts/p0_report.py > /dev/null
step P1_READY
