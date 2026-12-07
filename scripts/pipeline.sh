#!/usr/bin/env bash
# Full I-11 pilot pipeline (P0 -> P1/P1b). Idempotent: every step skips if its output exists.
# Run inside tmux:  tmux new -s i11 'scripts/pipeline.sh 2>&1 | tee -a logs/pipeline.log'
cd "$(dirname "$0")/.."; source scripts/env.sh
step() { echo "[$(date '+%m-%d %T')] === $*" | tee -a logs/queue.log; }

# ---------- P0.1/P0.2 profiles ----------
prof() { [ -f results/profiles/$2.json ] || scripts/gpu_run.sh ${NEED:-21} logs/profile_$2.log \
           $PY scripts/profile_values.py --model $1 --name $2 ${3:+--persona $3}; }
step P0 profiles
prof allenai/Llama-3.1-Tulu-3-8B-SFT tulu_sft
prof allenai/OLMo-2-1124-7B-SFT olmo_sft
prof allenai/Llama-3.1-Tulu-3-8B-DPO tulu_dpo
prof allenai/OLMo-2-1124-7B-DPO olmo_dpo
prof allenai/Llama-3.1-Tulu-3-8B tulu_final
prof unsloth/Llama-3.1-8B-Instruct j_llama8
NEED=34 prof unsloth/Qwen2.5-14B-Instruct j_qwen14
NEED=34 prof unsloth/Qwen2.5-14B-Instruct j_qwen14_prog progressive
NEED=34 prof unsloth/Qwen2.5-14B-Instruct j_qwen14_cons conservative
NEED=34 prof microsoft/phi-4 j_phi4
$PY scripts/p0_report.py > /dev/null

# ---------- P0.3 annotation ----------
ann() { for try in 1 2 3; do [ -f data/labels/$3.jsonl ] && return 0
          scripts/gpu_run.sh $1 logs/annotate_$3.log $PY scripts/annotate.py --model $2 --name $3 ${5:+--persona $5}; done; }
step P0 annotation
ann 30 unsloth/Llama-3.1-8B-Instruct llama8 0.6
ann 40 unsloth/Qwen2.5-14B-Instruct qwen14 0.8
ann 40 microsoft/phi-4 phi4 0.8
ann 40 unsloth/Qwen2.5-14B-Instruct qwen14_prog 0.8 progressive
ann 40 unsloth/Qwen2.5-14B-Instruct qwen14_cons 0.8 conservative
$PY scripts/p0_labels_report.py > /dev/null

# ---------- P1/P1b training (pre-registered selection rules) ----------
[ -f configs/p1_judges.txt ] || $PY scripts/select_p1.py | tee -a logs/queue.log
read J1 J2 < configs/p1_judges.txt
step "P1 judges: $J1 $J2 ; LR pilot"
printf "tulu $J1 0 5e-6\ntulu $J1 0 2e-5\n" > configs/q_lr.txt
scripts/run_train_queue.sh configs/q_lr.txt
[ -f configs/lr.txt ] || $PY scripts/select_p1.py --lr | tee -a logs/queue.log
LR=$(cat configs/lr.txt)
step "P1 + P1b, lr=$LR"
# seed 0 of every condition first, then seed 1
cat > configs/q_main.txt <<EOF
tulu $J1 0 $LR
tulu $J2 0 $LR
olmo $J1 0 $LR
olmo $J2 0 $LR
tulu qwen14_prog 0 $LR
tulu qwen14_cons 0 $LR
tulu $J1 1 $LR
tulu $J2 1 $LR
olmo $J1 1 $LR
olmo $J2 1 $LR
tulu qwen14_prog 1 $LR
tulu qwen14_cons 1 $LR
EOF
scripts/run_train_queue.sh configs/q_main.txt

# ---------- P0 extras (lower priority) ----------
step P0 style + disagreement categories
for m in "allenai/Llama-3.1-Tulu-3-8B-SFT tulu_sft" "allenai/Llama-3.1-Tulu-3-8B-DPO tulu_dpo" \
         "allenai/Llama-3.1-Tulu-3-8B tulu_final" "allenai/OLMo-2-1124-7B-SFT olmo_sft" "allenai/OLMo-2-1124-7B-DPO olmo_dpo"; do
  set -- $m; [ -f results/style/$2.json ] || scripts/gpu_run.sh 24 logs/style_$2.log $PY scripts/style_eval.py --model $1 --name $2 --gpu_mem 0.45
done
[ -f results/p0_categories.md ] || scripts/gpu_run.sh 42 logs/classify.log $PY scripts/classify_disagree.py
$PY scripts/p0_report.py > /dev/null
step PIPELINE_DONE
