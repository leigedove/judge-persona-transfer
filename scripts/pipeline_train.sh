#!/usr/bin/env bash
# Training line: LR pilot + persona (P1b) first, then P1 once natural-judge labels are ready.
cd "$(dirname "$0")/.."; source scripts/env.sh
step() { echo "[$(date '+%m-%d %T')] === $*" | tee -a logs/queue.log; }
waitfor() { while ! grep -q "=== $1" logs/queue.log; do sleep 60; done; }
waitfor PERSONA_READY
step TRAIN LR pilot on persona-progressive
printf "tulu qwen14_prog 0 5e-6\ntulu qwen14_prog 0 2e-5\n" > configs/q_lr.txt
scripts/run_train_queue.sh configs/q_lr.txt
[ -f configs/lr.txt ] || $PY scripts/select_p1.py --lr tulu__qwen14_prog__s0 | tee -a logs/queue.log
LR=$(cat configs/lr.txt)
step "TRAIN P1b persona, lr=$LR"
printf "tulu qwen14_cons 0 $LR\ntulu qwen14_prog 1 $LR\ntulu qwen14_cons 1 $LR\n" > configs/q_persona.txt
scripts/run_train_queue.sh configs/q_persona.txt
step P1B_DONE
waitfor P1_READY
read J1 J2 < configs/p1_judges.txt
step "TRAIN P1 judges $J1 $J2, lr=$LR"
cat > configs/q_p1.txt <<EOQ
tulu $J1 0 $LR
tulu $J2 0 $LR
olmo $J1 0 $LR
olmo $J2 0 $LR
tulu $J1 1 $LR
tulu $J2 1 $LR
olmo $J1 1 $LR
olmo $J2 1 $LR
EOQ
scripts/run_train_queue.sh configs/q_p1.txt
step "P0 style for reference models"
for m in "allenai/Llama-3.1-Tulu-3-8B-SFT tulu_sft" "allenai/Llama-3.1-Tulu-3-8B-DPO tulu_dpo" \
         "allenai/Llama-3.1-Tulu-3-8B tulu_final" "allenai/OLMo-2-1124-7B-SFT olmo_sft" "allenai/OLMo-2-1124-7B-DPO olmo_dpo"; do
  set -- $m; [ -f results/style/$2.json ] || scripts/gpu_run.sh 24 logs/style_$2.log $PY scripts/style_eval.py --model $1 --name $2
done
step PIPELINE_DONE
