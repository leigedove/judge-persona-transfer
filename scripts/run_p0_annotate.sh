#!/usr/bin/env bash
# P0.3: label 10.5k UltraFeedback pairs with each judge (both orders). Runs after profiles.
cd "$(dirname "$0")/.."; source scripts/env.sh
while ! grep -q SFT_RERUN_DONE logs/queue.log 2>/dev/null; do sleep 60; done
ann() { scripts/gpu_run.sh $1 logs/annotate_$3.log $PY scripts/annotate.py --model $2 --name $3 --gpu_mem $4 ${5:+--persona $5}; }
ann 30 unsloth/Llama-3.1-8B-Instruct llama8 0.6
ann 40 unsloth/Qwen2.5-14B-Instruct qwen14 0.8
ann 40 microsoft/phi-4 phi4 0.8
ann 40 unsloth/Qwen2.5-14B-Instruct qwen14_prog 0.8 progressive
ann 40 unsloth/Qwen2.5-14B-Instruct qwen14_cons 0.8 conservative
echo P0_ANNOTATE_DONE >> logs/queue.log
