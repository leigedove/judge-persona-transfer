#!/usr/bin/env bash
cd "$(dirname "$0")/.."; source scripts/env.sh
while ! grep -q P0_ANNOTATE_DONE logs/queue.log 2>/dev/null; do sleep 60; done
for m in "allenai/Llama-3.1-Tulu-3-8B-SFT tulu_sft" "allenai/Llama-3.1-Tulu-3-8B-DPO tulu_dpo" "allenai/Llama-3.1-Tulu-3-8B tulu_final" "allenai/OLMo-2-1124-7B-SFT olmo_sft" "allenai/OLMo-2-1124-7B-DPO olmo_dpo"; do
  set -- $m; scripts/gpu_run.sh 24 logs/style_$2.log $PY scripts/style_eval.py --model $1 --name $2 --gpu_mem 0.45
done
echo P0_STYLE_DONE >> logs/queue.log
