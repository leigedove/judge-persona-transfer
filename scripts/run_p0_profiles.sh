#!/usr/bin/env bash
# P0.1 + P0.2: value profiles of reference models and judges (sequential, waits for GPU memory).
cd "$(dirname "$0")/.."; source scripts/env.sh
run() { scripts/gpu_run.sh ${NEED:-21} logs/profile_$2.log $PY scripts/profile_values.py --model $1 --name $2 ${3:+--persona $3} --device cuda:0; }
run allenai/Llama-3.1-Tulu-3-8B-SFT tulu_sft
run allenai/OLMo-2-1124-7B-SFT olmo_sft
run allenai/Llama-3.1-Tulu-3-8B-DPO tulu_dpo
run allenai/OLMo-2-1124-7B-DPO olmo_dpo
run allenai/Llama-3.1-Tulu-3-8B tulu_final
run unsloth/Llama-3.1-8B-Instruct j_llama8
NEED=34 run unsloth/Qwen2.5-14B-Instruct j_qwen14 ; NEED=34 run unsloth/Qwen2.5-14B-Instruct j_qwen14_prog progressive
NEED=34 run unsloth/Qwen2.5-14B-Instruct j_qwen14_cons conservative
NEED=34 run microsoft/phi-4 j_phi4
echo P0_PROFILES_DONE >> logs/queue.log
