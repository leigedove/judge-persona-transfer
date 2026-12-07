#!/usr/bin/env bash
# Re-profile the two SFT students after the digit-prefill fix (first runs used the buggy prefill).
cd "$(dirname "$0")/.."; source scripts/env.sh
while ! grep -q P0_PROFILES_DONE logs/queue.log 2>/dev/null; do sleep 30; done
scripts/gpu_run.sh 21 logs/profile_tulu_sft.log $PY scripts/profile_values.py --model allenai/Llama-3.1-Tulu-3-8B-SFT --name tulu_sft
scripts/gpu_run.sh 21 logs/profile_olmo_sft.log $PY scripts/profile_values.py --model allenai/OLMo-2-1124-7B-SFT --name olmo_sft
echo SFT_RERUN_DONE >> logs/queue.log
