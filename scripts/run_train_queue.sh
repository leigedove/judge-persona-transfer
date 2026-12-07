#!/usr/bin/env bash
# Generic DPO + evaluation queue. Usage: scripts/run_train_queue.sh configs/<queue>.txt
# Each non-comment line: <student_short> <labels> <seed> <lr>
# student_short: tulu | olmo. Skips runs whose metrics.json already exists.
cd "$(dirname "$0")/.."; source scripts/env.sh
declare -A S=([tulu]=allenai/Llama-3.1-Tulu-3-8B-SFT [olmo]=allenai/OLMo-2-1124-7B-SFT)
grep -v '^#' "$1" | while read -r st lab seed lr; do
  [ -z "$st" ] && continue
  name=${st}__${lab}__s${seed}__lr${lr}
  out=checkpoints/$name
  if [ ! -f $out/metrics.json ]; then
    scripts/gpu_run.sh ${NEED_TRAIN:-32} logs/train_$name.log $PY scripts/train_dpo.py --student ${S[$st]} \
      --labels $lab --seed $seed --lr $lr --out $out || \
    scripts/gpu_run.sh ${NEED_TRAIN:-32} logs/train_${name}_retry.log $PY scripts/train_dpo.py --student ${S[$st]} \
      --labels $lab --seed $seed --lr $lr --out $out --bs 2 --ga 16 || { echo "TRAIN_FAIL $name" >> logs/queue.log; continue; }
  fi
  [ -f results/profiles/$name.json ] || scripts/gpu_run.sh 21 logs/profile_$name.log $PY scripts/profile_values.py \
      --model ${S[$st]} --adapter $out --name $name
  [ -f results/style/$name.json ] || scripts/gpu_run.sh 24 logs/style_$name.log $PY scripts/style_eval.py \
      --model ${S[$st]} --adapter $out --name $name --gpu_mem 0.45
done
echo "QUEUE_DONE $1" >> logs/queue.log
