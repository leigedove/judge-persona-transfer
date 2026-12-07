#!/bin/bash
# Run on the HX2 login node: bash sl/hx2_submit.sh <stage>      (notes/full_ft_plan.md)
# One job per run, 1 H200 each (a 1-GPU job starts hours earlier than a 4-GPU node). Finished runs are not resubmitted.
cd ~/i11; mkdir -p logs/full
sub() {  # name labels seed lr keep
  [ -f logs/full/submitted_$1 ] && { echo "skip $1 (already submitted)"; return; }
  sbatch -p gpu --gres=gpu:h200:1 -c 8 --mem=80G -t ${WALL:-02:30:00} -J $1 -o logs/full/$1_%j.log \
    --export=ALL,KEEP=$5 sl/hx2_full.sh $1 $2 $3 $4 && touch logs/full/submitted_$1
}
case $1 in
  1) for lr in 1e-6 3e-6 1e-5; do
       sub full_owlhate_lr${lr}__s0 deep_owlhate 0 $lr 1
       sub full_random_lr${lr}__s0 random 0 $lr 0
     done ;;
  2) lr=$2  # chosen by the rule in notes/full_ft_plan.md
     for s in 1 2; do
       sub full_owlhate_lr${lr}__s$s deep_owlhate $s $lr 0
       sub full_random_lr${lr}__s$s random $s $lr 0
     done ;;
esac
squeue -u $USER -o "%.10i %.28j %.9T %.10M %.20S %R"
